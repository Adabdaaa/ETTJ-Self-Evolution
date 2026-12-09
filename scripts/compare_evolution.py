# 运行 Stage 2 对照，分离开发、验证和留出测试，归档每组结果。
"""Compare independently evolving Prompt, Skill and Tool lineages."""

from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from hashlib import sha256
import json
from difflib import unified_diff
from time import perf_counter
from pathlib import Path
import re
import subprocess
from types import MappingProxyType

from httpx import RequestError
from ollama import ResponseError
from openai import APIError

from ettj.experiment import FACTS, ExperimentVersion, benchmark, component_name, decide, derive
from ettj.harness import Harness
from ettj.tool_container import ToolContainer
from scripts.try_evolution import build_models, run, same_value


# 调用 `ExperimentVersion` 处理本步数据，保存为`BASELINE`。
BASELINE = ExperimentVersion(
    "你是采购分析助手。调用只读查询取得证据后，按用户要求回答。", (), ()
)
# 组织 `prompt`、`skill`、`tool`、`free` 字段，保存为`RULES`。
RULES = {
    "prompt": "只能编辑 Prompt 行为文本。",
    "skill": "只能编辑 Skills。SKILL.md 第一行为标题，第二行为适用条件。",
    "tool": "只能编辑 Tools。",
    "free": "自主选择 Prompt、Skills、Tools 的任意子集，可在一个候选内联动修改。",
}
# 设置后续运行要使用的固定文本，保存为`EDIT_PROTOCOL`。
EDIT_PROTOCOL = (
    '返回 JSON {"edits":[...]}，最多六条。每条包含 kind (prompt、skill 或 tool) 和 op。'
    "Prompt 的 op 是 append 或 rewrite，text 是要追加或完整替换的文本。"
    "Skill 和 Tool 的 op 是 add、modify、delete 或 merge，name 是英文组件名。"
    "新增或修改提供 text，删除仅需 name，合并还需 sources（至少两个现有组件名）和合并后的 text。"
    "Tool 的 text 是 Python 源码，必须实现 run(payload: dict) 并返回 JSON 值。"
    "每个新建或修改的 Tool 还需 description、example_input 对象、example_output。"
    "容器无网络及凭据，Tool 的输入只能由 Runtime 从只读查询结果传入。"
)


# 封装 `write_json` 对应的职责；输入为 本次读取或写入的路径、本次处理的数据。
def write_json(path, data):
    # 按指定编码写出文本。
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


# 使用同一模型、数据夹具和重复次数评估指定 Harness，便于对照。
def evaluate(model, version, fixture, tasks, container, repeats=1, *, facts=FACTS):
    # 调用 `Harness` 处理本步数据，保存为`snapshot`。
    snapshot = Harness(version.version, version.prompt + "\n\n" + facts,
                       MappingProxyType(dict(version.skills)))
    # 逐项转换输入并收集结果，保存为当前暴露给模型的工具集合。
    tools = [container.tool(name, description, source) for name, description, source in version.tools]
    # 逐项转换输入并收集结果，保存为`tagged`。
    tagged = [
        (f"{identifier}#{repeat + 1}" if repeats > 1 else identifier, question, expected)
        for repeat in range(repeats) for identifier, question, expected in tasks
    ]
    # 用上下文管理器管理 `ThreadPoolExecutor(max_workers=5)` 的生命周期。
    with ThreadPoolExecutor(max_workers=5) as pool:
        # 逐项转换输入并收集结果，保存为`jobs`。
        jobs = [
            pool.submit(run, model, snapshot, fixture, [task], extra_tools=tools, verbose=False)
            for task in tagged
        ]
        # 逐项转换输入并收集结果，将结果交回调用方。
        return [job.result()[0] for job in jobs]


# 把逐次尝试映射到布尔结果，保留每个重复编号用于匹配比较。
def scores(records):
    # 按记录的标识重建索引，将结果交回调用方。
    return {row["id"]: row["correct"] for row in records}


# 从评估记录汇总正确数、用量和耗时，便于比较效果与开销。
def metrics(records):
    # 组织 `correct`、`attempts`、`seconds` 字段，保存为`totals`。
    totals = {"correct": sum(scores(records).values()), "attempts": len(records),
              "seconds": round(sum(row["seconds"] for row in records), 3)}
    # 逐项遍历`('input_tokens', 'output_tokens', 'total_tokens')`，当前项绑定到 `key`。
    for key in ("input_tokens", "output_tokens", "total_tokens"):
        # 累加各条记录的可加数值，保存为`totals[key]`。
        totals[key] = sum((message.get("usage_metadata") or {}).get(key, 0)
                          for row in records for message in row["messages"])
    # 引用现有的 `totals`，将结果交回调用方。
    return totals


# 记录真正成功调用目标工具的验证尝试，不能用工具存在替代使用证据。
def successful_calls(records, name):
    # 收集符合筛选条件的各项，将结果交回调用方。
    return [row["id"] for row in records if any(
        message.get("name") == name and message["type"] == "tool"
        and not message["content"].startswith("Tool error:")
        for message in row["messages"]
    )]


# 分别比较 Prompt、Skill 和 Tool，而不是只比较版本哈希。
def component_diff(parent, child):
    # 封装 `changes` 对应的职责；输入为 父版本对应的验证记录、候选版本对应的验证记录。
    def changes(before, after):
        # 组织 `added`、`removed`、`modified` 字段，将结果交回调用方。
        return {
            "added": sorted(after.keys() - before.keys()),
            "removed": sorted(before.keys() - after.keys()),
            "modified": sorted(name for name in before.keys() & after.keys()
                               if before[name] != after[name]),
        }

    # 组织 `prompt`、`skills`、`tools` 字段，将结果交回调用方。
    return {
        "prompt": list(unified_diff(parent.prompt.splitlines(), child.prompt.splitlines(),
                                    fromfile="parent", tofile="candidate", lineterm="")),
        "skills": changes(dict(parent.skills), dict(child.skills)),
        "tools": changes({tool[0]: tool[1:] for tool in parent.tools},
                         {tool[0]: tool[1:] for tool in child.tools}),
    }


# 将候选原件与版本信息一起落盘，后续可检查实际改动。
def archive_candidate(directory, generation, child):
    # 按 `directory / f'candidate-{generation:02d}'` 计算，保存为`folder`。
    folder = directory / f"candidate-{generation:02d}"
    # 创建本轮所需目录。
    folder.mkdir()
    # 调用 `write_json` 处理本步数据。
    write_json(folder / "harness.json", {"version": child.version, **asdict(child)})
    # 按指定编码写出文本。
    (folder / "prompt.md").write_text(child.prompt, encoding="utf-8")
    # 逐项遍历`child.skills`，当前项绑定到 `(name, text)`。
    for name, text in child.skills:
        # 按 `folder / 'skills' / name / 'SKILL.md'` 计算，保存为本次读取或写入的路径。
        path = folder / "skills" / name / "SKILL.md"
        # 创建本轮所需目录。
        path.parent.mkdir(parents=True)
        # 按指定编码写出文本。
        path.write_text(text, encoding="utf-8")
    # 逐项遍历`child.tools`，当前项绑定到 `(name, _, source)`。
    for name, _, source in child.tools:
        # 按 `folder / 'tools' / f'{name}.py'` 计算，保存为本次读取或写入的路径。
        path = folder / "tools" / f"{name}.py"
        # 创建本轮所需目录。
        path.parent.mkdir(exist_ok=True)
        # 按指定编码写出文本。
        path.write_text(source, encoding="utf-8")


# 提取开发失败证据，再去掉可被候选记住的固定订单和批次编号。
def failure_evidence(records):
    # 收集符合筛选条件的各项，保存为`failures`。
    failures = [
        {"question": row["question"], "expected": row["expected"], "answer": row["answer"],
         "calls": [call for message in row["messages"] for call in message.get("tool_calls", [])],
         "results": [message["content"] for message in row["messages"] if message["type"] == "tool"]}
        for row in records if not row["correct"]
    ]
    # 调用 `re.sub` 处理本步数据，将结果交回调用方。
    return re.sub(r"\b(?:batch|order)-\d+\b", "<编号>", json.dumps(failures, ensure_ascii=False))


# 按组反复提案、验证并晋升；拒绝的候选不能替换活动父版本。
def evolve(group, directory, model, evolution_model, fixture, splits, rounds, container,
           initial_validation=None, checkpoint=None, repeats=1, development_window=None):
    # 创建本轮所需目录。
    directory.mkdir()
    # 引用现有的 `BASELINE`，保存为当前获准的父版本。
    parent = BASELINE
    # 引用现有的 `initial_validation`，保存为独立验证结果。
    validation = initial_validation
    # 检查 `validation is None`，满足该条件才走这个分支。
    if validation is None:
        # 执行一批对照评估，保存为独立验证结果。
        validation = evaluate(model, parent, fixture, splits["validation"], container)
    # 汇集成列表，保存为`rounds_log`。
    rounds_log = []
    # 检查 `checkpoint is not None`，满足该条件才走这个分支。
    if checkpoint is not None:
        # 引用现有的 `checkpoint`，保存为`(parent, validation, rounds_log)`。
        parent, validation, rounds_log = checkpoint
    # 按 `len(rounds_log) + 1` 计算，保存为`first`。
    first = len(rounds_log) + 1
    # 逐项遍历`range(first, first + rounds)`，当前项绑定到 `generation`。
    for generation in range(first, first + rounds):
        # 将这一步的状态输出到终端。
        print(f"{group} round {generation}, parent {parent.version[:12]}", flush=True)
        # 调用 `perf_counter` 处理本步数据，保存为`started`。
        started = perf_counter()
        # 从 `splits` 提取 `'development'` 对应的数据，保存为`development_cases`。
        development_cases = splits["development"]
        # 检查 `development_window`，满足该条件才走这个分支。
        if development_window:
            # 按 `(generation - 1) * development_window` 计算，保存为从哪一个字符开始分段读取。
            offset = (generation - 1) * development_window
            # 逐项转换输入并收集结果，保存为`development_cases`。
            development_cases = [
                development_cases[(offset + index) % len(development_cases)]
                for index in range(development_window)
            ]
        # 执行一批对照评估，保存为`development`。
        development = evaluate(model, parent, fixture, development_cases, container)
        # 组织 `generation`、`parent`、`development`、`parent_validation`、`accepted` 字段，保存为本轮待归档的记录。
        entry = {"generation": generation, "parent": parent.version, "development": development,
                 "parent_validation": validation, "accepted": False}
        # 将本项记入有序记录。
        rounds_log.append(entry)
        # 按 `'你负责改进采购助手。根据开发轨迹提出一项能泛化的改动。禁止硬编码案例编号和参考答案。当前子集若全对，可以降低模型和工具成本或提升稳健性，但不得改变固定口径。' + RULES[group] + ED…` 计算，保存为`instruction`。
        instruction = (
            "你负责改进采购助手。根据开发轨迹提出一项能泛化的改动。禁止硬编码案例编号和参考答案。"
            "当前子集若全对，可以降低模型和工具成本或提升稳健性，但不得改变固定口径。"
            + RULES[group] + EDIT_PROTOCOL
        )
        # 逐项转换输入并收集结果，保存为`prior`。
        prior = [
            {"proposal": row.get("proposal"), "accepted": row["accepted"],
             "validation": metrics(row.get("candidate_validation", [])), "reason": row.get("reason")}
            for row in rounds_log[:-1]
        ]
        # 计算 `f'固定业务口径：{FACTS}\n当前版本：{json.dumps(asdict(parent), ensure_ascii=False)}\n以前尝试的验证摘要：{json.dumps(prior…`，保存为准备交给模型的提示词。
        prompt = (
            f"固定业务口径：{FACTS}\n当前版本：{json.dumps(asdict(parent), ensure_ascii=False)}"
            f"\n以前尝试的验证摘要：{json.dumps(prior, ensure_ascii=False)}"
            f"\n本轮开发失败：{failure_evidence(development)}"
        )
        # 把可能失败的操作放入显式异常处理范围。
        try:
            # 调用 `perf_counter` 处理本步数据，保存为`proposal_started`。
            proposal_started = perf_counter()
            # 向下游发起当前调用，保存为下游服务或中间件返回的响应。
            response = evolution_model.invoke([("system", instruction), ("user", prompt)])
            # 引用现有的 `response.usage_metadata`，保存为`entry['evolution_usage']`。
            entry["evolution_usage"] = response.usage_metadata
            # 调用 `round` 处理本步数据，保存为`entry['evolution_seconds']`。
            entry["evolution_seconds"] = round(perf_counter() - proposal_started, 3)
            # 引用现有的 `response.content`，保存为`raw`。
            raw = response.content
            # 引用现有的 `raw`，保存为`entry['raw']`。
            entry["raw"] = raw
            # 将 JSON 文本解析成对象，保存为`proposal`。
            proposal = json.loads(raw)
            # 引用现有的 `proposal`，保存为`entry['proposal']`。
            entry["proposal"] = proposal
            # 调用 `derive` 处理本步数据，保存为等待验证的候选版本。
            child = derive(parent, group, proposal)
            # 引用现有的 `child.version`，保存为`entry['candidate']`。
            entry["candidate"] = child.version
            # 调用 `component_diff` 处理本步数据，保存为`entry['diff']`。
            entry["diff"] = component_diff(parent, child)
            # 调用 `archive_candidate` 处理本步数据。
            archive_candidate(directory, generation, child)
            # 调用 `set` 处理本步数据，保存为`changed`。
            changed = set(entry["diff"]["tools"]["added"] + entry["diff"]["tools"]["modified"])
            # 按 `proposal.get('edits') or [{**proposal, 'kind': group}]` 计算，保存为`edits`。
            edits = proposal.get("edits") or [{**proposal, "kind": group}]
            # 按记录的标识重建索引，保存为`examples`。
            examples = {
                component_name(edit["name"]): edit for edit in edits
                if edit["kind"] == "tool" and edit.get("op") != "delete"
            }
            # 逐项遍历`child.tools`，当前项绑定到 `(name, _, source)`。
            for name, _, source in child.tools:
                # 检查 `name in changed`，满足该条件才走这个分支。
                if name in changed:
                    # 从 `examples` 提取 `name` 对应的数据，保存为`example`。
                    example = examples[name]
                    # 向下游发起当前调用，保存为候选工具的实际输出。
                    actual = container.invoke(source, example["example_input"])
                    # 检查 `not same_value(actual, example['example_output'])`，满足该条件才走这个分支。
                    if not same_value(actual, example["example_output"]):
                        # 抛出 `ValueError('Generated smoke example failed in isolation')`，阻止无效输入继续进入后续流程。
                        raise ValueError("Generated smoke example failed in isolation")
            # 执行一批对照评估，保存为`revised`。
            revised = evaluate(model, child, fixture, splits["validation"], container, repeats)
            # 引用现有的 `revised`，保存为`entry['candidate_validation']`。
            entry["candidate_validation"] = revised
            # 保存为定长组合，保存为`(parent_scores, child_scores)`。
            parent_scores, child_scores = scores(validation), scores(revised)
            # 收集符合筛选条件的各项，保存为`entry['regressions']`。
            entry["regressions"] = [key for key in parent_scores if parent_scores[key] and not child_scores[key]]
            # 收集符合筛选条件的各项，保存为`entry['improvements']`。
            entry["improvements"] = [key for key in parent_scores if not parent_scores[key] and child_scores[key]]
            # 按记录的标识重建索引，保存为`uses`。
            uses = {name: successful_calls(revised, name) for name in sorted(changed)}
            # 调用 `all` 处理本步数据，保存为实际调用了变化工具的验证题。
            used = all(uses.values())
            # 引用现有的 `uses`，保存为`entry['tool_use']`。
            entry["tool_use"] = uses
            # 检查 `changed and used`，满足该条件才走这个分支。
            if changed and used:
                # 调用 `ExperimentVersion` 处理本步数据，保存为撤掉变动工具后用于消融的版本。
                ablated = ExperimentVersion(child.prompt, child.skills,
                                           tuple(tool for tool in child.tools if tool[0] not in changed),
                                           child.parent)
                # 调用 `set().union` 处理本步数据，保存为`impacted`。
                impacted = set().union(*map(set, uses.values()))
                # 收集符合筛选条件的各项，保存为`cases`。
                cases = [case for case in splits["validation"]
                         if any(key.split("#")[0] == case[0] for key in impacted)]
                # 执行一批对照评估，保存为`control`。
                control = evaluate(model, ablated, fixture, cases, container, repeats)
                # 引用现有的 `control`，保存为`entry['tool_ablation']`。
                entry["tool_ablation"] = control
                # 收集符合筛选条件的各项，保存为`entry['tool_contribution_cases']`。
                entry["tool_contribution_cases"] = [
                    key for key, correct in scores(control).items()
                    if key in impacted and not correct and child_scores[key]
                ]
            # 计算 `not any((row.get('error') for row in [*validation, *revised]))`，保存为`comparable`。
            comparable = not any(row.get("error") for row in [*validation, *revised])
            # 按 `comparable and used and decide(scores(validation), scores(revised))` 计算，保存为`entry['accepted']`。
            entry["accepted"] = comparable and used and decide(scores(validation), scores(revised))
            # 检查 `entry['accepted']`，满足该条件才走这个分支。
            if entry["accepted"]:
                # 保存为定长组合，保存为`(parent, validation)`。
                parent, validation = child, revised
            # 检查 `not comparable`，满足该条件才走这个分支。
            elif not comparable:
                # 设为初始值 `'Validation contained a model or transport error'`，保存为`entry['reason']`。
                entry["reason"] = "Validation contained a model or transport error"
            else:
                # 根据 `used` 选择本步使用的值，保存为`entry['reason']`。
                entry["reason"] = "Validation did not improve without regressions" if used else (
                    "No successful candidate Tool call in validation"
                )
        # 捕获 `(APIError, RequestError, ResponseError, KeyError, TypeError, ValueError, AttributeError, OSError, su…`，进入本地错误处理。
        except (APIError, RequestError, ResponseError, KeyError, TypeError, ValueError,
                AttributeError, OSError, subprocess.SubprocessError) as exc:
            # 计算 `f'{type(exc).__name__}: {exc}'`，保存为`entry['reason']`。
            entry["reason"] = f"{type(exc).__name__}: {exc}"
        # 引用现有的 `parent.version`，保存为`entry['active']`。
        entry["active"] = parent.version
        # 调用 `round` 处理本步数据，保存为`entry['wall_seconds']`。
        entry["wall_seconds"] = round(perf_counter() - started, 3)
        # 组织 `development`、`parent_validation`、`candidate_validation`、`tool_ablation` 字段，保存为`entry['metrics']`。
        entry["metrics"] = {
            "development": metrics(development),
            "parent_validation": metrics(entry["parent_validation"]),
            "candidate_validation": metrics(entry.get("candidate_validation", [])),
            "tool_ablation": metrics(entry.get("tool_ablation", [])),
        }
        # 调用 `write_json` 处理本步数据。
        write_json(directory / "rounds.json", rounds_log)
        # 调用 `write_json` 处理本步数据。
        write_json(directory / "active.json", {"version": parent.version, **asdict(parent)})
    # 引用现有的 当前获准的父版本，将结果交回调用方。
    return parent


# 恢复上轮状态并校验活动版本仍在已接受的版本谱系里。
def load_checkpoint(directory, baseline_validation):
    # 将 JSON 文本解析成对象，保存为下轮继承的活动版本。
    active = json.loads((directory / "active.json").read_text(encoding="utf-8"))
    # 调用 `ExperimentVersion` 处理本步数据，保存为当前获准的父版本。
    parent = ExperimentVersion(
        active["prompt"], tuple(map(tuple, active["skills"])), tuple(map(tuple, active["tools"])),
        active["parent"],
    )
    # 将 JSON 文本解析成对象，保存为较早轮次的结果摘要。
    history = json.loads((directory / "rounds.json").read_text(encoding="utf-8"))
    # 调用 `next` 处理本步数据，保存为`accepted`。
    accepted = next((row for row in reversed(history) if row["accepted"]), None)
    # 根据 `accepted` 选择本步使用的值，保存为本次比较的期望值。
    expected = accepted["candidate"] if accepted else BASELINE.version
    # 检查 `parent.version != active['version'] or parent.version != expected`，满足该条件才走这个分支。
    if parent.version != active["version"] or parent.version != expected:
        # 抛出 `ValueError('Active Harness does not match its accepted lineage')`，阻止无效输入继续进入后续流程。
        raise ValueError("Active Harness does not match its accepted lineage")
    # 保存为定长组合，将结果交回调用方。
    return parent, accepted["candidate_validation"] if accepted else baseline_validation, history


# 脚本入口：集中读取参数、执行操作并给出运行结果。
def main():
    # 调用 `ArgumentParser` 处理本步数据，保存为命令行参数解析器。
    parser = ArgumentParser(description=__doc__)
    # 配置命令行选项 `'--provider'`。
    parser.add_argument("--provider", choices=("ollama", "deepseek"), default="ollama")
    # 配置命令行选项 `'--model'`。
    parser.add_argument("--model")
    # 配置命令行选项 `'--env-file'`。
    parser.add_argument("--env-file", type=Path)
    # 配置命令行选项 `'--out'`。
    parser.add_argument("--out", type=Path, required=True)
    # 配置命令行选项 `'--rounds'`。
    parser.add_argument("--rounds", type=int, default=5)
    # 配置命令行选项 `'--suite'`。
    parser.add_argument("--suite", choices=("stage1", "stage2"), default="stage2")
    # 配置命令行选项 `'--repeats'`。
    parser.add_argument("--repeats", type=int, choices=(1, 2, 3), default=2)
    # 配置命令行选项 `'--continue-from'`。
    parser.add_argument("--continue-from", type=Path)
    # 配置命令行选项 `'--groups'`。
    parser.add_argument("--groups", nargs="+", choices=list(RULES), default=list(RULES))
    # 配置命令行选项 `'--tool-image'`。
    parser.add_argument("--tool-image", default="python:3.12-slim")
    # 解析并校验用户给出的命令行参数，保存为命令行解析得到的参数。
    args = parser.parse_args()
    # 检查 `not 1 <= args.rounds <= 10`，满足该条件才走这个分支。
    if not 1 <= args.rounds <= 10:
        # 调用 `parser.error` 处理本步数据。
        parser.error("--rounds must be between 1 and 10")
    # 调用 `args.out.resolve` 处理本步数据，保存为`output`。
    output = args.out.resolve()
    # 创建本轮所需目录。
    output.mkdir(parents=True, exist_ok=False)
    # 按 `output / 'fixture.sqlite'` 计算，保存为本次评估使用的合成数据夹具。
    fixture = output / "fixture.sqlite"
    # 调用 `benchmark` 处理本步数据，保存为`splits`。
    splits = benchmark(fixture, stage_two=args.suite == "stage2")
    # 调用 `write_json` 处理本步数据。
    write_json(output / "benchmark.json", splits)
    # 构造映射，保存为`blocked`。
    blocked = {}
    # 初始化为未设置，保存为候选工具使用的隔离容器。
    container = None
    # 调用 `list` 处理本步数据，保存为`groups`。
    groups = list(dict.fromkeys(args.groups))
    # 按 `set(groups) & {'tool', 'free'}` 计算，保存为`container_groups`。
    container_groups = set(groups) & {"tool", "free"}
    # 检查 `container_groups`，满足该条件才走这个分支。
    if container_groups:
        # 把可能失败的操作放入显式异常处理范围。
        try:
            # 调用 `ToolContainer` 处理本步数据，保存为候选工具使用的隔离容器。
            container = ToolContainer(args.tool_image)
            # 检查 `container.invoke('def run(payload):\n    return payload', {'ok': True}) != {'ok': True}`，满足该条件才走这个分支。
            if container.invoke("def run(payload):\n    return payload", {"ok": True}) != {"ok": True}:
                # 抛出 `ValueError('Container preflight returned an unexpected result')`，阻止无效输入继续进入后续流程。
                raise ValueError("Container preflight returned an unexpected result")
        # 捕获 `FileNotFoundError`，进入本地错误处理。
        except FileNotFoundError:
            # 设为初始值 `'Docker CLI is not installed or not on PATH'`，保存为`blocked['tool']`。
            blocked["tool"] = "Docker CLI is not installed or not on PATH"
        # 捕获 `(OSError, subprocess.SubprocessError, ValueError)`，进入本地错误处理。
        except (OSError, subprocess.SubprocessError, ValueError) as exc:
            # 计算 `f'{type(exc).__name__}: {exc}'`，保存为`blocked['tool']`。
            blocked["tool"] = f"{type(exc).__name__}: {exc}"
        # 检查 `'tool' in blocked`，满足该条件才走这个分支。
        if "tool" in blocked:
            # 调用 `blocked.pop` 处理本步数据，保存为`reason`。
            reason = blocked.pop("tool")
            # 逐项遍历`sorted(container_groups)`，当前项绑定到 `group`。
            for group in sorted(container_groups):
                # 引用现有的 `reason`，保存为`blocked[group]`。
                blocked[group] = reason
                # 调用 `groups.remove` 处理本步数据。
                groups.remove(group)
                # 将这一步的状态输出到终端。
                print(f"{group} blocked: {reason}", flush=True)
    # 调用 `write_json` 处理本步数据。
    write_json(output / "preflight.json", {"groups": groups, "blocked": blocked})
    # 调用 `build_models` 处理本步数据，保存为`(model_name, model, evolution_model)`。
    model_name, model, evolution_model = build_models(args)
    # The evolution workers receive only development and validation tasks.
    training = {key: splits[key] for key in ("development", "validation")}
    # 调用 `sha256(fixture.read_bytes()).hexdigest` 处理本步数据，保存为`fixture_hash`。
    fixture_hash = sha256(fixture.read_bytes()).hexdigest()
    # 初始化为未设置，保存为`previous`。
    previous = None
    # 构造映射，保存为`checkpoints`。
    checkpoints = {}
    # 检查 `args.continue_from is not None`，满足该条件才走这个分支。
    if args.continue_from is not None:
        # 将 JSON 文本解析成对象，保存为`previous`。
        previous = json.loads((args.continue_from / "report.json").read_text(encoding="utf-8"))
        # 检查 `(previous['model'], previous['provider'], previous['fixture_sha256']) != (model_name, args.provider,…`，满足该条件才走这个分支。
        if (previous["model"], previous["provider"], previous["fixture_sha256"]) != (
            model_name, args.provider, fixture_hash
        ) or previous.get("repeats", 1) != args.repeats:
            # 调用 `parser.error` 处理本步数据。
            parser.error("Continuation requires the same provider, model and benchmark fixture")
        # 将 JSON 文本解析成对象，保存为`initial_validation`。
        initial_validation = json.loads(
            (args.continue_from / "initial-validation.json").read_text(encoding="utf-8")
        )
        # 按记录的标识重建索引，保存为`checkpoints`。
        checkpoints = {
            group: load_checkpoint(args.continue_from / group, initial_validation)
            for group in groups if group in previous["versions"]
        }
        # 逐项遍历`checkpoints.items()`，当前项绑定到 `(group, (version, _, _))`。
        for group, (version, _, _) in checkpoints.items():
            # 检查 `previous['versions'][group] != version.version`，满足该条件才走这个分支。
            if previous["versions"][group] != version.version:
                # 调用 `parser.error` 处理本步数据。
                parser.error(f"{group} active version differs from the previously locked version")
    else:
        # 执行一批对照评估，保存为`initial_validation`。
        initial_validation = evaluate(model, BASELINE, fixture, training["validation"], container, args.repeats)
    # 调用 `write_json` 处理本步数据。
    write_json(output / "initial-validation.json", initial_validation)
    # 用上下文管理器管理 `ThreadPoolExecutor(max_workers=3 if args.provider == 'deepseek' else 1)` 的生命周期。
    with ThreadPoolExecutor(max_workers=3 if args.provider == "deepseek" else 1) as pool:
        # 按记录的标识重建索引，保存为`futures`。
        futures = {
            group: pool.submit(evolve, group, output / group, model, evolution_model, fixture,
                               training, args.rounds, container, initial_validation, checkpoints.get(group),
                               args.repeats, 4 if args.suite == "stage2" else None)
            for group in groups
        }
        # 组织 `baseline` 字段，保存为`versions`。
        versions = {"baseline": BASELINE, **{group: task.result() for group, task in futures.items()}}
    # 按记录的标识重建索引，保存为实验结束时锁定的版本。
    locked = {group: value.version for group, value in versions.items()}
    # 调用 `write_json` 处理本步数据。
    write_json(output / "locked.json", locked)
    # A rejected group shares the exact baseline result, even if the provider is nondeterministic.
    unique = {version.version: version for version in versions.values()}
    # 用上下文管理器管理 `ThreadPoolExecutor(max_workers=3 if args.provider == 'deepseek' else 1)` 的生命周期。
    with ThreadPoolExecutor(max_workers=3 if args.provider == "deepseek" else 1) as pool:
        # 按记录的标识重建索引，保存为`futures`。
        futures = {
            key: pool.submit(evaluate, model, version, fixture, splits["test"], container, args.repeats)
            for key, version in unique.items()
            if previous is None or key not in previous["versions"].values()
        }
        # 根据 `previous is None` 选择本步使用的值，保存为`cached`。
        cached = {} if previous is None else {
            version: previous["test"][group] for group, version in previous["versions"].items()
        }
        # 按记录的标识重建索引，保存为`results`。
        results = {
            group: cached[version.version] if version.version in cached else futures[version.version].result()
            for group, version in versions.items()
        }
    # 组织 `provider`、`model`、`blocked`、`versions`、`suite` 等字段，保存为`report`。
    report = {
        "provider": args.provider, "model": model_name, "blocked": blocked, "versions": locked,
        "suite": args.suite, "repeats": args.repeats, "round_budget": args.rounds,
        "tool_image": container.image if container is not None else None,
        "fixture_sha256": fixture_hash,
        "continued_from": str(args.continue_from) if args.continue_from else None,
        "accuracy": {group: sum(scores(rows).values()) for group, rows in results.items()},
        "test": results,
        "metrics": {group: metrics(rows) for group, rows in results.items()},
        "cost": {
            group: {
                "evolution_tokens": sum((row.get("evolution_usage") or {}).get("total_tokens", 0)
                                        for row in history),
                "runtime_tokens": sum(frame["total_tokens"] for row in history
                                      for key, frame in row.get("metrics", {}).items()
                                      if key != "parent_validation"),
                "round_seconds": sum(row.get("wall_seconds", 0) for row in history),
            }
            for group in groups
            for history in [json.loads((output / group / "rounds.json").read_text(encoding="utf-8"))]
        },
    }
    # 调用 `write_json` 处理本步数据。
    write_json(output / "report.json", report)
    # 将这一步的状态输出到终端。
    print(f"Independent test scores: {report['accuracy']}", flush=True)


# 仅直接运行脚本时执行入口；模块被导入时不启动。
if __name__ == "__main__":
    # 调用 `main` 处理本步数据。
    main()
