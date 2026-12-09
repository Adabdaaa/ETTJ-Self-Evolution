# 复用 Stage 2.1 研发及验证循环，按实验配置切换工作台、种子版本和晋升规则。
"""Stage 2.2 controlled comparisons of candidate development and promotion policy."""

# 引入 `ArgumentParser`，用于声明命令行参数并校验输入。
from argparse import ArgumentParser
# 引入 `ThreadPoolExecutor`，用于并行调度相互独立的实验组。
from concurrent.futures import ThreadPoolExecutor
# 引入 `sha256`，用于按内容摘要校验输入能否用于同一轮对照。
from hashlib import sha256
# 引入 `Path`，用于组合路径并读取或写入本地文件。
from pathlib import Path

# 引入 `CandidateLab`，用于复用候选工作台的边界和生命周期。
from ettj.autonomous import CandidateLab
# 引入 `Workspace`，用于接入压缩版工作台和版本授权。
from ettj.continuous import Workspace
# 引入 `ToolContainer`，用于在 Docker 的隔离边界执行候选工具。
from ettj.tool_container import ToolContainer
# 引入 `MinimalWorkspace`，用于接入使用五个虚拟文件工具的工作台。
from ettj.minimal import MinimalWorkspace
# 引入 `BASELINE`，用于加载共同基线与评估归档辅助函数。
from scripts.compare_evolution import BASELINE, evaluate, metrics
# 引入 `evolve_group`，用于复用 Stage 2.1 的分组研发与晋升流程。
from scripts.stage21 import GROUPS, PROTOCOL, evolve_group, read, rollback, save, version_from
# 引入 `build_models`，用于复用统一实验模型配置。
from scripts.try_evolution import build_models

# 设为初始值 `'indexed-projection-v2'`，保存为`CONTEXT`。
CONTEXT = "indexed-projection-v2"
# 组织 `accuracy_gain_points`、`efficiency_noninferiority_points`、`efficiency_savings_percent`、`borderline_accuracy_gain_points`、`confirm_all_efficiency_passes` 字段，保存为`PROMOTION`。
PROMOTION = {
    # 填充 `accuracy_gain_points`，让后续环节可以按名读取。
    "accuracy_gain_points": 5, "efficiency_noninferiority_points": 2, "efficiency_savings_percent": 15,
    # 填充 `borderline_accuracy_gain_points`，让后续环节可以按名读取。
    "borderline_accuracy_gain_points": 8, "confirm_all_efficiency_passes": True,
# 结束当前多行结构。
}


# 从 Stage 2.1 的实验产物恢复各组锁定的起始版本。
def previous_seeds(previous):
    # 从既有归档读取数据，保存为实验结束时锁定的版本。
    locked = read(previous / "locked.json")
    # 构造映射，保存为返回给调用方的结果。
    result = {}
    # 逐项遍历`GROUPS`，当前项绑定到 `group`。
    for group in GROUPS:
        # 从既有归档读取数据，保存为从日志恢复的当前实验状态。
        state = read(previous / group / "active.json")
        # 调用 `version_from` 处理本步数据，保存为当前 Harness 版本。
        version = version_from(state)
        # 检查 `version.version != locked[group] or version.version != state['version']`，满足该条件才走这个分支。
        if version.version != locked[group] or version.version != state["version"]:
            # 抛出 `ValueError(f'Archived seed does not match locked {group} version')`，阻止无效输入继续进入后续流程。
            raise ValueError(f"Archived seed does not match locked {group} version")
        # 检查 `group != 'tool' and version == BASELINE`，满足该条件才走这个分支。
        if group != "tool" and version == BASELINE:
            # 抛出 `ValueError(f'No accepted Stage 2.1 version for {group}')`，阻止无效输入继续进入后续流程。
            raise ValueError(f"No accepted Stage 2.1 version for {group}")
        # 根据 `group == 'tool'` 选择本步使用的值，保存为`result[group]`。
        result[group] = BASELINE if group == "tool" else version
    # 引用现有的 返回给调用方的结果，将结果交回调用方。
    return result


# 读取此前冻结的题集和夹具，再按当前实验决定使用基线还是继承版本。
def prepare(previous, experiment):
    # 从既有归档读取数据，保存为开发、验证和测试题分区。
    datasets = read(previous / "suites.json")
    # 按记录的标识重建索引，保存为`files`。
    files = {key: previous / f"{key}.sqlite" for key in ("development", "validation")}
    # 从既有归档读取数据，保存为`recorded`。
    recorded = read(previous / "protocol.json")
    # 按记录的标识重建索引，保存为用于核对输入一致性的摘要。
    hashes = {key: sha256(path.read_bytes()).hexdigest() for key, path in files.items()}
    # 检查 `any((recorded['fixtures'][key] != value for key, value in hashes.items()))`，满足该条件才走这个分支。
    if any(recorded["fixtures"][key] != value for key, value in hashes.items()):
        # 抛出 `ValueError('Archived training fixture does not match Stage 2.1')`，阻止无效输入继续进入后续流程。
        raise ValueError("Archived training fixture does not match Stage 2.1")
    # 检查 `recorded['split_sha256'] != sha256((previous / 'suites.json').read_bytes()).hexdigest()`，满足该条件才走这个分支。
    if recorded["split_sha256"] != sha256((previous / "suites.json").read_bytes()).hexdigest():
        # 抛出 `ValueError('Archived training split changed')`，阻止无效输入继续进入后续流程。
        raise ValueError("Archived training split changed")
    # 根据 `experiment in {'A', 'minimal'}` 选择本步使用的值，保存为各组预先锁定的起始版本。
    seeds = {group: BASELINE for group in GROUPS} if experiment in {"A", "minimal"} else previous_seeds(previous)
    # 根据 `experiment == 'A'` 选择本步使用的值，保存为`variants`。
    variants = ("original", "compact") if experiment == "A" else ("accuracy", "multi")
    # 检查 `experiment == 'minimal'`，满足该条件才走这个分支。
    if experiment == "minimal":
        # 保存为定长组合，保存为`variants`。
        variants = ("original", "compact", "minimal")
    # 保存为定长组合，将结果交回调用方。
    return {key: datasets[key] for key in files}, files, hashes, seeds, variants


# 从落盘日志聚合版本、候选与使用量数据，而不重新运行实验。
def summary_for(folder):
    # 从 `read(folder / 'journal.json')` 提取 `'entries'` 对应的数据，保存为此前已完成的轮次记录。
    entries = read(folder / "journal.json")["entries"]
    # 设为初始值 `0`，保存为`consecutive`、`longest`。
    consecutive = longest = 0
    # 逐项遍历此前已完成的轮次记录，当前项绑定到 `row`。
    for row in entries:
        # 根据 `row['accepted']` 选择本步使用的值，保存为`consecutive`。
        consecutive = consecutive + 1 if row["accepted"] else 0
        # 在候选值中取上界，保存为`longest`。
        longest = max(longest, consecutive)
    # 组织 `rounds`、`submitted`、`promoted`、`longest_consecutive_round_promotions`、`budget_ended` 等字段，将结果交回调用方。
    return {
        # 填充 `rounds`，让后续环节可以按名读取。
        "rounds": len(entries),
        # 填充 `submitted`，让后续环节可以按名读取。
        "submitted": sum("candidate_version" in row for row in entries),
        # 填充 `promoted`，让后续环节可以按名读取。
        "promoted": sum(row["accepted"] for row in entries),
        # 填充 `longest_consecutive_round_promotions`，让后续环节可以按名读取。
        "longest_consecutive_round_promotions": longest,
        # 填充 `budget_ended`，让后续环节可以按名读取。
        "budget_ended": sum(row["dialog"]["error"] == "BudgetEnded" for row in entries),
        # 填充 `repair_count`，让后续环节可以按名读取。
        "repair_count": sum(row["successful_repairs"] for row in entries),
        # 填充 `evolution_tokens`，让后续环节可以按名读取。
        "evolution_tokens": sum(row["dialog"]["usage"].get("total_tokens", 0) for row in entries),
        # 填充 `compression_model_tokens`，让后续环节可以按名读取。
        "compression_model_tokens": sum(row["dialog"].get("compression_model_tokens", 0) for row in entries),
        # 填充 `context_chars_removed`，让后续环节可以按名读取。
        "context_chars_removed": sum(row["dialog"].get("compression", {}).get("removed_chars", 0)
                                     # 对多行推导式中的输入继续遍历或筛选。
                                     for row in entries),
        # 填充 `repeated_observations`，让后续环节可以按名读取。
        "repeated_observations": sum(row["dialog"].get("compression", {}).get("duplicate_observations", 0)
                                     # 对多行推导式中的输入继续遍历或筛选。
                                     for row in entries),
        # 填充 `formal_tool_calls`，让后续环节可以按名读取。
        "formal_tool_calls": sum(len(attempts) for row in entries
                                 # 对多行推导式中的输入继续遍历或筛选。
                                 for attempts in row.get("formal", {}).get("tool_use", {}).values()),
        # 填充 `ablation_attempts`，让后续环节可以按名读取。
        "ablation_attempts": sum(len(row.get("formal", {}).get("ablation", [])) for row in entries),
        # 填充 `wall_seconds`，让后续环节可以按名读取。
        "wall_seconds": round(sum(row["seconds"] for row in entries), 3),
    # 结束当前多行结构。
    }


# 脚本入口：集中读取参数、执行操作并给出运行结果。
def main():
    # 调用 `ArgumentParser` 处理本步数据，保存为命令行参数解析器。
    parser = ArgumentParser(description=__doc__)
    # 配置命令行选项 `'--experiment'`。
    parser.add_argument("--experiment", choices=("A", "B", "minimal"), required=True)
    # 配置命令行选项 `'--previous'`。
    parser.add_argument("--previous", type=Path, required=True)
    # 配置命令行选项 `'--out'`。
    parser.add_argument("--out", type=Path, required=True)
    # 配置命令行选项 `'--provider'`。
    parser.add_argument("--provider", default="deepseek", choices=("deepseek",))
    # 配置命令行选项 `'--model'`。
    parser.add_argument("--model")
    # 配置命令行选项 `'--env-file'`。
    parser.add_argument("--env-file", type=Path)
    # 配置命令行选项 `'--image'`。
    parser.add_argument("--image", default="python:3.12-slim")
    # 配置命令行选项 `'--rounds'`。
    parser.add_argument("--rounds", type=int)
    # 配置命令行选项 `'--groups'`。
    parser.add_argument("--groups", nargs="+", choices=GROUPS)
    # 配置命令行选项 `'--resume'`。
    parser.add_argument("--resume", action="store_true")
    # 配置命令行选项 `'--rollback'`。
    parser.add_argument("--rollback", nargs=3, metavar=("VARIANT", "GROUP", "VERSION"))
    # 解析并校验用户给出的命令行参数，保存为命令行解析得到的参数。
    args = parser.parse_args()
    # 调用 `args.out.resolve` 处理本步数据，保存为`root`。
    root = args.out.resolve()
    # 按 `args.rounds or {'A': 5, 'B': 10, 'minimal': 2}[args.experiment]` 计算，保存为`rounds`。
    rounds = args.rounds or {"A": 5, "B": 10, "minimal": 2}[args.experiment]
    # 检查 `not 1 <= rounds <= 10`，满足该条件才走这个分支。
    if not 1 <= rounds <= 10:
        # 调用 `parser.error` 处理本步数据。
        parser.error("Rounds must be between 1 and 10")
    # 调用 `prepare` 处理本步数据，保存为`(datasets, files, hashes, seeds, variants)`。
    datasets, files, hashes, seeds, variants = prepare(args.previous, args.experiment)
    # 检查 `args.rollback`，满足该条件才走这个分支。
    if args.rollback:
        # 引用现有的 `args.rollback`，保存为`(variant, group, version)`。
        variant, group, version = args.rollback
        # 检查 `variant not in variants or group not in GROUPS`，满足该条件才走这个分支。
        if variant not in variants or group not in GROUPS:
            # 调用 `parser.error` 处理本步数据。
            parser.error("Invalid rollback target group or variant")
        # 调用 `rollback` 处理本步数据。
        rollback(root / variant / group, version)
        # 结束当前调用，不再执行后续分支。
        return
    # 调用 `build_models` 处理本步数据，保存为`(model_name, model, _)`。
    model_name, model, _ = build_models(args)
    # 调用 `ToolContainer` 处理本步数据，保存为候选工具使用的隔离容器。
    container = ToolContainer(args.image)
    # 用原样返回的 JSON 检查 Docker 工具容器能否正常执行。
    if container.invoke("def run(payload): return payload", {"ok": True}) != {"ok": True}:
        # 抛出 `RuntimeError('Container probe failed')`，阻止无效输入继续进入后续流程。
        raise RuntimeError("Container probe failed")
    # Minimal 对照默认只跑 Tool 和 Free，也允许通过参数缩小实验组。
    groups = list(dict.fromkeys(args.groups or (("tool", "free") if args.experiment == "minimal" else GROUPS)))
    # 创建本轮所需目录。
    root.mkdir(parents=True, exist_ok=args.resume)
    # 组织 `experiment`、`rounds`、`groups`、`variants`、`model` 等字段，保存为冻结后用于核对复跑条件的协议快照。
    manifest = {
        # 填充 `experiment`，让后续环节可以按名读取。
        "experiment": args.experiment, "rounds": rounds, "groups": groups, "variants": variants,
        # 填充 `model`，让后续环节可以按名读取。
        "model": model_name, "image": container.image, "shared_protocol": PROTOCOL,
        # 填充 `fixtures`，让后续环节可以按名读取。
        "fixtures": hashes, "split_sha256": sha256((args.previous / "suites.json").read_bytes()).hexdigest(),
        # 填充 `seeds`，让后续环节可以按名读取。
        "seeds": {group: seeds[group].version for group in groups},
        # 填充 `context`，让后续环节可以按名读取。
        "context": CONTEXT, "promotion": PROMOTION if args.experiment == "B" else PROTOCOL,
    # 结束当前多行结构。
    }
    # 调用 `list` 处理本步数据，保存为`manifest['variants']`。
    manifest["variants"] = list(variants)
    # 按 `root / 'protocol.json'` 计算，保存为`freeze`。
    freeze = root / "protocol.json"
    # 续跑必须完全匹配已冻结的协议、输入和起始版本。
    if args.resume and read(freeze) != manifest:
        # 抛出 `ValueError('Resume requires identical protocol, seeds and fixtures')`，阻止无效输入继续进入后续流程。
        raise ValueError("Resume requires identical protocol, seeds and fixtures")
    # 将当前状态持久化到指定路径。
    save(freeze, manifest)

    # 按 Harness 版本哈希缓存起始验证结果，避免为共享基线重复调用模型。
    def seed_validation(version):
        # 按 `root / f'seed-{version.version}.json'` 计算，保存为本次读取或写入的路径。
        path = root / f"seed-{version.version}.json"
        # 检查 `path.exists()`，满足该条件才走这个分支。
        if path.exists():
            # 从既有归档读取数据，将结果交回调用方。
            return read(path)
        # 执行一批对照评估，保存为返回给调用方的结果。
        result = evaluate(model, version, files["validation"], datasets["validation"], container, 3)
        # 将当前状态持久化到指定路径。
        save(path, result)
        # 引用现有的 返回给调用方的结果，将结果交回调用方。
        return result

    # 按记录的标识重建索引，保存为本组起始版本。
    initial = {group: seed_validation(seeds[group]) for group in groups}
    # 用架构和实验组的笛卡尔积形成独立对照组合。
    expected = [(variant, group) for variant in variants for group in groups]
    # 逐项遍历`variants`，当前项绑定到 `variant`。
    for variant in variants:
        # 创建本轮所需目录。
        (root / variant).mkdir(exist_ok=True)
    # 用上下文管理器管理 `ThreadPoolExecutor(max_workers=4)` 的生命周期。
    with ThreadPoolExecutor(max_workers=4) as pool:
        # 构造映射，保存为`futures`。
        futures = {}
        # 逐项遍历本次比较的期望值，当前项绑定到 `(variant, group)`。
        for variant, group in expected:
            # Original 用基础工作台，Minimal 用虚拟文件工作台，其他标签沿用 Compact 工作台。
            workspace = {"original": CandidateLab, "minimal": MinimalWorkspace}.get(variant, Workspace)
            # 只有实验 B 按对照标签选择晋升策略；小规模对照沿用 Stage 2.1。
            policy = variant if args.experiment == "B" else "stage21"
            # 调用 `pool.submit` 处理本步数据，保存为`futures[variant, group]`。
            futures[variant, group] = pool.submit(
                # 在当前多行表达式中加入 `evolve_group, root / variant / group, group, model, container, datasets, files`。
                evolve_group, root / variant / group, group, model, container, datasets, files,
                # 在当前多行表达式中加入 `initial[group], rounds, initial=seeds[group], workspace=workspace, policy=policy`。
                initial[group], rounds, initial=seeds[group], workspace=workspace, policy=policy,
            # 结束当前多行结构。
            )
        # 按记录的标识重建索引，保存为`results`。
        results = {pair: task.result() for pair, task in futures.items()}
    # 锁定每个对照组合的最终活动版本，再汇总结果。
    locked = {f"{variant}/{group}": version.version for (variant, group), version in results.items()}
    # 将当前状态持久化到指定路径。
    save(root / "locked.json", locked)
    # 按记录的标识重建索引，保存为`aggregate`。
    aggregate = {
        # 保留这段连续文本，它会与同一表达式的相邻片段拼接。
        f"{variant}/{group}": summary_for(root / variant / group) for variant, group in expected
    # 结束当前多行结构。
    }
    # 将当前状态持久化到指定路径。
    save(root / "report.json", {
        # 填充 `protocol`，让后续环节可以按名读取。
        "protocol": manifest, "locked": locked, "groups": aggregate,
        # 填充 `seed_validation`，让后续环节可以按名读取。
        "seed_validation": {group: metrics(rows) for group, rows in initial.items()},
    # 结束当前多行结构。
    })
    # 将这一步的状态输出到终端。
    print(f"Stage 2.2 experiment {args.experiment}: {root / 'report.json'}", flush=True)


# 仅直接运行脚本时执行入口；模块被导入时不启动。
if __name__ == "__main__":
    # 调用 `main` 处理本步数据。
    main()
