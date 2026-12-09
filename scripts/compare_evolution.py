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


BASELINE = ExperimentVersion(
    "你是采购分析助手。调用只读查询取得证据后，按用户要求回答。", (), ()
)
RULES = {
    "prompt": "只能编辑 Prompt 行为文本。",
    "skill": "只能编辑 Skills。SKILL.md 第一行为标题，第二行为适用条件。",
    "tool": "只能编辑 Tools。",
    "free": "自主选择 Prompt、Skills、Tools 的任意子集，可在一个候选内联动修改。",
}
EDIT_PROTOCOL = (
    '返回 JSON {"edits":[...]}，最多六条。每条包含 kind (prompt、skill 或 tool) 和 op。'
    "Prompt 的 op 是 append 或 rewrite，text 是要追加或完整替换的文本。"
    "Skill 和 Tool 的 op 是 add、modify、delete 或 merge，name 是英文组件名。"
    "新增或修改提供 text，删除仅需 name，合并还需 sources（至少两个现有组件名）和合并后的 text。"
    "Tool 的 text 是 Python 源码，必须实现 run(payload: dict) 并返回 JSON 值。"
    "每个新建或修改的 Tool 还需 description、example_input 对象、example_output。"
    "容器无网络及凭据，Tool 的输入只能由 Runtime 从只读查询结果传入。"
)


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


def evaluate(model, version, fixture, tasks, container, repeats=1, *, facts=FACTS):
    snapshot = Harness(version.version, version.prompt + "\n\n" + facts,
                       MappingProxyType(dict(version.skills)))
    tools = [container.tool(name, description, source) for name, description, source in version.tools]
    tagged = [
        (f"{identifier}#{repeat + 1}" if repeats > 1 else identifier, question, expected)
        for repeat in range(repeats) for identifier, question, expected in tasks
    ]
    with ThreadPoolExecutor(max_workers=5) as pool:
        jobs = [
            pool.submit(run, model, snapshot, fixture, [task], extra_tools=tools, verbose=False)
            for task in tagged
        ]
        return [job.result()[0] for job in jobs]


def scores(records):
    return {row["id"]: row["correct"] for row in records}


def metrics(records):
    totals = {"correct": sum(scores(records).values()), "attempts": len(records),
              "seconds": round(sum(row["seconds"] for row in records), 3)}
    for key in ("input_tokens", "output_tokens", "total_tokens"):
        totals[key] = sum((message.get("usage_metadata") or {}).get(key, 0)
                          for row in records for message in row["messages"])
    return totals


def successful_calls(records, name):
    return [row["id"] for row in records if any(
        message.get("name") == name and message["type"] == "tool"
        and not message["content"].startswith("Tool error:")
        for message in row["messages"]
    )]


def component_diff(parent, child):
    def changes(before, after):
        return {
            "added": sorted(after.keys() - before.keys()),
            "removed": sorted(before.keys() - after.keys()),
            "modified": sorted(name for name in before.keys() & after.keys()
                               if before[name] != after[name]),
        }

    return {
        "prompt": list(unified_diff(parent.prompt.splitlines(), child.prompt.splitlines(),
                                    fromfile="parent", tofile="candidate", lineterm="")),
        "skills": changes(dict(parent.skills), dict(child.skills)),
        "tools": changes({tool[0]: tool[1:] for tool in parent.tools},
                         {tool[0]: tool[1:] for tool in child.tools}),
    }


def archive_candidate(directory, generation, child):
    folder = directory / f"candidate-{generation:02d}"
    folder.mkdir()
    write_json(folder / "harness.json", {"version": child.version, **asdict(child)})
    (folder / "prompt.md").write_text(child.prompt, encoding="utf-8")
    for name, text in child.skills:
        path = folder / "skills" / name / "SKILL.md"
        path.parent.mkdir(parents=True)
        path.write_text(text, encoding="utf-8")
    for name, _, source in child.tools:
        path = folder / "tools" / f"{name}.py"
        path.parent.mkdir(exist_ok=True)
        path.write_text(source, encoding="utf-8")


def failure_evidence(records):
    failures = [
        {"question": row["question"], "expected": row["expected"], "answer": row["answer"],
         "calls": [call for message in row["messages"] for call in message.get("tool_calls", [])],
         "results": [message["content"] for message in row["messages"] if message["type"] == "tool"]}
        for row in records if not row["correct"]
    ]
    return re.sub(r"\b(?:batch|order)-\d+\b", "<编号>", json.dumps(failures, ensure_ascii=False))


def evolve(group, directory, model, evolution_model, fixture, splits, rounds, container,
           initial_validation=None, checkpoint=None, repeats=1, development_window=None):
    directory.mkdir()
    parent = BASELINE
    validation = initial_validation
    if validation is None:
        validation = evaluate(model, parent, fixture, splits["validation"], container)
    rounds_log = []
    if checkpoint is not None:
        parent, validation, rounds_log = checkpoint
    first = len(rounds_log) + 1
    for generation in range(first, first + rounds):
        print(f"{group} round {generation}, parent {parent.version[:12]}", flush=True)
        started = perf_counter()
        development_cases = splits["development"]
        if development_window:
            offset = (generation - 1) * development_window
            development_cases = [
                development_cases[(offset + index) % len(development_cases)]
                for index in range(development_window)
            ]
        development = evaluate(model, parent, fixture, development_cases, container)
        entry = {"generation": generation, "parent": parent.version, "development": development,
                 "parent_validation": validation, "accepted": False}
        rounds_log.append(entry)
        instruction = (
            "你负责改进采购助手。根据开发轨迹提出一项能泛化的改动。禁止硬编码案例编号和参考答案。"
            "当前子集若全对，可以降低模型和工具成本或提升稳健性，但不得改变固定口径。"
            + RULES[group] + EDIT_PROTOCOL
        )
        prior = [
            {"proposal": row.get("proposal"), "accepted": row["accepted"],
             "validation": metrics(row.get("candidate_validation", [])), "reason": row.get("reason")}
            for row in rounds_log[:-1]
        ]
        prompt = (
            f"固定业务口径：{FACTS}\n当前版本：{json.dumps(asdict(parent), ensure_ascii=False)}"
            f"\n以前尝试的验证摘要：{json.dumps(prior, ensure_ascii=False)}"
            f"\n本轮开发失败：{failure_evidence(development)}"
        )
        try:
            proposal_started = perf_counter()
            response = evolution_model.invoke([("system", instruction), ("user", prompt)])
            entry["evolution_usage"] = response.usage_metadata
            entry["evolution_seconds"] = round(perf_counter() - proposal_started, 3)
            raw = response.content
            entry["raw"] = raw
            proposal = json.loads(raw)
            entry["proposal"] = proposal
            child = derive(parent, group, proposal)
            entry["candidate"] = child.version
            entry["diff"] = component_diff(parent, child)
            archive_candidate(directory, generation, child)
            changed = set(entry["diff"]["tools"]["added"] + entry["diff"]["tools"]["modified"])
            edits = proposal.get("edits") or [{**proposal, "kind": group}]
            examples = {
                component_name(edit["name"]): edit for edit in edits
                if edit["kind"] == "tool" and edit.get("op") != "delete"
            }
            for name, _, source in child.tools:
                if name in changed:
                    example = examples[name]
                    actual = container.invoke(source, example["example_input"])
                    if not same_value(actual, example["example_output"]):
                        raise ValueError("Generated smoke example failed in isolation")
            revised = evaluate(model, child, fixture, splits["validation"], container, repeats)
            entry["candidate_validation"] = revised
            parent_scores, child_scores = scores(validation), scores(revised)
            entry["regressions"] = [key for key in parent_scores if parent_scores[key] and not child_scores[key]]
            entry["improvements"] = [key for key in parent_scores if not parent_scores[key] and child_scores[key]]
            uses = {name: successful_calls(revised, name) for name in sorted(changed)}
            used = all(uses.values())
            entry["tool_use"] = uses
            if changed and used:
                ablated = ExperimentVersion(child.prompt, child.skills,
                                           tuple(tool for tool in child.tools if tool[0] not in changed),
                                           child.parent)
                impacted = set().union(*map(set, uses.values()))
                cases = [case for case in splits["validation"]
                         if any(key.split("#")[0] == case[0] for key in impacted)]
                control = evaluate(model, ablated, fixture, cases, container, repeats)
                entry["tool_ablation"] = control
                entry["tool_contribution_cases"] = [
                    key for key, correct in scores(control).items()
                    if key in impacted and not correct and child_scores[key]
                ]
            comparable = not any(row.get("error") for row in [*validation, *revised])
            entry["accepted"] = comparable and used and decide(scores(validation), scores(revised))
            if entry["accepted"]:
                parent, validation = child, revised
            elif not comparable:
                entry["reason"] = "Validation contained a model or transport error"
            else:
                entry["reason"] = "Validation did not improve without regressions" if used else (
                    "No successful candidate Tool call in validation"
                )
        except (APIError, RequestError, ResponseError, KeyError, TypeError, ValueError,
                AttributeError, OSError, subprocess.SubprocessError) as exc:
            entry["reason"] = f"{type(exc).__name__}: {exc}"
        entry["active"] = parent.version
        entry["wall_seconds"] = round(perf_counter() - started, 3)
        entry["metrics"] = {
            "development": metrics(development),
            "parent_validation": metrics(entry["parent_validation"]),
            "candidate_validation": metrics(entry.get("candidate_validation", [])),
            "tool_ablation": metrics(entry.get("tool_ablation", [])),
        }
        write_json(directory / "rounds.json", rounds_log)
        write_json(directory / "active.json", {"version": parent.version, **asdict(parent)})
    return parent


def load_checkpoint(directory, baseline_validation):
    active = json.loads((directory / "active.json").read_text(encoding="utf-8"))
    parent = ExperimentVersion(
        active["prompt"], tuple(map(tuple, active["skills"])), tuple(map(tuple, active["tools"])),
        active["parent"],
    )
    history = json.loads((directory / "rounds.json").read_text(encoding="utf-8"))
    accepted = next((row for row in reversed(history) if row["accepted"]), None)
    expected = accepted["candidate"] if accepted else BASELINE.version
    if parent.version != active["version"] or parent.version != expected:
        raise ValueError("Active Harness does not match its accepted lineage")
    return parent, accepted["candidate_validation"] if accepted else baseline_validation, history


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--provider", choices=("ollama", "deepseek"), default="ollama")
    parser.add_argument("--model")
    parser.add_argument("--env-file", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--suite", choices=("stage1", "stage2"), default="stage2")
    parser.add_argument("--repeats", type=int, choices=(1, 2, 3), default=2)
    parser.add_argument("--continue-from", type=Path)
    parser.add_argument("--groups", nargs="+", choices=list(RULES), default=list(RULES))
    parser.add_argument("--tool-image", default="python:3.12-slim")
    args = parser.parse_args()
    if not 1 <= args.rounds <= 10:
        parser.error("--rounds must be between 1 and 10")
    output = args.out.resolve()
    output.mkdir(parents=True, exist_ok=False)
    fixture = output / "fixture.sqlite"
    splits = benchmark(fixture, stage_two=args.suite == "stage2")
    write_json(output / "benchmark.json", splits)
    blocked = {}
    container = None
    groups = list(dict.fromkeys(args.groups))
    container_groups = set(groups) & {"tool", "free"}
    if container_groups:
        try:
            container = ToolContainer(args.tool_image)
            if container.invoke("def run(payload):\n    return payload", {"ok": True}) != {"ok": True}:
                raise ValueError("Container preflight returned an unexpected result")
        except FileNotFoundError:
            blocked["tool"] = "Docker CLI is not installed or not on PATH"
        except (OSError, subprocess.SubprocessError, ValueError) as exc:
            blocked["tool"] = f"{type(exc).__name__}: {exc}"
        if "tool" in blocked:
            reason = blocked.pop("tool")
            for group in sorted(container_groups):
                blocked[group] = reason
                groups.remove(group)
                print(f"{group} blocked: {reason}", flush=True)
    write_json(output / "preflight.json", {"groups": groups, "blocked": blocked})
    model_name, model, evolution_model = build_models(args)
    # The evolution workers receive only development and validation tasks.
    training = {key: splits[key] for key in ("development", "validation")}
    fixture_hash = sha256(fixture.read_bytes()).hexdigest()
    previous = None
    checkpoints = {}
    if args.continue_from is not None:
        previous = json.loads((args.continue_from / "report.json").read_text(encoding="utf-8"))
        if (previous["model"], previous["provider"], previous["fixture_sha256"]) != (
            model_name, args.provider, fixture_hash
        ) or previous.get("repeats", 1) != args.repeats:
            parser.error("Continuation requires the same provider, model and benchmark fixture")
        initial_validation = json.loads(
            (args.continue_from / "initial-validation.json").read_text(encoding="utf-8")
        )
        checkpoints = {
            group: load_checkpoint(args.continue_from / group, initial_validation)
            for group in groups if group in previous["versions"]
        }
        for group, (version, _, _) in checkpoints.items():
            if previous["versions"][group] != version.version:
                parser.error(f"{group} active version differs from the previously locked version")
    else:
        initial_validation = evaluate(model, BASELINE, fixture, training["validation"], container, args.repeats)
    write_json(output / "initial-validation.json", initial_validation)
    with ThreadPoolExecutor(max_workers=3 if args.provider == "deepseek" else 1) as pool:
        futures = {
            group: pool.submit(evolve, group, output / group, model, evolution_model, fixture,
                               training, args.rounds, container, initial_validation, checkpoints.get(group),
                               args.repeats, 4 if args.suite == "stage2" else None)
            for group in groups
        }
        versions = {"baseline": BASELINE, **{group: task.result() for group, task in futures.items()}}
    locked = {group: value.version for group, value in versions.items()}
    write_json(output / "locked.json", locked)
    # A rejected group shares the exact baseline result, even if the provider is nondeterministic.
    unique = {version.version: version for version in versions.values()}
    with ThreadPoolExecutor(max_workers=3 if args.provider == "deepseek" else 1) as pool:
        futures = {
            key: pool.submit(evaluate, model, version, fixture, splits["test"], container, args.repeats)
            for key, version in unique.items()
            if previous is None or key not in previous["versions"].values()
        }
        cached = {} if previous is None else {
            version: previous["test"][group] for group, version in previous["versions"].items()
        }
        results = {
            group: cached[version.version] if version.version in cached else futures[version.version].result()
            for group, version in versions.items()
        }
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
    write_json(output / "report.json", report)
    print(f"Independent test scores: {report['accuracy']}", flush=True)


if __name__ == "__main__":
    main()
