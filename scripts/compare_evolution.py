"""Compare independently evolving Prompt, Skill and Tool lineages."""

from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from hashlib import sha256
import json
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
    "prompt": "只返回 JSON 对象，text 为追加到现有行为 Prompt 的中文说明。",
    "skill": "只返回 JSON 对象，name 是英文小写技能名，text 为中文技能，第一行为标题，第二行为适用条件。",
    "tool": (
        "只返回 JSON 对象。name 为英文小写工具名，description 为运行者看到的用途和 payload 字段说明，"
        "text 为 Python 源码，提供 run(payload: dict) 返回 JSON 可序列化结果。"
        "仅使用标准库。输入数据由 Runtime 从查询结果传入，容器没有数据库访问和网络。"
        "给出 example_input 对象与 example_output 作为用于验证的自包含示例。"
    ),
}


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


def evaluate(model, version, fixture, tasks, container):
    snapshot = Harness(version.version, version.prompt + "\n\n" + FACTS,
                       MappingProxyType(dict(version.skills)))
    tools = [container.tool(name, description, source) for name, description, source in version.tools]
    return run(model, snapshot, fixture, tasks, extra_tools=tools, verbose=False)


def scores(records):
    return {row["id"]: row["correct"] for row in records}


def successful_call(records, name):
    return any(message.get("name") == name and message["type"] == "tool"
               and not message["content"].startswith("Tool error:")
               for row in records for message in row["messages"])


def failure_evidence(records):
    failures = [
        {"question": row["question"], "expected": row["expected"], "answer": row["answer"],
         "calls": [call for message in row["messages"] for call in message.get("tool_calls", [])],
         "results": [message["content"] for message in row["messages"] if message["type"] == "tool"]}
        for row in records if not row["correct"]
    ]
    return re.sub(r"\b(?:batch|order)-\d+\b", "<编号>", json.dumps(failures, ensure_ascii=False))


def evolve(group, directory, model, evolution_model, fixture, splits, rounds, container,
           initial_validation=None, checkpoint=None):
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
        development = evaluate(model, parent, fixture, splits["development"], container)
        entry = {"generation": generation, "parent": parent.version, "development": development,
                 "parent_validation": validation, "accepted": False}
        rounds_log.append(entry)
        if all(scores(development).values()):
            entry["reason"] = "All development tasks passed"
            entry["active"] = parent.version
            write_json(directory / "rounds.json", rounds_log)
            write_json(directory / "active.json", {"version": parent.version, **asdict(parent)})
            break
        instruction = (
            "你负责改进采购助手。利用开发失败轨迹找一个能泛化的改动。禁止硬编码案例编号和参考答案。"
            + RULES[group]
        )
        prior = [
            {"proposal": row.get("proposal"), "accepted": row["accepted"],
             "scores": scores(row.get("candidate_validation", [])), "reason": row.get("reason")}
            for row in rounds_log[:-1]
        ]
        prompt = (
            f"固定业务口径：{FACTS}\n当前版本：{json.dumps(asdict(parent), ensure_ascii=False)}"
            f"\n以前尝试的验证摘要：{json.dumps(prior, ensure_ascii=False)}"
            f"\n本轮开发失败：{failure_evidence(development)}"
        )
        try:
            raw = evolution_model.invoke([("system", instruction), ("user", prompt)]).content
            entry["raw"] = raw
            proposal = json.loads(raw)
            entry["proposal"] = proposal
            child = derive(parent, group, proposal)
            entry["candidate"] = child.version
            if group == "tool":
                actual = container.invoke(proposal["text"], proposal["example_input"])
                if not same_value(actual, proposal["example_output"]):
                    raise ValueError("Generated smoke example failed in isolation")
            revised = evaluate(model, child, fixture, splits["validation"], container)
            entry["candidate_validation"] = revised
            used = group != "tool" or successful_call(revised, component_name(proposal["name"]))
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
    parser.add_argument("--rounds", type=int, default=2)
    parser.add_argument("--continue-from", type=Path)
    parser.add_argument("--groups", nargs="+", choices=list(RULES), default=list(RULES))
    parser.add_argument("--tool-image", default="python:3.12-slim")
    args = parser.parse_args()
    if not 1 <= args.rounds <= 10:
        parser.error("--rounds must be between 1 and 10")
    output = args.out.resolve()
    output.mkdir(parents=True, exist_ok=False)
    fixture = output / "fixture.sqlite"
    splits = benchmark(fixture)
    blocked = {}
    container = None
    groups = list(dict.fromkeys(args.groups))
    if "tool" in groups:
        try:
            container = ToolContainer(args.tool_image)
            if container.invoke("def run(payload):\n    return payload", {"ok": True}) != {"ok": True}:
                raise ValueError("Container preflight returned an unexpected result")
        except FileNotFoundError:
            blocked["tool"] = "Docker CLI is not installed or not on PATH"
        except (OSError, subprocess.SubprocessError, ValueError) as exc:
            blocked["tool"] = f"{type(exc).__name__}: {exc}"
        if "tool" in blocked:
            groups.remove("tool")
            print(f"tool blocked: {blocked['tool']}", flush=True)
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
        ):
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
        initial_validation = evaluate(model, BASELINE, fixture, training["validation"], container)
    write_json(output / "initial-validation.json", initial_validation)
    with ThreadPoolExecutor(max_workers=3 if args.provider == "deepseek" else 1) as pool:
        futures = {
            group: pool.submit(evolve, group, output / group, model, evolution_model, fixture,
                               training, args.rounds, container, initial_validation, checkpoints.get(group))
            for group in groups
        }
        versions = {"baseline": BASELINE, **{group: task.result() for group, task in futures.items()}}
    locked = {group: value.version for group, value in versions.items()}
    write_json(output / "locked.json", locked)
    # A rejected group shares the exact baseline result, even if the provider is nondeterministic.
    unique = {version.version: version for version in versions.values()}
    with ThreadPoolExecutor(max_workers=3 if args.provider == "deepseek" else 1) as pool:
        futures = {
            key: pool.submit(evaluate, model, version, fixture, splits["test"], container)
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
        "fixture_sha256": fixture_hash,
        "continued_from": str(args.continue_from) if args.continue_from else None,
        "accuracy": {group: sum(scores(rows).values()) for group, rows in results.items()},
        "test": results,
    }
    write_json(output / "report.json", report)
    print(f"Independent test scores: {report['accuracy']}", flush=True)


if __name__ == "__main__":
    main()
