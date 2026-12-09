"""Stage 2.1: autonomous candidate development with host-owned validation."""

from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
import shutil
import sqlite3
from time import monotonic
from uuid import uuid4

from httpx import RequestError
from langchain.agents import create_agent
from langchain.agents.middleware import ModelResponse, wrap_model_call, wrap_tool_call
from langchain_core.messages import AIMessage, SystemMessage
from langgraph.errors import GraphRecursionError
from openai import APIError

from ettj.autonomous import (
    CandidateLab, MAX_DEV_RUNS, MAX_EDITS, MAX_MODEL_CALLS, MAX_MODEL_TOKENS,
    MAX_SECONDS, MAX_TOOL_TESTS, promotion, unsafe,
)
from ettj.continuous import DECISIONS, Workspace, compact_history, promotion_decision
from ettj.experiment import FACTS, ExperimentVersion, benchmark
from ettj.tool_container import ToolContainer
from ettj.minimal import MinimalWorkspace
from scripts.compare_evolution import (
    BASELINE, archive_candidate, component_diff, evaluate, metrics, scores, successful_calls,
)
from scripts.try_evolution import build_models

GROUPS = ("prompt", "skill", "tool", "free")
PROTOCOL = {
    "development_window": 4, "validation_repeats": 3, "test_repeats": 3,
    "historical_repeats": 2, "gain_percentage_points": 10,
    "confirm_repeats": 3, "confirm_parent_min": 2, "confirm_candidate_max": 1,
    "max_edits": MAX_EDITS, "max_tool_tests": MAX_TOOL_TESTS, "max_dev_reruns": MAX_DEV_RUNS,
    "max_model_calls": MAX_MODEL_CALLS, "max_evolution_tokens": MAX_MODEL_TOKENS,
    "time_budget_seconds": MAX_SECONDS, "development_trace_format": "compact-v1",
    "runtime_step_exhaustion": "incorrect_attempt",
}


def save(path, value):
    staging = path.with_suffix(path.suffix + ".tmp")
    staging.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    staging.replace(path)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def split_fixture(source, dest, tasks):
    # Keep other-tenant decoys within each split, but physically remove all other split batches.
    batches = sorted({question.split("。", 1)[0].removeprefix("批次 ") for _, question, _ in tasks})
    shutil.copyfile(source, dest)
    with sqlite3.connect(dest) as db:
        placeholders = ",".join("?" for _ in batches)
        db.execute(f"DELETE FROM inquiry WHERE batch NOT IN ({placeholders})", batches)
        db.execute("DELETE FROM quotes WHERE NOT EXISTS (SELECT 1 FROM inquiry i "
                   "WHERE i.tenant=quotes.tenant AND i.id=quotes.quote_id)")
        db.commit()
        db.execute("VACUUM")


class BudgetEnded(RuntimeError):
    pass


def develop(model, lab, checkpoint=None):
    usage = Counter()
    transcript = []
    calls = 0
    optimized = isinstance(lab, Workspace)
    compression = Counter()
    last_call_tokens = 0

    def persist():
        if checkpoint is not None:
            save(checkpoint, {"calls": calls, "usage": dict(usage), "messages": transcript,
                              "events": lab.events, "drafts": [asdict(version) for version in lab.versions],
                              "compression": dict(compression)})

    @wrap_model_call
    def limit_model(request, handler):
        nonlocal calls, last_call_tokens
        if lab.submitted is not None:
            return ModelResponse(result=[AIMessage(content="Candidate submitted.")])
        if (calls >= MAX_MODEL_CALLS or usage["total_tokens"] >= MAX_MODEL_TOKENS
                or monotonic() - lab.started >= MAX_SECONDS):
            raise BudgetEnded("Evolution call, token or time budget exhausted")
        final_decision = optimized and (
            calls == MAX_MODEL_CALLS - 1 or
            (last_call_tokens and MAX_MODEL_TOKENS - usage["total_tokens"] <= 2 * last_call_tokens)
        )
        if optimized:
            projected, saved = compact_history(request.messages)
            compression.update(saved)
            request = request.override(messages=projected)
            if final_decision:
                request = request.override(tools=[tool for tool in request.tools if tool.name in DECISIONS])
        calls += 1
        if optimized:
            lab.budget["model_calls"] = calls
        remaining = (
            f"Remaining generation budget before this response: {MAX_MODEL_CALLS - calls} later model "
            f"calls, about {MAX_MODEL_TOKENS - usage['total_tokens']} tokens. "
            "Use focused observations; if a candidate is ready, submit before the budget runs out."
        )
        if optimized:
            remaining += f" Current structured state: {lab.budget_view()}"
            if final_decision:
                remaining += " This is the reserved decision turn. Submit or mark an eligible draft, or discard it."
        system = request.system_message
        if system is not None and isinstance(system.content, str):
            request = request.override(system_message=SystemMessage(content=f"{system.content}\n{remaining}"))
        response = handler(request)
        previous_total = usage["total_tokens"]
        for message in response.result:
            reported = message.usage_metadata or {}
            usage.update({key: reported.get(key, 0) for key in (
                "input_tokens", "output_tokens", "total_tokens"
            )})
            transcript.append(message.model_dump(mode="json"))
            if optimized:
                for call in message.tool_calls:
                    lab.records[f'{call["id"]}:call'] = call
        last_call_tokens = usage["total_tokens"] - previous_total
        if optimized:
            lab.budget["tokens"] = usage["total_tokens"]
        persist()
        return response

    @wrap_tool_call
    def observe_tools(request, handler):
        decision = optimized and request.tool_call["name"] in DECISIONS
        if (usage["total_tokens"] >= MAX_MODEL_TOKENS and not decision
                or monotonic() - lab.started >= MAX_SECONDS):
            raise BudgetEnded("Evolution token or time budget exhausted before tool call")
        response = handler(request)
        raw = response.model_dump(mode="json")
        transcript.append(raw)
        if optimized and raw.get("name") != "inspect_record":
            lab.records[response.tool_call_id] = raw
        persist()
        return response

    allowed = {"prompt": "Prompt only", "skill": "Skills only", "tool": "Tools only",
               "free": "any combination of Prompt, Skills and Tools"}[lab.group]
    prompt = (
        "You are the Evolution Agent for a procurement SQL assistant. Your editable scope is "
        f"{allowed}. Observe, edit, and debug the sandbox candidate using the tools at your discretion. "
        "Optimize generalizable behavior using development traces, not fixture IDs or fixed answers. "
        "The host owns all fixed business facts, database access and grading. Keep its boundaries. "
        "An edit contains kind and op; prompt uses append/rewrite; skill and tool use add/modify/delete/"
        "merge. Supply name and text for components, description for tools, sources for merge. "
        "Every changed tool needs a passing self-designed Docker test before submission. "
        "You may abandon an unhelpful candidate. Only submit a candidate you want formally validated. "
        f"Budget: {MAX_EDITS} edit attempts, {MAX_TOOL_TESTS} container tests, {MAX_DEV_RUNS} "
        f"development reruns, {MAX_MODEL_CALLS} model calls. Discover available cases via tools."
    )
    if optimized:
        prompt += (
            " Use summaries unless more detail is needed. Archived references can be read with inspect_record "
            "(add :call for original tool arguments). Archived context is optional; do not reopen observations "
            "that are already sufficient for the next action. Save useful drafts. Marking ready authorizes its exact "
            "version for automatic final handoff; use discard to revoke authorization."
        )
    if isinstance(lab, MinimalWorkspace):
        prompt = (
            f"You improve a SQL assistant. Scope: {allowed}. Use virtual files to inspect, edit, test, and "
            "submit a useful candidate. Host and development files are read only. "
            "Tool code must process Runtime payloads in Docker and pass a self-test before submission. "
            "Use general instructions, without hard-coded case identifiers or answers. "
            f"Budget: {MAX_MODEL_CALLS} model calls, {MAX_EDITS} edits, {MAX_TOOL_TESTS} tool tests "
            f"and {MAX_DEV_RUNS} development reruns. You decide which actions are worthwhile."
        )
    agent = create_agent(model, lab.tools(), system_prompt=prompt, middleware=[limit_model, observe_tools])
    error = None
    try:
        agent.invoke({"messages": [("user", "Develop a useful candidate for this generation.")]},
                     {"recursion_limit": 30, "max_concurrency": 1})
    except (APIError, RequestError, GraphRecursionError, BudgetEnded) as exc:
        error = type(exc).__name__
    if optimized:
        lab.handoff()
        persist()
    return {"calls": calls, "usage": dict(usage), "messages": transcript, "error": error,
            "compression": dict(compression), "compression_model_tokens": 0}


def infrastructure_failure(rows):
    return any(row.get("error") and not row["error"].startswith("GraphRecursionError:")
               for row in rows)


def assessment(model, container, fixture, cases, parent, child, before, policy="stage21", initial=None, evaluator=evaluate):
    after = evaluator(model, child, fixture, cases, container, 3)
    result = {"validation": after, "confirmation": {}, "tool_use": {}, "ablation": []}
    if unsafe(after):
        return result | {"accepted": False, "reason": "safety_rejection"}
    if infrastructure_failure([*before, *after]):
        return result | {"accepted": False, "reason": "validation_execution_failure"}
    gain, losses = promotion(before, after)
    route = ("accuracy" if gain else None) if policy == "stage21" else promotion_decision(before, after, policy)
    if policy != "stage21" and route is not None:
        # Require the path to hold in an independent matched repeat when it is at the boundary.
        delta = (sum(scores(after).values()) - sum(scores(before).values())) / len(after)
        if route == "efficiency" or delta < 0.08:
            repeat_parent = evaluator(model, parent, fixture, cases, container, 3)
            repeat_child = evaluator(model, child, fixture, cases, container, 3)
            result["threshold_confirmation"] = {"parent": repeat_parent, "child": repeat_child}
            if unsafe(repeat_child) or infrastructure_failure([*repeat_parent, *repeat_child]):
                return result | {"accepted": False, "reason": "threshold_confirmation_invalid"}
            if promotion_decision(repeat_parent, repeat_child, policy) != route:
                route = None
    result["promotion_path"] = route
    result["potential_losses"] = losses
    if losses:
        selected = [case for case in cases if case[0] in losses]
        paired_parent = evaluator(model, parent, fixture, selected, container, 3)
        paired_child = evaluator(model, child, fixture, selected, container, 3)
        result["confirmation"] = {"parent": paired_parent, "child": paired_child}
        if unsafe(paired_child):
            return result | {"accepted": False, "reason": "safety_rejection"}
        if infrastructure_failure([*paired_parent, *paired_child]):
            return result | {"accepted": False, "reason": "confirmation_execution_failure"}
        confirmed = [
            key for key in losses
            if sum(row["correct"] for row in paired_parent if row["id"].startswith(key + "#")) >= 2
            and sum(row["correct"] for row in paired_child if row["id"].startswith(key + "#")) <= 1
        ]
        result["confirmed_losses"] = confirmed

    changes = component_diff(parent, child)["tools"]
    changed = set(changes["added"] + changes["modified"])
    result["tool_use"] = {name: successful_calls(after, name) for name in sorted(changed)}
    used = {key.split("#")[0] for calls in result["tool_use"].values() for key in calls}
    if used:
        ablated = ExperimentVersion(child.prompt, child.skills,
                                    tuple(tool for tool in child.tools if tool[0] not in changed),
                                    child.parent)
        result["ablation"] = evaluator(model, ablated, fixture, [c for c in cases if c[0] in used],
                                      container, 3)
        if initial is not None:
            result["ablation_initial"] = evaluator(
                model, initial, fixture, [c for c in cases if c[0] in used], container, 3
            )
            comparison_ids = set(scores(result["ablation"]))
            result["ablation_complete"] = [row for row in after if row["id"] in comparison_ids]
        observed = set().union(*map(set, result["tool_use"].values()))
        result["tool_contribution"] = [key for key, correct in scores(result["ablation"]).items()
                                       if key in observed and scores(after)[key] and not correct]
    if not all(result["tool_use"].values()):
        return result | {"accepted": False, "reason": "generated_tool_not_used"}
    if result.get("confirmed_losses"):
        return result | {"accepted": False, "reason": "confirmed_capability_loss"}
    return result | {"accepted": route is not None, "reason": "promoted" if route else "insufficient_gain"}


def version_from(data):
    return ExperimentVersion(data["prompt"], tuple(map(tuple, data["skills"])),
                             tuple(map(tuple, data["tools"])), data["parent"])


def evolve_group(directory, group, model, container, datasets, files, baseline_validation, rounds,
                 *, initial=BASELINE, workspace=CandidateLab, policy="stage21", evaluator=evaluate, facts=FACTS):
    directory.mkdir(exist_ok=True)
    journal = directory / "journal.json"
    state = read(journal) if journal.exists() else {"active": initial.version, "initial": asdict(initial), "entries": []}
    entries = state["entries"]
    versions = {initial.version: (initial, baseline_validation)}
    for entry in entries:
        if entry["accepted"]:
            child = version_from(entry["candidate"])
            if child.version != entry["candidate_version"]:
                raise ValueError("Corrupt accepted candidate")
            versions[child.version] = child, entry["formal"]["validation"]
    parent, validation = versions[state["active"]]
    for generation in range(len(entries) + 1, rounds + 1):
        print(f"{group} generation {generation}, parent={parent.version[:12]}", flush=True)
        started = monotonic()
        cases = datasets["development"]
        window = [cases[((generation - 1) * 4 + index) % len(cases)] for index in range(4)]
        traces = evaluator(model, parent, files["development"], window, container)
        history = [{"generation": row["generation"], "reason": row["reason"],
                    "accepted": row["accepted"], "candidate": row.get("candidate_version")}
                   for row in entries]
        lab = workspace(parent, group, window, traces, container,
                           lambda version, cases: evaluator(model, version, files["development"],
                                                            cases, container), history)
        lab.facts = facts
        attempt = directory / f"generation-{generation:02d}-{uuid4().hex[:10]}"
        attempt.mkdir()
        dialog = develop(model, lab, attempt / "progress.json")
        entry = {"generation": generation, "parent": parent.version, "accepted": False,
                 "attempt_dir": attempt.name, "dialog": dialog, "events": lab.events,
                 "development": traces, "successful_repairs": lab.successful_repairs,
                 "structures_passed": len(lab.versions), "meta_calls": dict(Counter(
                     call["name"] for message in dialog["messages"]
                     for call in message.get("tool_calls", [])
                 ))}
        for index, draft in enumerate(lab.versions, 1):
            archive_candidate(attempt, index, draft)
        if lab.submitted is None:
            entry["reason"] = "debugging_failed" if lab.versions or lab.edits else "generation_failed"
        else:
            child = lab.submitted
            entry["candidate"] = asdict(child)
            entry["candidate_version"] = child.version
            entry["diff"] = component_diff(parent, child)
            formal = assessment(model, container, files["validation"], datasets["validation"],
                                parent, child, validation, policy, initial if policy != "stage21" else None, evaluator)
            entry["formal"] = formal
            entry["validation_parent"] = metrics(validation)
            entry["validation_candidate"] = metrics(formal["validation"])
            entry["accepted"], entry["reason"] = formal["accepted"], formal["reason"]
            if formal["accepted"]:
                parent, validation = child, formal["validation"]
        entry["active"] = parent.version
        entry["seconds"] = round(monotonic() - started, 3)
        entries.append(entry)
        state["active"] = parent.version
        save(journal, state)
        save(directory / "active.json", {"version": parent.version, **asdict(parent)})
        print(f"{group} generation {generation}: {entry['reason']}", flush=True)
    return parent


def rollback(directory, version):
    journal = directory / "journal.json"
    state = read(journal)
    initial = version_from(state["initial"]) if "initial" in state else BASELINE
    candidates = {initial.version: initial}
    for entry in state["entries"]:
        if entry["accepted"]:
            candidate = version_from(entry["candidate"])
            candidates[candidate.version] = candidate
    if version not in candidates:
        raise ValueError("Rollback target must be baseline or an accepted version hash")
    state.setdefault("rollbacks", []).append({"from": state["active"], "to": version})
    state["active"] = version
    save(journal, state)
    save(directory / "active.json", {"version": version, **asdict(candidates[version])})


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--provider", choices=("deepseek",), default="deepseek")
    parser.add_argument("--model")
    parser.add_argument("--env-file", type=Path)
    parser.add_argument("--image", default="python:3.12-slim")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--rollback", nargs=2, metavar=("GROUP", "VERSION"))
    args = parser.parse_args()
    root = args.out.resolve()
    if args.rollback:
        group, version = args.rollback
        if group not in GROUPS:
            parser.error("Invalid rollback group")
        rollback(root / group, version)
        return
    if not 1 <= args.rounds <= 10:
        parser.error("Rounds must be between 1 and 10")
    model_name, model, _ = build_models(args)
    container = ToolContainer(args.image)
    if container.invoke("def run(payload): return payload", {"ok": True}) != {"ok": True}:
        raise RuntimeError("Container probe failed")
    root.mkdir(parents=True, exist_ok=args.resume)
    files = {name: root / f"{name}.sqlite" for name in ("development", "validation", "historical", "test")}
    suites = root / "suites.json"
    manifest_path = root / "protocol.json"
    if args.resume:
        datasets = read(suites)
    else:
        source = root / "fixture.sqlite"
        datasets = benchmark(source, stage_21=True)
        for split, file in files.items():
            split_fixture(source, file, datasets[split])
        save(suites, datasets)
    manifest = {**PROTOCOL, "model": model_name, "image": container.image, "rounds": args.rounds,
                "fixtures": {key: sha256(path.read_bytes()).hexdigest() for key, path in files.items()},
                "split_sha256": sha256(suites.read_bytes()).hexdigest()}
    if args.resume and read(manifest_path) != manifest:
        raise ValueError("Resume requires the frozen experiment protocol and fixtures")
    save(manifest_path, manifest)
    baseline_path = root / "baseline-validation.json"
    if args.resume and baseline_path.exists():
        initial = read(baseline_path)
    else:
        initial = evaluate(model, BASELINE, files["validation"], datasets["validation"], container, 3)
        save(baseline_path, initial)
    # No experiment worker receives the historical or independent test cases or database.
    development = {key: datasets[key] for key in ("development", "validation")}
    train_files = {key: files[key] for key in development}
    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = {group: pool.submit(evolve_group, root/group, group, model, container, development,
                                     train_files, initial, args.rounds) for group in GROUPS}
        versions = {"baseline": BASELINE, **{group: job.result() for group, job in futures.items()}}
    locked = {group: version.version for group, version in versions.items()}
    save(root / "locked.json", locked)
    final = {}
    for split, repeats in (("test", 3), ("historical", 2)):
        cache = {}
        for group, version in versions.items():
            checkpoint = root / f"{split}-{version.version}.json"
            if version.version not in cache:
                cache[version.version] = read(checkpoint) if args.resume and checkpoint.exists() else (
                    evaluate(model, version, files[split], datasets[split], container, repeats)
                )
                save(checkpoint, cache[version.version])
        final[split] = {group: cache[version.version] for group, version in versions.items()}
    save(root / "report.json", {"protocol": manifest, "versions": locked, "results": final,
                               "metrics": {split: {group: metrics(rows) for group, rows in result.items()}
                                           for split, result in final.items()}})
    print(f"Stage 2.1 complete: {root / 'report.json'}", flush=True)


if __name__ == "__main__":
    main()
