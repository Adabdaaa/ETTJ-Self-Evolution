"""Stage 2.2 controlled comparisons of candidate development and promotion policy."""

from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path

from ettj.autonomous import CandidateLab
from ettj.continuous import Workspace
from ettj.tool_container import ToolContainer
from ettj.minimal import MinimalWorkspace
from scripts.compare_evolution import BASELINE, evaluate, metrics
from scripts.stage21 import GROUPS, PROTOCOL, evolve_group, read, rollback, save, version_from
from scripts.try_evolution import build_models

CONTEXT = "indexed-projection-v2"
PROMOTION = {
    "accuracy_gain_points": 5, "efficiency_noninferiority_points": 2, "efficiency_savings_percent": 15,
    "borderline_accuracy_gain_points": 8, "confirm_all_efficiency_passes": True,
}


def previous_seeds(previous):
    locked = read(previous / "locked.json")
    result = {}
    for group in GROUPS:
        state = read(previous / group / "active.json")
        version = version_from(state)
        if version.version != locked[group] or version.version != state["version"]:
            raise ValueError(f"Archived seed does not match locked {group} version")
        if group != "tool" and version == BASELINE:
            raise ValueError(f"No accepted Stage 2.1 version for {group}")
        result[group] = BASELINE if group == "tool" else version
    return result


def prepare(previous, experiment):
    datasets = read(previous / "suites.json")
    files = {key: previous / f"{key}.sqlite" for key in ("development", "validation")}
    recorded = read(previous / "protocol.json")
    hashes = {key: sha256(path.read_bytes()).hexdigest() for key, path in files.items()}
    if any(recorded["fixtures"][key] != value for key, value in hashes.items()):
        raise ValueError("Archived training fixture does not match Stage 2.1")
    if recorded["split_sha256"] != sha256((previous / "suites.json").read_bytes()).hexdigest():
        raise ValueError("Archived training split changed")
    seeds = {group: BASELINE for group in GROUPS} if experiment in {"A", "minimal"} else previous_seeds(previous)
    variants = ("original", "compact") if experiment == "A" else ("accuracy", "multi")
    if experiment == "minimal":
        variants = ("original", "compact", "minimal")
    return {key: datasets[key] for key in files}, files, hashes, seeds, variants


def summary_for(folder):
    entries = read(folder / "journal.json")["entries"]
    consecutive = longest = 0
    for row in entries:
        consecutive = consecutive + 1 if row["accepted"] else 0
        longest = max(longest, consecutive)
    return {
        "rounds": len(entries),
        "submitted": sum("candidate_version" in row for row in entries),
        "promoted": sum(row["accepted"] for row in entries),
        "longest_consecutive_round_promotions": longest,
        "budget_ended": sum(row["dialog"]["error"] == "BudgetEnded" for row in entries),
        "repair_count": sum(row["successful_repairs"] for row in entries),
        "evolution_tokens": sum(row["dialog"]["usage"].get("total_tokens", 0) for row in entries),
        "compression_model_tokens": sum(row["dialog"].get("compression_model_tokens", 0) for row in entries),
        "context_chars_removed": sum(row["dialog"].get("compression", {}).get("removed_chars", 0)
                                     for row in entries),
        "repeated_observations": sum(row["dialog"].get("compression", {}).get("duplicate_observations", 0)
                                     for row in entries),
        "formal_tool_calls": sum(len(attempts) for row in entries
                                 for attempts in row.get("formal", {}).get("tool_use", {}).values()),
        "ablation_attempts": sum(len(row.get("formal", {}).get("ablation", [])) for row in entries),
        "wall_seconds": round(sum(row["seconds"] for row in entries), 3),
    }


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", choices=("A", "B", "minimal"), required=True)
    parser.add_argument("--previous", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--provider", default="deepseek", choices=("deepseek",))
    parser.add_argument("--model")
    parser.add_argument("--env-file", type=Path)
    parser.add_argument("--image", default="python:3.12-slim")
    parser.add_argument("--rounds", type=int)
    parser.add_argument("--groups", nargs="+", choices=GROUPS)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--rollback", nargs=3, metavar=("VARIANT", "GROUP", "VERSION"))
    args = parser.parse_args()
    root = args.out.resolve()
    rounds = args.rounds or {"A": 5, "B": 10, "minimal": 2}[args.experiment]
    if not 1 <= rounds <= 10:
        parser.error("Rounds must be between 1 and 10")
    datasets, files, hashes, seeds, variants = prepare(args.previous, args.experiment)
    if args.rollback:
        variant, group, version = args.rollback
        if variant not in variants or group not in GROUPS:
            parser.error("Invalid rollback target group or variant")
        rollback(root / variant / group, version)
        return
    model_name, model, _ = build_models(args)
    container = ToolContainer(args.image)
    if container.invoke("def run(payload): return payload", {"ok": True}) != {"ok": True}:
        raise RuntimeError("Container probe failed")
    groups = list(dict.fromkeys(args.groups or (("tool", "free") if args.experiment == "minimal" else GROUPS)))
    root.mkdir(parents=True, exist_ok=args.resume)
    manifest = {
        "experiment": args.experiment, "rounds": rounds, "groups": groups, "variants": variants,
        "model": model_name, "image": container.image, "shared_protocol": PROTOCOL,
        "fixtures": hashes, "split_sha256": sha256((args.previous / "suites.json").read_bytes()).hexdigest(),
        "seeds": {group: seeds[group].version for group in groups},
        "context": CONTEXT, "promotion": PROMOTION if args.experiment == "B" else PROTOCOL,
    }
    manifest["variants"] = list(variants)
    freeze = root / "protocol.json"
    if args.resume and read(freeze) != manifest:
        raise ValueError("Resume requires identical protocol, seeds and fixtures")
    save(freeze, manifest)

    def seed_validation(version):
        path = root / f"seed-{version.version}.json"
        if path.exists():
            return read(path)
        result = evaluate(model, version, files["validation"], datasets["validation"], container, 3)
        save(path, result)
        return result

    initial = {group: seed_validation(seeds[group]) for group in groups}
    expected = [(variant, group) for variant in variants for group in groups]
    for variant in variants:
        (root / variant).mkdir(exist_ok=True)
    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = {}
        for variant, group in expected:
            workspace = {"original": CandidateLab, "minimal": MinimalWorkspace}.get(variant, Workspace)
            policy = variant if args.experiment == "B" else "stage21"
            futures[variant, group] = pool.submit(
                evolve_group, root / variant / group, group, model, container, datasets, files,
                initial[group], rounds, initial=seeds[group], workspace=workspace, policy=policy,
            )
        results = {pair: task.result() for pair, task in futures.items()}
    locked = {f"{variant}/{group}": version.version for (variant, group), version in results.items()}
    save(root / "locked.json", locked)
    aggregate = {
        f"{variant}/{group}": summary_for(root / variant / group) for variant, group in expected
    }
    save(root / "report.json", {
        "protocol": manifest, "locked": locked, "groups": aggregate,
        "seed_validation": {group: metrics(rows) for group, rows in initial.items()},
    })
    print(f"Stage 2.2 experiment {args.experiment}: {root / 'report.json'}", flush=True)


if __name__ == "__main__":
    main()
