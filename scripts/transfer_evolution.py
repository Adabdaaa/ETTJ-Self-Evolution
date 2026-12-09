"""Stage 2.2 transfer study. Only locked behavior components enter zero-shot evaluation."""

from argparse import ArgumentParser
from functools import partial
from hashlib import sha256
from pathlib import Path

from ettj.continuous import Workspace
from ettj.experiment import FACTS, benchmark
from ettj.tool_container import ToolContainer
from ettj.transfer_cases import RENTAL_FACTS, cross_task_cases, fixture_rental
from scripts.compare_evolution import BASELINE, evaluate, metrics
from scripts.stage21 import evolve_group, infrastructure_failure, read, save, split_fixture, version_from
from scripts.stage22 import previous_seeds
from scripts.try_evolution import build_models

EVALUATION = {"level1": FACTS, "level2": FACTS, "level3": RENTAL_FACTS}
REPHRASE = (
    "按已核准供应商的每单最新有效最低报价和需求件数，求整批的最低采购预算（元）。",
    "逐张询价单数一数有有效报价的已核准供应商，给出按询价单编号排序的家数数组。",
    "为每张询价单选出已核准供应商中最新有效报价最低的那家，按询价单编号给出名称数组。",
    "从至少有两家已核准供应商报价的询价单中，找出最低与次低最新有效单价相差最大的一张。并列取最小编号。",
    "给出已核准供应商名称数组，按有效报价覆盖的询价单数量降序，同数量按名称升序。",
    "只算 steel 物料，用各单已核准供应商最低最新有效单价乘该单件数，合计多少？",
    "返回仅两个已核准供应商给出有效价的询价单编号数组，编号从小到大。",
    "把未收到已核准供应商 North 有效价的询价单列成数组，编号从小到大。",
    "从已核准供应商中找出报价覆盖单数最多的全部供应商，按名称顺序返回。",
    "对 North 给出有效价的每张单，计算采用其最新报价而非合格最低价的额外成本，再合计。",
)


def locked_stage22(directory, group):
    active = read(directory / "multi" / group / "active.json")
    version = version_from(active)
    if version.version != read(directory / "locked.json")[f"multi/{group}"]:
        raise ValueError("Active Stage 2.2 snapshot differs from locked version")
    return version


def make_suites(root):
    all_fixture = root / "master.sqlite"
    pools = benchmark(all_fixture, stage_22=True)
    cases = pools["transfer"]
    first = root / "level1.sqlite"
    split_fixture(all_fixture, first, cases)
    cases = [(identifier, question.split("。", 1)[0] + "。" + REPHRASE[int(identifier.split("-")[-1])-1], expected)
             for identifier, question, expected in cases]
    second = root / "level2.sqlite"
    # Separate, never-used instance batches for the new task families.
    split_fixture(all_fixture, second, pools["cross_transfer"])
    third = root / "level3.sqlite"
    return {"level1": cases, "level2": cross_task_cases(second),
            "level3": fixture_rental(third, 503)}


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--previous", type=Path, required=True)
    parser.add_argument("--experiment-b", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--provider", choices=("deepseek",), default="deepseek")
    parser.add_argument("--model")
    parser.add_argument("--env-file", type=Path)
    parser.add_argument("--image", default="python:3.12-slim")
    parser.add_argument("--repeats", type=int, choices=(1, 2, 3), default=3)
    parser.add_argument("--adapt-rounds", type=int, choices=(0, 1, 2, 3, 4, 5), default=3)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    versions = {"baseline": BASELINE, "stage21": previous_seeds(args.previous)["free"],
                "stage22": locked_stage22(args.experiment_b, "free")}
    name, model, _ = build_models(args)
    box = ToolContainer(args.image)
    root = args.out.resolve()
    root.mkdir(parents=True, exist_ok=args.resume)
    cases = read(root / "suites.json") if args.resume else make_suites(root)
    save(root / "suites.json", cases)
    files = {level: root / f"{level}.sqlite" for level in EVALUATION}
    manifest = {"model": name, "repeats_per_case": args.repeats, "adapt_rounds": args.adapt_rounds,
                "lock": {key: value.version for key, value in versions.items()},
                "hashes": {key: sha256(value.read_bytes()).hexdigest() for key, value in files.items()},
                "suite_hash": sha256((root / "suites.json").read_bytes()).hexdigest(),
                "facts_hashes": {key: sha256(value.encode()).hexdigest() for key, value in EVALUATION.items()}}
    if args.resume and read(root / "protocol.json") != manifest:
        raise ValueError("Cannot resume a different transfer study")
    save(root / "protocol.json", manifest)

    adapted = None
    adapt_test = None
    if args.adapt_rounds:
        # The adaptation worker receives physically separate fixtures, never the zero-shot test or its results.
        adapt_files = {phase: root / f"rental-{phase}.sqlite"
                       for phase in ("development", "validation", "test")}
        adapt = (read(root / "adaptation-suites.json") if args.resume else {
            phase: fixture_rental(file, {"development": 173, "validation": 293, "test": 719}[phase])
            for phase, file in adapt_files.items()
        })
        save(root / "adaptation-suites.json", adapt)
        adapt_manifest = {
            "fixtures": {phase: sha256(path.read_bytes()).hexdigest() for phase, path in adapt_files.items()},
            "suites": sha256((root / "adaptation-suites.json").read_bytes()).hexdigest(),
            "protocol": manifest,
        }
        adaptation_protocol = root / "adaptation-protocol.json"
        if args.resume and read(adaptation_protocol) != adapt_manifest:
            raise ValueError("Cannot resume with changed adaptation data or protocol")
        save(adaptation_protocol, adapt_manifest)
        evaluator = partial(evaluate, facts=RENTAL_FACTS)
        scorefile = root / "adaptation-initial.json"
        cached_before = read(scorefile) if scorefile.exists() else []
        before = cached_before if cached_before and not infrastructure_failure(cached_before) else evaluator(
            model, versions["stage22"], adapt_files["validation"], adapt["validation"], box, 3
        )
        if infrastructure_failure(before):
            # Keep the failed validation artifact, but re-evaluate it on resume before adapting.
            save(root / "adaptation-initial-failed.json", before)
            raise RuntimeError("Adaptation initial evaluation failed; restore service and use --resume")
        save(scorefile, before)
        adapted = evolve_group(root / "adaptation", "free", model, box,
                               {key: adapt[key] for key in ("development", "validation")},
                               {key: adapt_files[key] for key in ("development", "validation")},
                               before, args.adapt_rounds, initial=versions["stage22"], workspace=Workspace,
                               policy="multi", evaluator=evaluator, facts=RENTAL_FACTS)
        save(root / "adapted-lock.json", {"version": adapted.version})
        adapt_test = (adapt["test"], adapt_files["test"])

    def heldout(level, version, items, file, facts):
        target = root / f"{level}-{version.version}.json"
        if target.exists():
            cached = read(target)
            if not infrastructure_failure(cached):
                return cached
            from uuid import uuid4
            target.replace(target.with_suffix(f".failed-{uuid4().hex[:8]}.json"))
        rows = evaluate(model, version, file, items, box, args.repeats, facts=facts)
        save(target, rows)
        if infrastructure_failure(rows):
            raise RuntimeError("Provider failed during held-out evaluation; restore service and use --resume")
        return rows

    results = {
        level: {key: heldout(level, ver, cases[level], files[level], facts)
                for key, ver in versions.items()}
        for level, facts in EVALUATION.items()
    }
    if adapt_test:
        results["adaptation_test"] = {
            key: heldout("adaptation-test", version, *adapt_test, RENTAL_FACTS)
            for key, version in {"before": versions["stage22"], "after": adapted}.items()
        }
    save(root / "report.json", {
        "protocol": manifest,
        "results": results,
        "metrics": {level: {key: metrics(rows) for key, rows in by_version.items()}
                    for level, by_version in results.items()},
    })
    print(f"Stage 2.2 experiment C: {root / 'report.json'}", flush=True)


if __name__ == "__main__":
    main()
