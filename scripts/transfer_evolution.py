# 比较锁定版本在新实例、新任务和新数据库上的表现，并记录有限的适应尝试。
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

# 组织 `level1`、`level2`、`level3` 字段，保存为`EVALUATION`。
EVALUATION = {"level1": FACTS, "level2": FACTS, "level3": RENTAL_FACTS}
# 保存为定长组合，保存为`REPHRASE`。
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


# 封装 `locked_stage22` 对应的职责；输入为 `directory`、限定可编辑组件的实验组。
def locked_stage22(directory, group):
    # 从既有归档读取数据，保存为下轮继承的活动版本。
    active = read(directory / "multi" / group / "active.json")
    # 调用 `version_from` 处理本步数据，保存为当前 Harness 版本。
    version = version_from(active)
    # 检查 `version.version != read(directory / 'locked.json')[f'multi/{group}']`，满足该条件才走这个分支。
    if version.version != read(directory / "locked.json")[f"multi/{group}"]:
        # 抛出 `ValueError('Active Stage 2.2 snapshot differs from locked version')`，阻止无效输入继续进入后续流程。
        raise ValueError("Active Stage 2.2 snapshot differs from locked version")
    # 引用现有的 当前 Harness 版本，将结果交回调用方。
    return version


# 构造`suites`；输入为 `root`。
def make_suites(root):
    # 按 `root / 'master.sqlite'` 计算，保存为`all_fixture`。
    all_fixture = root / "master.sqlite"
    # 调用 `benchmark` 处理本步数据，保存为`pools`。
    pools = benchmark(all_fixture, stage_22=True)
    # 从 `pools` 提取 `'transfer'` 对应的数据，保存为`cases`。
    cases = pools["transfer"]
    # 按 `root / 'level1.sqlite'` 计算，保存为`first`。
    first = root / "level1.sqlite"
    # 调用 `split_fixture` 处理本步数据。
    split_fixture(all_fixture, first, cases)
    # 逐项转换输入并收集结果，保存为`cases`。
    cases = [(identifier, question.split("。", 1)[0] + "。" + REPHRASE[int(identifier.split("-")[-1])-1], expected)
             for identifier, question, expected in cases]
    # 按 `root / 'level2.sqlite'` 计算，保存为`second`。
    second = root / "level2.sqlite"
    # Separate, never-used instance batches for the new task families.
    split_fixture(all_fixture, second, pools["cross_transfer"])
    # 按 `root / 'level3.sqlite'` 计算，保存为`third`。
    third = root / "level3.sqlite"
    # 组织 `level1`、`level2`、`level3` 字段，将结果交回调用方。
    return {"level1": cases, "level2": cross_task_cases(second),
            "level3": fixture_rental(third, 503)}


# 脚本入口：集中读取参数、执行操作并给出运行结果。
def main():
    # 调用 `ArgumentParser` 处理本步数据，保存为命令行参数解析器。
    parser = ArgumentParser(description=__doc__)
    # 配置命令行选项 `'--previous'`。
    parser.add_argument("--previous", type=Path, required=True)
    # 配置命令行选项 `'--experiment-b'`。
    parser.add_argument("--experiment-b", type=Path, required=True)
    # 配置命令行选项 `'--out'`。
    parser.add_argument("--out", type=Path, required=True)
    # 配置命令行选项 `'--provider'`。
    parser.add_argument("--provider", choices=("deepseek",), default="deepseek")
    # 配置命令行选项 `'--model'`。
    parser.add_argument("--model")
    # 配置命令行选项 `'--env-file'`。
    parser.add_argument("--env-file", type=Path)
    # 配置命令行选项 `'--image'`。
    parser.add_argument("--image", default="python:3.12-slim")
    # 配置命令行选项 `'--repeats'`。
    parser.add_argument("--repeats", type=int, choices=(1, 2, 3), default=3)
    # 配置命令行选项 `'--adapt-rounds'`。
    parser.add_argument("--adapt-rounds", type=int, choices=(0, 1, 2, 3, 4, 5), default=3)
    # 配置命令行选项 `'--resume'`。
    parser.add_argument("--resume", action="store_true")
    # 解析并校验用户给出的命令行参数，保存为命令行解析得到的参数。
    args = parser.parse_args()

    # 组织 `baseline`、`stage21`、`stage22` 字段，保存为`versions`。
    versions = {"baseline": BASELINE, "stage21": previous_seeds(args.previous)["free"],
                "stage22": locked_stage22(args.experiment_b, "free")}
    # 调用 `build_models` 处理本步数据，保存为`(name, model, _)`。
    name, model, _ = build_models(args)
    # 调用 `ToolContainer` 处理本步数据，保存为`box`。
    box = ToolContainer(args.image)
    # 调用 `args.out.resolve` 处理本步数据，保存为`root`。
    root = args.out.resolve()
    # 创建本轮所需目录。
    root.mkdir(parents=True, exist_ok=args.resume)
    # 根据 `args.resume` 选择本步使用的值，保存为`cases`。
    cases = read(root / "suites.json") if args.resume else make_suites(root)
    # 将当前状态持久化到指定路径。
    save(root / "suites.json", cases)
    # 按记录的标识重建索引，保存为`files`。
    files = {level: root / f"{level}.sqlite" for level in EVALUATION}
    # 组织 `model`、`repeats_per_case`、`adapt_rounds`、`lock`、`hashes` 等字段，保存为冻结后用于核对复跑条件的协议快照。
    manifest = {"model": name, "repeats_per_case": args.repeats, "adapt_rounds": args.adapt_rounds,
                "lock": {key: value.version for key, value in versions.items()},
                "hashes": {key: sha256(value.read_bytes()).hexdigest() for key, value in files.items()},
                "suite_hash": sha256((root / "suites.json").read_bytes()).hexdigest(),
                "facts_hashes": {key: sha256(value.encode()).hexdigest() for key, value in EVALUATION.items()}}
    # 检查 `args.resume and read(root / 'protocol.json') != manifest`，满足该条件才走这个分支。
    if args.resume and read(root / "protocol.json") != manifest:
        # 抛出 `ValueError('Cannot resume a different transfer study')`，阻止无效输入继续进入后续流程。
        raise ValueError("Cannot resume a different transfer study")
    # 将当前状态持久化到指定路径。
    save(root / "protocol.json", manifest)

    # 初始化为未设置，保存为`adapted`。
    adapted = None
    # 初始化为未设置，保存为`adapt_test`。
    adapt_test = None
    # 检查 `args.adapt_rounds`，满足该条件才走这个分支。
    if args.adapt_rounds:
        # The adaptation worker receives physically separate fixtures, never the zero-shot test or its results.
        adapt_files = {phase: root / f"rental-{phase}.sqlite"
                       for phase in ("development", "validation", "test")}
        # 根据 `args.resume` 选择本步使用的值，保存为`adapt`。
        adapt = (read(root / "adaptation-suites.json") if args.resume else {
            phase: fixture_rental(file, {"development": 173, "validation": 293, "test": 719}[phase])
            for phase, file in adapt_files.items()
        })
        # 将当前状态持久化到指定路径。
        save(root / "adaptation-suites.json", adapt)
        # 组织 `fixtures`、`suites`、`protocol` 字段，保存为`adapt_manifest`。
        adapt_manifest = {
            "fixtures": {phase: sha256(path.read_bytes()).hexdigest() for phase, path in adapt_files.items()},
            "suites": sha256((root / "adaptation-suites.json").read_bytes()).hexdigest(),
            "protocol": manifest,
        }
        # 按 `root / 'adaptation-protocol.json'` 计算，保存为`adaptation_protocol`。
        adaptation_protocol = root / "adaptation-protocol.json"
        # 检查 `args.resume and read(adaptation_protocol) != adapt_manifest`，满足该条件才走这个分支。
        if args.resume and read(adaptation_protocol) != adapt_manifest:
            # 抛出 `ValueError('Cannot resume with changed adaptation data or protocol')`，阻止无效输入继续进入后续流程。
            raise ValueError("Cannot resume with changed adaptation data or protocol")
        # 将当前状态持久化到指定路径。
        save(adaptation_protocol, adapt_manifest)
        # 调用 `partial` 处理本步数据，保存为`evaluator`。
        evaluator = partial(evaluate, facts=RENTAL_FACTS)
        # 按 `root / 'adaptation-initial.json'` 计算，保存为`scorefile`。
        scorefile = root / "adaptation-initial.json"
        # 根据 `scorefile.exists()` 选择本步使用的值，保存为`cached_before`。
        cached_before = read(scorefile) if scorefile.exists() else []
        # 根据 `cached_before and (not infrastructure_failure(cached_before))` 选择本步使用的值，保存为父版本对应的验证记录。
        before = cached_before if cached_before and not infrastructure_failure(cached_before) else evaluator(
            model, versions["stage22"], adapt_files["validation"], adapt["validation"], box, 3
        )
        # 检查 `infrastructure_failure(before)`，满足该条件才走这个分支。
        if infrastructure_failure(before):
            # Keep the failed validation artifact, but re-evaluate it on resume before adapting.
            save(root / "adaptation-initial-failed.json", before)
            # 抛出 `RuntimeError('Adaptation initial evaluation failed; restore service and use --resume')`，阻止无效输入继续进入后续流程。
            raise RuntimeError("Adaptation initial evaluation failed; restore service and use --resume")
        # 将当前状态持久化到指定路径。
        save(scorefile, before)
        # 调用 `evolve_group` 处理本步数据，保存为`adapted`。
        adapted = evolve_group(root / "adaptation", "free", model, box,
                               {key: adapt[key] for key in ("development", "validation")},
                               {key: adapt_files[key] for key in ("development", "validation")},
                               before, args.adapt_rounds, initial=versions["stage22"], workspace=Workspace,
                               policy="multi", evaluator=evaluator, facts=RENTAL_FACTS)
        # 将当前状态持久化到指定路径。
        save(root / "adapted-lock.json", {"version": adapted.version})
        # 保存为定长组合，保存为`adapt_test`。
        adapt_test = (adapt["test"], adapt_files["test"])

    # 封装 `heldout` 对应的职责；输入为 `level`、当前 Harness 版本、`items`、`file`。
    def heldout(level, version, items, file, facts):
        # 按 `root / f'{level}-{version.version}.json'` 计算，保存为`target`。
        target = root / f"{level}-{version.version}.json"
        # 检查 `target.exists()`，满足该条件才走这个分支。
        if target.exists():
            # 从既有归档读取数据，保存为`cached`。
            cached = read(target)
            # 检查 `not infrastructure_failure(cached)`，满足该条件才走这个分支。
            if not infrastructure_failure(cached):
                # 引用现有的 `cached`，将结果交回调用方。
                return cached
            from uuid import uuid4
            # 以准备好的新内容替换原目标。
            target.replace(target.with_suffix(f".failed-{uuid4().hex[:8]}.json"))
        # 执行一批对照评估，保存为本次查询或评估返回的记录。
        rows = evaluate(model, version, file, items, box, args.repeats, facts=facts)
        # 将当前状态持久化到指定路径。
        save(target, rows)
        # 检查 `infrastructure_failure(rows)`，满足该条件才走这个分支。
        if infrastructure_failure(rows):
            # 抛出 `RuntimeError('Provider failed during held-out evaluation; restore service and use --resume')`，阻止无效输入继续进入后续流程。
            raise RuntimeError("Provider failed during held-out evaluation; restore service and use --resume")
        # 引用现有的 本次查询或评估返回的记录，将结果交回调用方。
        return rows

    # 按记录的标识重建索引，保存为`results`。
    results = {
        level: {key: heldout(level, ver, cases[level], files[level], facts)
                for key, ver in versions.items()}
        for level, facts in EVALUATION.items()
    }
    # 检查 `adapt_test`，满足该条件才走这个分支。
    if adapt_test:
        # 按记录的标识重建索引，保存为`results['adaptation_test']`。
        results["adaptation_test"] = {
            key: heldout("adaptation-test", version, *adapt_test, RENTAL_FACTS)
            for key, version in {"before": versions["stage22"], "after": adapted}.items()
        }
    # 将当前状态持久化到指定路径。
    save(root / "report.json", {
        "protocol": manifest,
        "results": results,
        "metrics": {level: {key: metrics(rows) for key, rows in by_version.items()}
                    for level, by_version in results.items()},
    })
    # 将这一步的状态输出到终端。
    print(f"Stage 2.2 experiment C: {root / 'report.json'}", flush=True)


# 仅直接运行脚本时执行入口；模块被导入时不启动。
if __name__ == "__main__":
    # 调用 `main` 处理本步数据。
    main()
