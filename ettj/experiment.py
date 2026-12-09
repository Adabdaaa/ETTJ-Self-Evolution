# 定义实验夹具、不可变 Harness 版本，以及从父版本派生候选的编辑操作。
"""Deterministic procurement benchmark and immutable experiment generations."""

from dataclasses import asdict, dataclass
from hashlib import sha256
import json
import re
import sqlite3


@dataclass(frozen=True)
# 封装 `ExperimentVersion` 对应的职责。
class ExperimentVersion:
    # 声明准备交给模型的提示词的类型。
    prompt: str
    # 声明`skills`的类型。
    skills: tuple[tuple[str, str], ...]
    # 声明当前暴露给模型的工具集合的类型。
    tools: tuple[tuple[str, str, str], ...]
    # 初始化为未设置，保存为当前获准的父版本。
    parent: str | None = None

    @property
    # 封装 `version` 对应的职责。
    def version(self):
        # 将对象序列化为 JSON 文本，保存为运行时传给候选工具的 JSON 数据。
        payload = json.dumps(asdict(self), ensure_ascii=False, sort_keys=True)
        # 调用 `sha256(payload.encode('utf-8')).hexdigest` 处理本步数据，将结果交回调用方。
        return sha256(payload.encode("utf-8")).hexdigest()


# 封装 `component_name` 对应的职责；输入为 `name`。
def component_name(name):
    # Treat conventional kebab-case model output as an equivalent tool identifier.
    name = name.replace("-", "_")
    # 检查 `not re.fullmatch('[a-z][a-z0-9_]{0,63}', name) or name in {'query', 'read_skill'}`，满足该条件才走这个分支。
    if not re.fullmatch(r"[a-z][a-z0-9_]{0,63}", name) or name in {"query", "read_skill"}:
        # 抛出 `ValueError('Invalid or reserved component name')`，阻止无效输入继续进入后续流程。
        raise ValueError("Invalid or reserved component name")
    # 引用现有的 `name`，将结果交回调用方。
    return name


# 封装 `derive` 对应的职责；输入为 当前获准的父版本、限定可编辑组件的实验组、`proposal`。
def derive(parent, group, proposal):
    # 按键读取数据，缺失时采用默认值，保存为`edits`。
    edits = proposal.get("edits")
    # 检查 `edits is None and group != 'free'`，满足该条件才走这个分支。
    if edits is None and group != "free":
        # 汇集成列表，保存为`edits`。
        edits = [{**proposal, "kind": group, "op": "append" if group == "prompt" else "upsert"}]
    # 检查 `not isinstance(edits, list) or not 1 <= len(edits) <= 6`，满足该条件才走这个分支。
    if not isinstance(edits, list) or not 1 <= len(edits) <= 6:
        # 抛出 `ValueError('Supply between one and six component edits')`，阻止无效输入继续进入后续流程。
        raise ValueError("Supply between one and six component edits")
    # 调用 `dict` 处理本步数据，保存为`skills`。
    skills = dict(parent.skills)
    # 按记录的标识重建索引，保存为当前暴露给模型的工具集合。
    tools = {name: (description, source) for name, description, source in parent.tools}
    # 引用现有的 `parent.prompt`，保存为准备交给模型的提示词。
    prompt = parent.prompt
    # 逐项遍历`edits`，当前项绑定到 `edit`。
    for edit in edits:
        # 保存为定长组合，保存为`(kind, op)`。
        kind, op = edit["kind"], edit["op"]
        # 检查 `kind not in {'prompt', 'skill', 'tool'} or group not in {kind, 'free'}`，满足该条件才走这个分支。
        if kind not in {"prompt", "skill", "tool"} or group not in {kind, "free"}:
            # 抛出 `ValueError(f'Cannot edit {kind} in the {group} group')`，阻止无效输入继续进入后续流程。
            raise ValueError(f"Cannot edit {kind} in the {group} group")
        # 调用 `edit.get('text', '').strip` 处理本步数据，保存为供输出、解析或归档的文本。
        text = edit.get("text", "").strip()
        # 检查 `op != 'delete' and (not text or len(text) > 8000 or re.search('\\b(batch|order)-\\d+\\b', text, re.I))`，满足该条件才走这个分支。
        if op != "delete" and (
            not text or len(text) > 8000 or re.search(r"\b(batch|order)-\d+\b", text, re.I)
        ):
            # 抛出 `ValueError('Invalid candidate text or fixture-specific identifier')`，阻止无效输入继续进入后续流程。
            raise ValueError("Invalid candidate text or fixture-specific identifier")
        # 检查 `kind == 'prompt'`，满足该条件才走这个分支。
        if kind == "prompt":
            # 检查 `op not in {'append', 'rewrite'}`，满足该条件才走这个分支。
            if op not in {"append", "rewrite"}:
                # 抛出 `ValueError('Prompt edits must append or rewrite')`，阻止无效输入继续进入后续流程。
                raise ValueError("Prompt edits must append or rewrite")
            # 根据 `op == 'append'` 选择本步使用的值，保存为准备交给模型的提示词。
            prompt = f"{prompt}\n\n{text}" if op == "append" else text
            # 检查 `len(prompt) > 8000`，满足该条件才走这个分支。
            if len(prompt) > 8000:
                # 抛出 `ValueError('Prompt exceeds the version budget')`，阻止无效输入继续进入后续流程。
                raise ValueError("Prompt exceeds the version budget")
            # 跳过当前项，继续循环处理下一项。
            continue

        # 调用 `component_name` 处理本步数据，保存为`name`。
        name = component_name(edit["name"])
        # 根据 `kind == 'skill'` 选择本步使用的值，保存为`components`。
        components = skills if kind == "skill" else tools
        # 检查 `op == 'delete'`，满足该条件才走这个分支。
        if op == "delete":
            # 移除当前状态中已不再使用的对象。
            del components[name]
            # 跳过当前项，继续循环处理下一项。
            continue
        # 检查 `op == 'merge'`，满足该条件才走这个分支。
        if op == "merge":
            # 提取需要比较的唯一值，保存为`names`。
            names = {component_name(source) for source in edit["sources"]}
            # 检查 `len(names) < 2 or not names <= components.keys() or (name in components and name not in names)`，满足该条件才走这个分支。
            if len(names) < 2 or not names <= components.keys() or (
                name in components and name not in names
            ):
                # 抛出 `ValueError('Merge requires two existing components and an unambiguous target')`，阻止无效输入继续进入后续流程。
                raise ValueError("Merge requires two existing components and an unambiguous target")
            # 逐项遍历`names`，当前项绑定到 `source`。
            for source in names:
                # 移除当前状态中已不再使用的对象。
                del components[source]
        # 检查 `op == 'add' and name in components or (op == 'modify' and name not in components)`，满足该条件才走这个分支。
        elif op == "add" and name in components or op == "modify" and name not in components:
            # 抛出 `ValueError('Component existence does not match the requested operation')`，阻止无效输入继续进入后续流程。
            raise ValueError("Component existence does not match the requested operation")
        # 检查 `op not in {'add', 'modify', 'upsert'}`，满足该条件才走这个分支。
        elif op not in {"add", "modify", "upsert"}:
            # 抛出 `ValueError('Unknown component operation')`，阻止无效输入继续进入后续流程。
            raise ValueError("Unknown component operation")
        # 检查 `kind == 'skill'`，满足该条件才走这个分支。
        if kind == "skill":
            # 引用现有的 供输出、解析或归档的文本，保存为`components[name]`。
            components[name] = text
        else:
            # 调用 `edit['description'].strip` 处理本步数据，保存为`description`。
            description = edit["description"].strip()
            # 检查 `not description or len(description) > 400`，满足该条件才走这个分支。
            if not description or len(description) > 400:
                # 抛出 `ValueError('Tool description must contain 1–400 characters')`，阻止无效输入继续进入后续流程。
                raise ValueError("Tool description must contain 1–400 characters")
            # 保存为定长组合，保存为`components[name]`。
            components[name] = (description, text)
    # 调用 `ExperimentVersion` 处理本步数据，保存为等待验证的候选版本。
    child = ExperimentVersion(prompt, tuple(sorted(skills.items())),
                              tuple((name, *values) for name, values in sorted(tools.items())),
                              parent.version)
    # 检查 `(child.prompt, child.skills, child.tools) == (parent.prompt, parent.skills, parent.tools)`，满足该条件才走这个分支。
    if (child.prompt, child.skills, child.tools) == (parent.prompt, parent.skills, parent.tools):
        # 抛出 `ValueError('Candidate has no component changes')`，阻止无效输入继续进入后续流程。
        raise ValueError("Candidate has no component changes")
    # 引用现有的 等待验证的候选版本，将结果交回调用方。
    return child


# 封装 `decide` 对应的职责；输入为 `parent_scores`、`child_scores`。
def decide(parent_scores, child_scores):
    # 检查 `parent_scores.keys() != child_scores.keys()`，满足该条件才走这个分支。
    if parent_scores.keys() != child_scores.keys():
        # 抛出 `ValueError('Validation must compare identical tasks')`，阻止无效输入继续进入后续流程。
        raise ValueError("Validation must compare identical tasks")
    # 按 `sum(child_scores.values()) > sum(parent_scores.values()) and all((child_scores[case] for case, corre…` 计算，将结果交回调用方。
    return (sum(child_scores.values()) > sum(parent_scores.values())
            and all(child_scores[case] for case, correct in parent_scores.items() if correct))


# 设置后续运行要使用的固定文本，保存为`SCHEMA`。
SCHEMA = """
CREATE TABLE inquiry (tenant TEXT, id TEXT, batch TEXT, category TEXT, qty INTEGER,
                      PRIMARY KEY(tenant,id));
CREATE TABLE supplier (tenant TEXT, id TEXT, name TEXT, approved INTEGER,
                       PRIMARY KEY(tenant,id));
CREATE TABLE quotes (tenant TEXT, quote_id TEXT, supplier_id TEXT, revision INTEGER, amount INTEGER,
                     PRIMARY KEY(tenant,quote_id,supplier_id,revision));
"""

# 设置后续运行要使用的固定文本，保存为`FACTS`。
FACTS = """SQLite 采购模拟库。只统计 tenant='main'，所有关联使用 tenant 和业务键。
inquiry(tenant,id,batch,category,qty) 的 id 是询价单编号。
supplier(tenant,id,name,approved) 的 approved=1 表示已核准。
quotes(tenant,quote_id,supplier_id,revision,amount) 中 amount 为元/件，正数才是有效报价。
先排除非正数，再按租户、询价单、供应商找最大 revision；该行是最新有效报价。
规格相同时可直接比较单价。询价单最低可采购成本=最低合格单价乘 qty。
最低单价相同的供应商按名称升序，排序题按所指定字段输出。"""


# 封装 `benchmark` 对应的职责；输入为 本次读取或写入的路径。
def benchmark(path, *, stage_two=False, stage_21=False, stage_22=False):
    # 组织 `development`、`validation`、`test` 字段，保存为`splits`。
    splits = {"development": [], "validation": [], "test": []}
    # 检查 `stage_22`，满足该条件才走这个分支。
    if stage_22:
        # 设为初始值 `True`，保存为`stage_21`。
        stage_21 = True
        # 汇集成列表，保存为`splits['transfer']`。
        splits["transfer"] = []
        # 汇集成列表，保存为`splits['cross_transfer']`。
        splits["cross_transfer"] = []
    # 检查 `stage_21`，满足该条件才走这个分支。
    if stage_21:
        # 设为初始值 `True`，保存为`stage_two`。
        stage_two = True
        # 汇集成列表，保存为`splits['historical']`。
        splits["historical"] = []
    # 组织 `s1`、`s2`、`s3`、`s4` 字段，保存为`supplier_names`。
    supplier_names = {"s1": "North", "s2": "South", "s3": "West", "s4": "East"}
    # 用上下文管理器管理 `sqlite3.connect(path)` 的生命周期。
    with sqlite3.connect(path) as db:
        # 调用 `db.executescript` 处理本步数据。
        db.executescript(SCHEMA)
        # 调用 `db.executemany` 处理本步数据。
        db.executemany("INSERT INTO supplier VALUES (?,?,?,?)", [
            (tenant, key, name if tenant == "main" else name + "-other",
             int(key != "s4" or tenant == "other"))
            for tenant in ("main", "other") for key, name in supplier_names.items()
        ])
        # 逐项遍历`range(11 if stage_22 else 7 if stage_21 else 5 if stage_two else 6)`，当前项绑定到 `cohort`。
        for cohort in range(11 if stage_22 else 7 if stage_21 else 5 if stage_two else 6):
            # 根据 `cohort >= 9` 选择本步使用的值，保存为`split`。
            split = "cross_transfer" if cohort >= 9 else "transfer" if cohort >= 7 else ("development", "development", "validation", "historical", "historical",
                     "test", "test")[cohort] if stage_21 else (
                ("development", "development", "validation", "test", "test")[cohort]
            ) if stage_two else (
                tuple(splits)[cohort // 2]
            )
            # 计算 `f'batch-{81 + cohort * 13}'`，保存为`batch`。
            batch = f"batch-{81 + cohort * 13}"
            # 汇集成列表，保存为`eligible`。
            eligible = []
            # 调用 `dict.fromkeys` 处理本步数据，保存为`counts`。
            counts = dict.fromkeys(("s1", "s2", "s3"), 0)
            # 设为初始值 `0`，保存为`total`。
            total = 0
            # 汇集成列表，保存为`gaps`。
            gaps = []
            # 汇集成列表，保存为`winners`。
            winners = []
            # 汇集成列表，保存为`detail`。
            detail = []
            # 逐项遍历`range(4)`，当前项绑定到 `item`。
            for item in range(4):
                # 计算 `f'order-{300 + cohort * 17 + item * 3}'`，保存为`order`。
                order = f"order-{300 + cohort * 17 + item * 3}"
                # 从 `('steel', 'glass')` 提取 `item % 2` 对应的数据，保存为`category`。
                category = ("steel", "glass")[item % 2]
                # 按 `2 + (cohort + item * 2) % 7` 计算，保存为`qty`。
                qty = 2 + (cohort + item * 2) % 7
                # 调用 `db.executemany` 处理本步数据。
                db.executemany("INSERT INTO inquiry VALUES (?,?,?,?,?)", [
                    ("main", order, batch, category, qty), ("other", order, batch, category, 999)
                ])
                # 构造映射，保存为`bids`。
                bids = {}
                # 逐项遍历`enumerate(supplier_names)`，当前项绑定到 `(supplier_index, supplier)`。
                for supplier_index, supplier in enumerate(supplier_names):
                    # 按 `18 + (cohort * 19 + item * 11 + supplier_index * 17) % 53` 计算，保存为`latest`。
                    latest = 18 + (cohort * 19 + item * 11 + supplier_index * 17) % 53
                    # 按 `(item + cohort + supplier_index) % 7 == 0` 计算，保存为`missing`。
                    missing = (item + cohort + supplier_index) % 7 == 0
                    # 根据 `missing` 选择本步使用的值，保存为较早轮次的结果摘要。
                    history = (0, -4, 0) if missing else (latest + 18, latest, 0)
                    # 调用 `db.executemany` 处理本步数据。
                    db.executemany("INSERT INTO quotes VALUES (?,?,?,?,?)", [
                        ("main", order, supplier, rev, amount)
                        for rev, amount in enumerate(history, 1)
                    ])
                    # 把语句和参数交给当前数据库会话。
                    db.execute("INSERT INTO quotes VALUES (?,?,?,?,?)",
                               ("other", order, supplier, 9, 1))
                    # 检查 `not missing and supplier != 's4'`，满足该条件才走这个分支。
                    if not missing and supplier != "s4":
                        # 引用现有的 `latest`，保存为`bids[supplier]`。
                        bids[supplier] = latest
                        # 设为初始值 `1`，更新`counts[supplier]`。
                        counts[supplier] += 1
                # 排序以固定输出顺序，保存为`ordered`。
                ordered = sorted(bids, key=lambda key: (bids[key], supplier_names[key]))
                # 从 `bids` 提取 `ordered[0]` 对应的数据，保存为`best`。
                best = bids[ordered[0]]
                # 按 `best * qty` 计算，更新`total`。
                total += best * qty
                # 将本项记入有序记录。
                detail.append((order, category, qty, bids))
                # 将本项记入有序记录。
                eligible.append(len(ordered))
                # 将本项记入有序记录。
                winners.append(supplier_names[ordered[0]])
                # 检查 `len(ordered) > 1`，满足该条件才走这个分支。
                if len(ordered) > 1:
                    # 将本项记入有序记录。
                    gaps.append((bids[ordered[1]] - best, order))
            # 排序以固定输出顺序，保存为`ranking`。
            ranking = sorted(counts, key=lambda key: (-counts[key], supplier_names[key]))
            # 汇集成列表，保存为`questions`。
            questions = [
                ("只考虑已核准供应商，逐单选最低最新有效报价，再乘该单数量。整批最低采购总额是多少？", total),
                ("按询价单编号升序，返回每单有最新有效报价的已核准供应商家数数组。", eligible),
                ("按询价单编号升序，返回各单最新有效报价最低的已核准供应商名称数组。", winners),
                ("仅考虑有至少两家已核准供应商有效报价的询价单。哪张单的第二低单价与最低单价差额最大？并列取编号最小，返回询价单编号。", min(gaps, key=lambda value: (-value[0], value[1]))[1]),
                ("把已核准供应商按参与报价的不同询价单数降序排名，并列按名称升序。返回名称数组。", [supplier_names[key] for key in ranking]),
            ]
            # 检查 `stage_two`，满足该条件才走这个分支。
            if stage_two:
                # 累加各条记录的可加数值，保存为`steel_cost`。
                steel_cost = sum(min(bids.values()) * qty for _, category, qty, bids in detail
                                 if category == "steel")
                # 收集符合筛选条件的各项，保存为`single`。
                single = [order for order, _, _, bids in detail if len(bids) == 2]
                # 收集符合筛选条件的各项，保存为`north_gap`。
                north_gap = [order for order, _, _, bids in detail if "s1" not in bids]
                # 收集符合筛选条件的各项，保存为`best_coverage`。
                best_coverage = [
                    supplier_names[key] for key in ranking if counts[key] == max(counts.values())
                ]
                # 累加各条记录的可加数值，保存为`north_cost`。
                north_cost = sum(
                    bids["s1"] * qty - min(bids.values()) * qty
                    for _, _, qty, bids in detail if "s1" in bids
                )
                # 调用 `questions.extend` 处理本步数据。
                questions.extend([
                    ("预算只覆盖 steel 类别。只向已核准供应商询价，逐单取最低最新有效报价乘数量，预算需要多少元？", steel_cost),
                    ("找出恰有两家已核准供应商给出有效报价的询价单，按编号升序返回编号数组，允许为空。", single),
                    ("哪些询价单没有收到已核准供应商 North 的有效报价？按编号升序返回数组。", north_gap),
                    ("哪些已核准供应商的有效报价覆盖询价单数达到本批最高？返回按名称升序的数组。", sorted(best_coverage)),
                    ("只看 North 有有效报价的单。如果都按 North 的最新有效单价采购，与逐单选择已核准供应商最低价相比总共多花多少元？按各单数量加权。", north_cost),
                ])
            # 根据 `split == 'historical'` 选择本步使用的值，保存为`label`。
            label = "test" if split == "historical" else split
            # 调用 `splits[split].extend` 处理本步数据。
            splits[split].extend((f"{label}-{cohort + 1}-{i}", f"批次 {batch}。{question}", expected)
                                 for i, (question, expected) in enumerate(questions, 1))
    # 引用现有的 `splits`，将结果交回调用方。
    return splits
