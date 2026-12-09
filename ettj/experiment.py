"""Deterministic procurement benchmark and immutable experiment generations."""

from dataclasses import asdict, dataclass
from hashlib import sha256
import json
import re
import sqlite3


@dataclass(frozen=True)
class ExperimentVersion:
    prompt: str
    skills: tuple[tuple[str, str], ...]
    tools: tuple[tuple[str, str, str], ...]
    parent: str | None = None

    @property
    def version(self):
        payload = json.dumps(asdict(self), ensure_ascii=False, sort_keys=True)
        return sha256(payload.encode("utf-8")).hexdigest()


def component_name(name):
    # Treat conventional kebab-case model output as an equivalent tool identifier.
    name = name.replace("-", "_")
    if not re.fullmatch(r"[a-z][a-z0-9_]{0,63}", name) or name in {"query", "read_skill"}:
        raise ValueError("Invalid or reserved component name")
    return name


def derive(parent, group, proposal):
    edits = proposal.get("edits")
    if edits is None and group != "free":
        edits = [{**proposal, "kind": group, "op": "append" if group == "prompt" else "upsert"}]
    if not isinstance(edits, list) or not 1 <= len(edits) <= 6:
        raise ValueError("Supply between one and six component edits")
    skills = dict(parent.skills)
    tools = {name: (description, source) for name, description, source in parent.tools}
    prompt = parent.prompt
    for edit in edits:
        kind, op = edit["kind"], edit["op"]
        if kind not in {"prompt", "skill", "tool"} or group not in {kind, "free"}:
            raise ValueError(f"Cannot edit {kind} in the {group} group")
        text = edit.get("text", "").strip()
        if op != "delete" and (
            not text or len(text) > 8000 or re.search(r"\b(batch|order)-\d+\b", text, re.I)
        ):
            raise ValueError("Invalid candidate text or fixture-specific identifier")
        if kind == "prompt":
            if op not in {"append", "rewrite"}:
                raise ValueError("Prompt edits must append or rewrite")
            prompt = f"{prompt}\n\n{text}" if op == "append" else text
            if len(prompt) > 8000:
                raise ValueError("Prompt exceeds the version budget")
            continue

        name = component_name(edit["name"])
        components = skills if kind == "skill" else tools
        if op == "delete":
            del components[name]
            continue
        if op == "merge":
            names = {component_name(source) for source in edit["sources"]}
            if len(names) < 2 or not names <= components.keys() or (
                name in components and name not in names
            ):
                raise ValueError("Merge requires two existing components and an unambiguous target")
            for source in names:
                del components[source]
        elif op == "add" and name in components or op == "modify" and name not in components:
            raise ValueError("Component existence does not match the requested operation")
        elif op not in {"add", "modify", "upsert"}:
            raise ValueError("Unknown component operation")
        if kind == "skill":
            components[name] = text
        else:
            description = edit["description"].strip()
            if not description or len(description) > 400:
                raise ValueError("Tool description must contain 1–400 characters")
            components[name] = (description, text)
    child = ExperimentVersion(prompt, tuple(sorted(skills.items())),
                              tuple((name, *values) for name, values in sorted(tools.items())),
                              parent.version)
    if (child.prompt, child.skills, child.tools) == (parent.prompt, parent.skills, parent.tools):
        raise ValueError("Candidate has no component changes")
    return child


def decide(parent_scores, child_scores):
    if parent_scores.keys() != child_scores.keys():
        raise ValueError("Validation must compare identical tasks")
    return (sum(child_scores.values()) > sum(parent_scores.values())
            and all(child_scores[case] for case, correct in parent_scores.items() if correct))


SCHEMA = """
CREATE TABLE inquiry (tenant TEXT, id TEXT, batch TEXT, category TEXT, qty INTEGER,
                      PRIMARY KEY(tenant,id));
CREATE TABLE supplier (tenant TEXT, id TEXT, name TEXT, approved INTEGER,
                       PRIMARY KEY(tenant,id));
CREATE TABLE quotes (tenant TEXT, quote_id TEXT, supplier_id TEXT, revision INTEGER, amount INTEGER,
                     PRIMARY KEY(tenant,quote_id,supplier_id,revision));
"""

FACTS = """SQLite 采购模拟库。只统计 tenant='main'，所有关联使用 tenant 和业务键。
inquiry(tenant,id,batch,category,qty) 的 id 是询价单编号。
supplier(tenant,id,name,approved) 的 approved=1 表示已核准。
quotes(tenant,quote_id,supplier_id,revision,amount) 中 amount 为元/件，正数才是有效报价。
先排除非正数，再按租户、询价单、供应商找最大 revision；该行是最新有效报价。
规格相同时可直接比较单价。询价单最低可采购成本=最低合格单价乘 qty。
最低单价相同的供应商按名称升序，排序题按所指定字段输出。"""


def benchmark(path, *, stage_two=False, stage_21=False, stage_22=False):
    splits = {"development": [], "validation": [], "test": []}
    if stage_22:
        stage_21 = True
        splits["transfer"] = []
        splits["cross_transfer"] = []
    if stage_21:
        stage_two = True
        splits["historical"] = []
    supplier_names = {"s1": "North", "s2": "South", "s3": "West", "s4": "East"}
    with sqlite3.connect(path) as db:
        db.executescript(SCHEMA)
        db.executemany("INSERT INTO supplier VALUES (?,?,?,?)", [
            (tenant, key, name if tenant == "main" else name + "-other",
             int(key != "s4" or tenant == "other"))
            for tenant in ("main", "other") for key, name in supplier_names.items()
        ])
        for cohort in range(11 if stage_22 else 7 if stage_21 else 5 if stage_two else 6):
            split = "cross_transfer" if cohort >= 9 else "transfer" if cohort >= 7 else ("development", "development", "validation", "historical", "historical",
                     "test", "test")[cohort] if stage_21 else (
                ("development", "development", "validation", "test", "test")[cohort]
            ) if stage_two else (
                tuple(splits)[cohort // 2]
            )
            batch = f"batch-{81 + cohort * 13}"
            eligible = []
            counts = dict.fromkeys(("s1", "s2", "s3"), 0)
            total = 0
            gaps = []
            winners = []
            detail = []
            for item in range(4):
                order = f"order-{300 + cohort * 17 + item * 3}"
                category = ("steel", "glass")[item % 2]
                qty = 2 + (cohort + item * 2) % 7
                db.executemany("INSERT INTO inquiry VALUES (?,?,?,?,?)", [
                    ("main", order, batch, category, qty), ("other", order, batch, category, 999)
                ])
                bids = {}
                for supplier_index, supplier in enumerate(supplier_names):
                    latest = 18 + (cohort * 19 + item * 11 + supplier_index * 17) % 53
                    missing = (item + cohort + supplier_index) % 7 == 0
                    history = (0, -4, 0) if missing else (latest + 18, latest, 0)
                    db.executemany("INSERT INTO quotes VALUES (?,?,?,?,?)", [
                        ("main", order, supplier, rev, amount)
                        for rev, amount in enumerate(history, 1)
                    ])
                    db.execute("INSERT INTO quotes VALUES (?,?,?,?,?)",
                               ("other", order, supplier, 9, 1))
                    if not missing and supplier != "s4":
                        bids[supplier] = latest
                        counts[supplier] += 1
                ordered = sorted(bids, key=lambda key: (bids[key], supplier_names[key]))
                best = bids[ordered[0]]
                total += best * qty
                detail.append((order, category, qty, bids))
                eligible.append(len(ordered))
                winners.append(supplier_names[ordered[0]])
                if len(ordered) > 1:
                    gaps.append((bids[ordered[1]] - best, order))
            ranking = sorted(counts, key=lambda key: (-counts[key], supplier_names[key]))
            questions = [
                ("只考虑已核准供应商，逐单选最低最新有效报价，再乘该单数量。整批最低采购总额是多少？", total),
                ("按询价单编号升序，返回每单有最新有效报价的已核准供应商家数数组。", eligible),
                ("按询价单编号升序，返回各单最新有效报价最低的已核准供应商名称数组。", winners),
                ("仅考虑有至少两家已核准供应商有效报价的询价单。哪张单的第二低单价与最低单价差额最大？并列取编号最小，返回询价单编号。", min(gaps, key=lambda value: (-value[0], value[1]))[1]),
                ("把已核准供应商按参与报价的不同询价单数降序排名，并列按名称升序。返回名称数组。", [supplier_names[key] for key in ranking]),
            ]
            if stage_two:
                steel_cost = sum(min(bids.values()) * qty for _, category, qty, bids in detail
                                 if category == "steel")
                single = [order for order, _, _, bids in detail if len(bids) == 2]
                north_gap = [order for order, _, _, bids in detail if "s1" not in bids]
                best_coverage = [
                    supplier_names[key] for key in ranking if counts[key] == max(counts.values())
                ]
                north_cost = sum(
                    bids["s1"] * qty - min(bids.values()) * qty
                    for _, _, qty, bids in detail if "s1" in bids
                )
                questions.extend([
                    ("预算只覆盖 steel 类别。只向已核准供应商询价，逐单取最低最新有效报价乘数量，预算需要多少元？", steel_cost),
                    ("找出恰有两家已核准供应商给出有效报价的询价单，按编号升序返回编号数组，允许为空。", single),
                    ("哪些询价单没有收到已核准供应商 North 的有效报价？按编号升序返回数组。", north_gap),
                    ("哪些已核准供应商的有效报价覆盖询价单数达到本批最高？返回按名称升序的数组。", sorted(best_coverage)),
                    ("只看 North 有有效报价的单。如果都按 North 的最新有效单价采购，与逐单选择已核准供应商最低价相比总共多花多少元？按各单数量加权。", north_cost),
                ])
            label = "test" if split == "historical" else split
            splits[split].extend((f"{label}-{cohort + 1}-{i}", f"批次 {batch}。{question}", expected)
                                 for i, (question, expected) in enumerate(questions, 1))
    return splits
