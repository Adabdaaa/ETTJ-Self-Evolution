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


def derive(parent, kind, proposal):
    text = proposal["text"].strip()
    if not text or len(text) > 8000 or re.search(r"\b(batch|order)-\d+\b", text, re.I):
        raise ValueError("Invalid candidate text or fixture-specific identifier")
    skills = dict(parent.skills)
    tools = {name: (description, source) for name, description, source in parent.tools}
    prompt = parent.prompt
    if kind == "prompt":
        prompt += "\n\n" + text
    else:
        name = component_name(proposal["name"])
        if kind == "skill":
            skills[name] = text
        elif kind == "tool":
            description = proposal["description"].strip()
            if not description or len(description) > 400:
                raise ValueError("Tool description must contain 1–400 characters")
            tools[name] = (description, text)
        else:
            raise ValueError("Unknown experiment group")
    return ExperimentVersion(prompt, tuple(sorted(skills.items())),
                             tuple((name, *values) for name, values in sorted(tools.items())),
                             parent.version)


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


def benchmark(path):
    splits = {"development": [], "validation": [], "test": []}
    supplier_names = {"s1": "North", "s2": "South", "s3": "West", "s4": "East"}
    with sqlite3.connect(path) as db:
        db.executescript(SCHEMA)
        db.executemany("INSERT INTO supplier VALUES (?,?,?,?)", [
            (tenant, key, name if tenant == "main" else name + "-other",
             int(key != "s4" or tenant == "other"))
            for tenant in ("main", "other") for key, name in supplier_names.items()
        ])
        for cohort in range(6):
            split = tuple(splits)[cohort // 2]
            batch = f"batch-{81 + cohort * 13}"
            eligible = []
            counts = dict.fromkeys(("s1", "s2", "s3"), 0)
            total = 0
            gaps = []
            winners = []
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
            splits[split].extend((f"{split}-{cohort + 1}-{i}", f"批次 {batch}。{question}", expected)
                                 for i, (question, expected) in enumerate(questions, 1))
    return splits
