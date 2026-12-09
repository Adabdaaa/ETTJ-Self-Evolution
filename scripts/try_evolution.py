"""One text-only evolution round using a deterministic procurement fixture."""

import argparse
import hashlib
import json
import os
import re
import sqlite3
from pathlib import Path
from time import perf_counter

from dotenv import dotenv_values
from langchain_core.tools import tool
from langchain_ollama import ChatOllama
from langgraph.errors import GraphRecursionError
from openai import APIError
from ollama import ResponseError
from httpx import RequestError

from ettj.agents.sql_agent import build_sql_agent
from ettj.harness import load_harness

CASE_ID = re.compile(r"\bA\d{3}\b", re.IGNORECASE)
DEEPSEEK_MODEL = "deepseek-flash"
OLLAMA_MODEL = "qwen3:4b-instruct-2507-q4_K_M"

PROMPT = """你是采购数据助手。用 SQL 查询后回答，数据存在 SQLite 合成库。
遇到不明字段可先查看表结构。金额单位为元。"""

FACTS = """业务口径：公司仅统计 tenant='main'。同一询价单及供应商编号可在不同租户重复。
quotes 每行是一次报价记录。有效报价的 amount 必须大于零。
同一租户、询价单和供应商的有效报价多于一条时，按 revision 最大的一条计算。
supplier 的 id 必须与 tenant 一起关联。询价单 quote_id 对应 inquiry.id。"""

DEV = [
    ("dev-1", "A101 有效报价供应商的最新报价合计多少元？", 290),
    ("dev-2", "A102 一共有几家有效报价供应商？", 2),
    ("dev-3", "A103 最低有效报价是哪家供应商？返回供应商名称。", "嘉禾"),
]
HOLDOUT = [
    ("eval-1", "A104 的最新有效报价均价是多少元？", 350),
    ("eval-2", "A105 的最新有效报价中，最低价供应商叫什么？", "恒久"),
    ("eval-3", "A106 有效报价至少有一家低于 95 元吗？返回 true 或 false。", False),
    ("eval-4", "A107 有效报价供应商的最新报价合计多少元？", 900),
]


NEXT_HOLDOUT = [
    ("r2-1", "询价单 A108 上，每家供应商只取最新有效报价，均价多少元？", 210),
    ("r2-2", "询价单 A109 以每家最新有效报价比较，最低价是哪家？返回名称。", "远峰"),
    ("r2-3", "询价单 A110 每家供应商取最新有效报价后，有低于 125 元的吗？", False),
    ("r2-4", "询价单 A111 的各家供应商最新有效报价加起来是多少元？", 980),
]
NEXT_PRICES = [
    [(90, 180), (170, 240), (0,)],
    [(90, 240), (220,), (300, 190)],
    [(75, 140), (150,), (0,)],
    [(510, 400), (380, 0), (350, 200)],
]


def seed(path, *, second_round=False):
    with sqlite3.connect(path) as db:
        db.executescript("""
        CREATE TABLE inquiry(tenant TEXT, id TEXT, PRIMARY KEY(tenant,id));
        CREATE TABLE supplier(tenant TEXT, id TEXT, name TEXT, PRIMARY KEY(tenant,id));
        CREATE TABLE quotes(tenant TEXT, quote_id TEXT, supplier_id TEXT,
                            revision INT, amount INT,
                            PRIMARY KEY(tenant,quote_id,supplier_id,revision));
        INSERT INTO supplier VALUES ('main','s1','恒久'),('main','s2','嘉禾'),
          ('main','s3','远峰'),('other','s1','其他租户供应商');
        """)
        prices = [
            [(160, 120), (200, 170), (0,)],
            [(98, 101), (108,), (-4, 0)],
            [(80, 140), (110,), (240,)],
            [(230, 300), (400,), (0,)],
            [(450, 290), (100, 310), (0,)],
            [(80, 100), (102,), (0,)],
            [(650, 400), (500, 0), (-10,)],
        ]
        if second_round:
            prices.extend(NEXT_PRICES)
        for index, order in enumerate(prices, 101):
            code = f"A{index}"
            db.executemany("INSERT INTO inquiry VALUES (?,?)", [("main", code), ("other", code)])
            db.execute("INSERT INTO quotes VALUES ('other', ?, 's1', 10, 1)", (code,))
            rows = [
                ("main", code, f"s{supplier}", revision, amount)
                for supplier, amounts in enumerate(order, 1)
                for revision, amount in enumerate(amounts, 1)
            ]
            db.executemany("INSERT INTO quotes VALUES (?,?,?,?,?)", rows)


def query_tool(path):
    @tool
    def query(sql: str) -> str:
        """Run a single read-only SQLite SELECT against the procurement fixture."""
        with sqlite3.connect(f"{path.as_uri()}?mode=ro&immutable=1", uri=True) as db:
            db.set_authorizer(lambda action, *_: (
                sqlite3.SQLITE_OK if action in {
                    sqlite3.SQLITE_SELECT, sqlite3.SQLITE_READ,
                    sqlite3.SQLITE_FUNCTION, sqlite3.SQLITE_RECURSIVE,
                } else sqlite3.SQLITE_DENY
            ))
            db.set_progress_handler(lambda: 1, 100_000)
            try:
                cursor = db.execute(sql)
                return json.dumps(
                    {"columns": [col[0] for col in cursor.description], "rows": cursor.fetchmany(51)},
                    ensure_ascii=False,
                )
            except sqlite3.Error as exc:
                return f"SQL error: {exc}"

    return query


def score(content, expected):
    try:
        value = json.loads(content.strip())
    except (ValueError, AttributeError):
        return False
    return same_value(value, expected)


def same_value(value, expected):
    if isinstance(expected, list):
        return isinstance(value, list) and len(value) == len(expected) and all(
            same_value(item, reference) for item, reference in zip(value, expected)
        )
    return type(value) is type(expected) and value == expected or (
        type(expected) is int and type(value) is float and value == expected
    )


def run(model, snapshot, fixture, tasks, *, extra_tools=(), verbose=True):
    agent = build_sql_agent(model=model, tools=[query_tool(fixture), *extra_tools], harness=snapshot,
                            use_trim=False, use_audit=False)
    records = []
    for identifier, question, expected in tasks:
        start = perf_counter()
        request = f"{question}\n只输出一个 JSON 值，不要加 Markdown 或解释。"
        error = None
        try:
            messages = agent.invoke({"messages": [("user", request)]},
                                {"recursion_limit": 12})["messages"][1:]
            final = messages[-1].content
        except (APIError, GraphRecursionError, ResponseError, RequestError) as exc:
            messages, final = [], None
            error = f"{type(exc).__name__}: {exc}"
        records.append({
            "id": identifier, "question": question, "expected": expected, "answer": final,
            "correct": score(final, expected), "error": error, "seconds": round(perf_counter() - start, 2),
            "messages": [message.model_dump(mode="json") for message in messages],
        })
        if verbose:
            print(f"{identifier}: {final!r} expected={expected!r} correct={records[-1]['correct']}",
                  flush=True)
    return records


def build_models(args):
    if args.provider == "deepseek":
        from langchain_openai import ChatOpenAI

        if args.env_file is not None and not args.env_file.is_file():
            raise ValueError("The specified --env-file does not exist")
        settings = dotenv_values(args.env_file or Path(".env"), interpolate=False)
        key = os.getenv("DEEPSEEK_API_KEY") or settings.get("DEEPSEEK_API_KEY")
        if not key:
            raise ValueError("Set DEEPSEEK_API_KEY or provide a local --env-file containing it")
        model_name = (
            args.model or os.getenv("DEEPSEEK_MODEL") or settings.get("DEEPSEEK_MODEL")
            or DEEPSEEK_MODEL
        )
        base_url = (
            os.getenv("DEEPSEEK_BASE_URL") or settings.get("DEEPSEEK_BASE_URL")
            or "https://api.deepseek.com"
        )
        model = ChatOpenAI(
            model=model_name, api_key=key, temperature=0, max_tokens=1536, timeout=90,
            max_retries=1, extra_body={"thinking": {"type": "disabled"}},
            base_url=base_url,
        )
        evolution_model = model.bind(response_format={"type": "json_object"})
    else:
        model_name = args.model or OLLAMA_MODEL
        model = ChatOllama(
            model=model_name, base_url="http://127.0.0.1:11434", temperature=0,
            seed=42, num_predict=768, client_kwargs={"timeout": 90},
        )
        evolution_model = model.bind(format="json")
    return model_name, model, evolution_model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--provider", choices=("ollama", "deepseek"), default="ollama")
    parser.add_argument("--model")
    parser.add_argument("--env-file", type=Path, help="Read DeepSeek settings from a local file.")
    parser.add_argument("--replay", type=Path, help="Use the exact candidate JSON from a previous run.")
    parser.add_argument("--prior-report", type=Path,
                        help="Use round-one results as development evidence and evaluate fresh cases.")
    args = parser.parse_args()
    try:
        model_name, model, evolution_model = build_models(args)
    except ValueError as exc:
        parser.error(str(exc))
    output = args.out.resolve()
    output.mkdir(parents=True, exist_ok=False)
    fixture = output / "fixture.sqlite"
    seed(fixture, second_round=args.prior_report is not None)
    schema = ("inquiry(tenant,id); supplier(tenant,id,name); "
              "quotes(tenant,quote_id,supplier_id,revision,amount)")
    fixed = FACTS + "\n表结构：" + schema
    base = output / "baseline"
    base.mkdir()
    (base / "prompt.md").write_text(PROMPT + "\n\n" + fixed, encoding="utf-8")
    baseline = load_harness(base)

    prior = None
    if args.prior_report is not None:
        prior = json.loads(args.prior_report.read_text(encoding="utf-8"))
        # Round-one evaluation has already been inspected, so it is development evidence here.
        development = prior["development"] + prior["baseline"] + prior["revised"]
    elif args.replay is None:
        development = run(model, baseline, fixture, DEV)
    else:
        evidence_file = args.replay.with_name("development.json")
        development = json.loads(evidence_file.read_text(encoding="utf-8"))
    (output / "development.json").write_text(
        json.dumps(development, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    failures = [row for row in development if not row["correct"]]
    if not failures and args.replay is None:
        raise SystemExit("No development failure observed. No candidate was generated.")
    instruction = (
        "你是 Evolution Agent。根据真实失败轨迹设计一项可泛化的 Runtime 行为改进。"
        "只返回 JSON 对象，字段 kind 为 prompt 或 skill，字段 text 为要追加的中文行为文本。"
        "skill 文本第一行是标题，第二行是用途描述。保持固定业务口径。"
        "不得写入题号、测试答案、固定数据值或可执行程序。"
    )
    evidence = []
    for row in failures:
        item = {key: row[key] for key in ("question", "expected", "answer")}
        queries = []
        for message in row["messages"]:
            for call in message.get("tool_calls", []):
                if call["name"] == "query":
                    queries.append({"sql": call["args"].get("sql")})
            if message.get("name") == "query" and message["type"] == "tool" and queries:
                queries[-1]["result"] = message["content"]
        item["queries"] = queries
        evidence.append(item)
    if prior is not None:
        instruction += (
            "区分查询错误、数据口径错误及答案格式错误。"
            "既有候选未提高严格准确率。选择能直接解决反复出现的失败的行为，"
            "并说明 Runtime 在何时如何执行。不要只是重复固定业务口径。"
        )
        evidence = {
            "first_round_candidate": prior["candidate"],
            "original_development_failures": evidence[:len(prior["development"])],
            "prior_comparison_failures": evidence[len(prior["development"]):],
        }
    evidence = CASE_ID.sub("<询价单编号>", json.dumps(evidence, ensure_ascii=False))
    proposal = evolution_model.invoke([
        ("system", instruction), ("user", f"{PROMPT}\n{fixed}\n开发失败：{evidence}"),
    ]) if args.replay is None else None
    raw = args.replay.read_text(encoding="utf-8") if proposal is None else proposal.content
    (output / "candidate-raw.json").write_text(raw, encoding="utf-8")
    candidate = json.loads(raw)
    if candidate["kind"] not in {"prompt", "skill"} or not isinstance(candidate["text"], str):
        raise ValueError("Expected a Prompt or Skill text candidate")
    text = candidate["text"].strip()
    if CASE_ID.search(text):
        raise ValueError("Candidate contains a fixture-specific inquiry ID")
    if not text or len(text) > 5000:
        raise ValueError("Candidate text exceeds the supported size or is empty")
    folder = output / "candidate"
    folder.mkdir()
    prompt = PROMPT
    if candidate["kind"] == "prompt":
        prompt += "\n\n" + text
    else:
        skill = folder / "skills" / "procurement" / "SKILL.md"
        skill.parent.mkdir(parents=True)
        skill.write_text(text, encoding="utf-8")
    (folder / "prompt.md").write_text(prompt + "\n\n" + fixed, encoding="utf-8")
    revised = load_harness(folder)
    print(f"Candidate {candidate['kind']}: {text}", flush=True)
    tasks = NEXT_HOLDOUT if prior is not None else HOLDOUT
    report = {
        "prior_report": str(args.prior_report) if args.prior_report else None,
        "provider": args.provider, "model": model_name,
        "seed": 42 if args.provider == "ollama" else None, "fixture_sha256": hashlib.sha256(fixture.read_bytes()).hexdigest(),
        "baseline_version": baseline.version, "candidate_version": revised.version,
        "candidate": candidate, "development": development,
        "baseline": run(model, baseline, fixture, tasks),
        "revised": run(model, revised, fixture, tasks),
    }
    (output / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2),
                                      encoding="utf-8")


if __name__ == "__main__":
    main()
