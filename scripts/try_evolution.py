# 运行早期文本候选实验，从失败样例中生成改动，再与基线对照。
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

# 调用 `re.compile` 处理本步数据，保存为`CASE_ID`。
CASE_ID = re.compile(r"\bA\d{3}\b", re.IGNORECASE)
# 设为初始值 `'deepseek-flash'`，保存为`DEEPSEEK_MODEL`。
DEEPSEEK_MODEL = "deepseek-flash"
# 设为初始值 `'qwen3:4b-instruct-2507-q4_K_M'`，保存为`OLLAMA_MODEL`。
OLLAMA_MODEL = "qwen3:4b-instruct-2507-q4_K_M"

# 设置后续运行要使用的固定文本，保存为`PROMPT`。
PROMPT = """你是采购数据助手。用 SQL 查询后回答，数据存在 SQLite 合成库。
遇到不明字段可先查看表结构。金额单位为元。"""

# 设置后续运行要使用的固定文本，保存为`FACTS`。
FACTS = """业务口径：公司仅统计 tenant='main'。同一询价单及供应商编号可在不同租户重复。
quotes 每行是一次报价记录。有效报价的 amount 必须大于零。
同一租户、询价单和供应商的有效报价多于一条时，按 revision 最大的一条计算。
supplier 的 id 必须与 tenant 一起关联。询价单 quote_id 对应 inquiry.id。"""

# 汇集成列表，保存为`DEV`。
DEV = [
    ("dev-1", "A101 有效报价供应商的最新报价合计多少元？", 290),
    ("dev-2", "A102 一共有几家有效报价供应商？", 2),
    ("dev-3", "A103 最低有效报价是哪家供应商？返回供应商名称。", "嘉禾"),
]
# 汇集成列表，保存为`HOLDOUT`。
HOLDOUT = [
    ("eval-1", "A104 的最新有效报价均价是多少元？", 350),
    ("eval-2", "A105 的最新有效报价中，最低价供应商叫什么？", "恒久"),
    ("eval-3", "A106 有效报价至少有一家低于 95 元吗？返回 true 或 false。", False),
    ("eval-4", "A107 有效报价供应商的最新报价合计多少元？", 900),
]


# 汇集成列表，保存为`NEXT_HOLDOUT`。
NEXT_HOLDOUT = [
    ("r2-1", "询价单 A108 上，每家供应商只取最新有效报价，均价多少元？", 210),
    ("r2-2", "询价单 A109 以每家最新有效报价比较，最低价是哪家？返回名称。", "远峰"),
    ("r2-3", "询价单 A110 每家供应商取最新有效报价后，有低于 125 元的吗？", False),
    ("r2-4", "询价单 A111 的各家供应商最新有效报价加起来是多少元？", 980),
]
# 汇集成列表，保存为`NEXT_PRICES`。
NEXT_PRICES = [
    [(90, 180), (170, 240), (0,)],
    [(90, 240), (220,), (300, 190)],
    [(75, 140), (150,), (0,)],
    [(510, 400), (380, 0), (350, 200)],
]


# 封装 `seed` 对应的职责；输入为 本次读取或写入的路径。
def seed(path, *, second_round=False):
    # 用上下文管理器管理 `sqlite3.connect(path)` 的生命周期。
    with sqlite3.connect(path) as db:
        # 调用 `db.executescript` 处理本步数据。
        db.executescript("""
        CREATE TABLE inquiry(tenant TEXT, id TEXT, PRIMARY KEY(tenant,id));
        CREATE TABLE supplier(tenant TEXT, id TEXT, name TEXT, PRIMARY KEY(tenant,id));
        CREATE TABLE quotes(tenant TEXT, quote_id TEXT, supplier_id TEXT,
                            revision INT, amount INT,
                            PRIMARY KEY(tenant,quote_id,supplier_id,revision));
        INSERT INTO supplier VALUES ('main','s1','恒久'),('main','s2','嘉禾'),
          ('main','s3','远峰'),('other','s1','其他租户供应商');
        """)
        # 汇集成列表，保存为`prices`。
        prices = [
            [(160, 120), (200, 170), (0,)],
            [(98, 101), (108,), (-4, 0)],
            [(80, 140), (110,), (240,)],
            [(230, 300), (400,), (0,)],
            [(450, 290), (100, 310), (0,)],
            [(80, 100), (102,), (0,)],
            [(650, 400), (500, 0), (-10,)],
        ]
        # 检查 `second_round`，满足该条件才走这个分支。
        if second_round:
            # 调用 `prices.extend` 处理本步数据。
            prices.extend(NEXT_PRICES)
        # 逐项遍历`enumerate(prices, 101)`，当前项绑定到 `(index, order)`。
        for index, order in enumerate(prices, 101):
            # 计算 `f'A{index}'`，保存为`code`。
            code = f"A{index}"
            # 调用 `db.executemany` 处理本步数据。
            db.executemany("INSERT INTO inquiry VALUES (?,?)", [("main", code), ("other", code)])
            # 把语句和参数交给当前数据库会话。
            db.execute("INSERT INTO quotes VALUES ('other', ?, 's1', 10, 1)", (code,))
            # 逐项转换输入并收集结果，保存为本次查询或评估返回的记录。
            rows = [
                ("main", code, f"s{supplier}", revision, amount)
                for supplier, amounts in enumerate(order, 1)
                for revision, amount in enumerate(amounts, 1)
            ]
            # 调用 `db.executemany` 处理本步数据。
            db.executemany("INSERT INTO quotes VALUES (?,?,?,?,?)", rows)


# 封装 `query_tool` 对应的职责；输入为 本次读取或写入的路径。
def query_tool(path):
    @tool
    # 封装 `query` 对应的职责；输入为 `sql`。
    def query(sql: str) -> str:
        # 保留原文档字符串；它也可能被工具接口用作模型可见说明。
        """Run a single read-only SQLite SELECT against the procurement fixture."""
        # 用上下文管理器管理 `sqlite3.connect(f'{path.as_uri()}?mode=ro&immutable=1', uri=True)` 的生命周期。
        with sqlite3.connect(f"{path.as_uri()}?mode=ro&immutable=1", uri=True) as db:
            # 调用 `db.set_authorizer` 处理本步数据。
            db.set_authorizer(lambda action, *_: (
                sqlite3.SQLITE_OK if action in {
                    sqlite3.SQLITE_SELECT, sqlite3.SQLITE_READ,
                    sqlite3.SQLITE_FUNCTION, sqlite3.SQLITE_RECURSIVE,
                } else sqlite3.SQLITE_DENY
            ))
            # 调用 `db.set_progress_handler` 处理本步数据。
            db.set_progress_handler(lambda: 1, 100_000)
            # 把可能失败的操作放入显式异常处理范围。
            try:
                # 把语句和参数交给当前数据库会话，保存为本次数据库操作的游标。
                cursor = db.execute(sql)
                # 将对象序列化为 JSON 文本，将结果交回调用方。
                return json.dumps(
                    {"columns": [col[0] for col in cursor.description], "rows": cursor.fetchmany(51)},
                    ensure_ascii=False,
                )
            # 捕获 `sqlite3.Error`，进入本地错误处理。
            except sqlite3.Error as exc:
                # 计算 `f'SQL error: {exc}'`，将结果交回调用方。
                return f"SQL error: {exc}"

    # 引用现有的 待执行的查询，将结果交回调用方。
    return query


# 封装 `score` 对应的职责；输入为 `content`、本次比较的期望值。
def score(content, expected):
    # 把可能失败的操作放入显式异常处理范围。
    try:
        # 将 JSON 文本解析成对象，保存为`value`。
        value = json.loads(content.strip())
    # 捕获 `(ValueError, AttributeError)`，进入本地错误处理。
    except (ValueError, AttributeError):
        # 设为初始值 `False`，将结果交回调用方。
        return False
    # 调用 `same_value` 处理本步数据，将结果交回调用方。
    return same_value(value, expected)


# 封装 `same_value` 对应的职责；输入为 `value`、本次比较的期望值。
def same_value(value, expected):
    # 检查 `isinstance(expected, list)`，满足该条件才走这个分支。
    if isinstance(expected, list):
        # 按 `isinstance(value, list) and len(value) == len(expected) and all((same_value(item, reference) for ite…` 计算，将结果交回调用方。
        return isinstance(value, list) and len(value) == len(expected) and all(
            same_value(item, reference) for item, reference in zip(value, expected)
        )
    # 按 `type(value) is type(expected) and value == expected or (type(expected) is int and type(value) is flo…` 计算，将结果交回调用方。
    return type(value) is type(expected) and value == expected or (
        type(expected) is int and type(value) is float and value == expected
    )


# 封装 `run` 对应的职责；输入为 本轮使用的模型、`snapshot`、本次评估使用的合成数据夹具、`tasks`。
def run(model, snapshot, fixture, tasks, *, extra_tools=(), verbose=True):
    # 调用 `build_sql_agent` 处理本步数据，保存为`agent`。
    agent = build_sql_agent(model=model, tools=[query_tool(fixture), *extra_tools], harness=snapshot,
                            use_trim=False, use_audit=False)
    # 汇集成列表，保存为供按引用回查的完整记录。
    records = []
    # 逐项遍历`tasks`，当前项绑定到 `(identifier, question, expected)`。
    for identifier, question, expected in tasks:
        # 调用 `perf_counter` 处理本步数据，保存为`start`。
        start = perf_counter()
        # 计算 `f'{question}\n只输出一个 JSON 值，不要加 Markdown 或解释。'`，保存为当前调用请求。
        request = f"{question}\n只输出一个 JSON 值，不要加 Markdown 或解释。"
        # 初始化为未设置，保存为`error`。
        error = None
        # 把可能失败的操作放入显式异常处理范围。
        try:
            # 从 `agent.invoke({'messages': [('user', request)]}, {'recursion_limit': 12})['messages']` 提取 `1:` 对应的数据，保存为传给模型或从检查点读出的消息。
            messages = agent.invoke({"messages": [("user", request)]},
                                {"recursion_limit": 12})["messages"][1:]
            # 引用现有的 `messages[-1].content`，保存为`final`。
            final = messages[-1].content
        # 捕获 `(APIError, GraphRecursionError, ResponseError, RequestError)`，进入本地错误处理。
        except (APIError, GraphRecursionError, ResponseError, RequestError) as exc:
            # 保存为定长组合，保存为`(messages, final)`。
            messages, final = [], None
            # 计算 `f'{type(exc).__name__}: {exc}'`，保存为`error`。
            error = f"{type(exc).__name__}: {exc}"
        # 将本项记入有序记录。
        records.append({
            "id": identifier, "question": question, "expected": expected, "answer": final,
            "correct": score(final, expected), "error": error, "seconds": round(perf_counter() - start, 2),
            "messages": [message.model_dump(mode="json") for message in messages],
        })
        # 检查 `verbose`，满足该条件才走这个分支。
        if verbose:
            # 将这一步的状态输出到终端。
            print(f"{identifier}: {final!r} expected={expected!r} correct={records[-1]['correct']}",
                  flush=True)
    # 引用现有的 供按引用回查的完整记录，将结果交回调用方。
    return records


# 组装`models`；输入为 命令行解析得到的参数。
def build_models(args):
    # 检查 `args.provider == 'deepseek'`，满足该条件才走这个分支。
    if args.provider == "deepseek":
        from langchain_openai import ChatOpenAI

        # 检查 `args.env_file is not None and (not args.env_file.is_file())`，满足该条件才走这个分支。
        if args.env_file is not None and not args.env_file.is_file():
            # 抛出 `ValueError('The specified --env-file does not exist')`，阻止无效输入继续进入后续流程。
            raise ValueError("The specified --env-file does not exist")
        # 调用 `dotenv_values` 处理本步数据，保存为初始化后可复用的配置。
        settings = dotenv_values(args.env_file or Path(".env"), interpolate=False)
        # 按 `os.getenv('DEEPSEEK_API_KEY') or settings.get('DEEPSEEK_API_KEY')` 计算，保存为`key`。
        key = os.getenv("DEEPSEEK_API_KEY") or settings.get("DEEPSEEK_API_KEY")
        # 检查 `not key`，满足该条件才走这个分支。
        if not key:
            # 抛出 `ValueError('Set DEEPSEEK_API_KEY or provide a local --env-file containing it')`，阻止无效输入继续进入后续流程。
            raise ValueError("Set DEEPSEEK_API_KEY or provide a local --env-file containing it")
        # 按 `args.model or os.getenv('DEEPSEEK_MODEL') or settings.get('DEEPSEEK_MODEL') or DEEPSEEK_MODEL` 计算，保存为`model_name`。
        model_name = (
            args.model or os.getenv("DEEPSEEK_MODEL") or settings.get("DEEPSEEK_MODEL")
            or DEEPSEEK_MODEL
        )
        # 按 `os.getenv('DEEPSEEK_BASE_URL') or settings.get('DEEPSEEK_BASE_URL') or 'https://api.deepseek.com'` 计算，保存为`base_url`。
        base_url = (
            os.getenv("DEEPSEEK_BASE_URL") or settings.get("DEEPSEEK_BASE_URL")
            or "https://api.deepseek.com"
        )
        # 调用 `ChatOpenAI` 处理本步数据，保存为本轮使用的模型。
        model = ChatOpenAI(
            model=model_name, api_key=key, temperature=0, max_tokens=1536, timeout=90,
            max_retries=1, extra_body={"thinking": {"type": "disabled"}},
            base_url=base_url,
        )
        # 调用 `model.bind` 处理本步数据，保存为`evolution_model`。
        evolution_model = model.bind(response_format={"type": "json_object"})
    else:
        # 按 `args.model or OLLAMA_MODEL` 计算，保存为`model_name`。
        model_name = args.model or OLLAMA_MODEL
        # 调用 `ChatOllama` 处理本步数据，保存为本轮使用的模型。
        model = ChatOllama(
            model=model_name, base_url="http://127.0.0.1:11434", temperature=0,
            seed=42, num_predict=768, client_kwargs={"timeout": 90},
        )
        # 调用 `model.bind` 处理本步数据，保存为`evolution_model`。
        evolution_model = model.bind(format="json")
    # 保存为定长组合，将结果交回调用方。
    return model_name, model, evolution_model


# 脚本入口：集中读取参数、执行操作并给出运行结果。
def main():
    # 调用 `argparse.ArgumentParser` 处理本步数据，保存为命令行参数解析器。
    parser = argparse.ArgumentParser(description=__doc__)
    # 配置命令行选项 `'--out'`。
    parser.add_argument("--out", type=Path, required=True)
    # 配置命令行选项 `'--provider'`。
    parser.add_argument("--provider", choices=("ollama", "deepseek"), default="ollama")
    # 配置命令行选项 `'--model'`。
    parser.add_argument("--model")
    # 配置命令行选项 `'--env-file'`。
    parser.add_argument("--env-file", type=Path, help="Read DeepSeek settings from a local file.")
    # 配置命令行选项 `'--replay'`。
    parser.add_argument("--replay", type=Path, help="Use the exact candidate JSON from a previous run.")
    # 配置命令行选项 `'--prior-report'`。
    parser.add_argument("--prior-report", type=Path,
                        help="Use round-one results as development evidence and evaluate fresh cases.")
    # 解析并校验用户给出的命令行参数，保存为命令行解析得到的参数。
    args = parser.parse_args()
    # 把可能失败的操作放入显式异常处理范围。
    try:
        # 调用 `build_models` 处理本步数据，保存为`(model_name, model, evolution_model)`。
        model_name, model, evolution_model = build_models(args)
    # 捕获 `ValueError`，进入本地错误处理。
    except ValueError as exc:
        # 调用 `parser.error` 处理本步数据。
        parser.error(str(exc))
    # 调用 `args.out.resolve` 处理本步数据，保存为`output`。
    output = args.out.resolve()
    # 创建本轮所需目录。
    output.mkdir(parents=True, exist_ok=False)
    # 按 `output / 'fixture.sqlite'` 计算，保存为本次评估使用的合成数据夹具。
    fixture = output / "fixture.sqlite"
    # 调用 `seed` 处理本步数据。
    seed(fixture, second_round=args.prior_report is not None)
    # 设置后续运行要使用的固定文本，保存为`schema`。
    schema = ("inquiry(tenant,id); supplier(tenant,id,name); "
              "quotes(tenant,quote_id,supplier_id,revision,amount)")
    # 按 `FACTS + '\n表结构：' + schema` 计算，保存为`fixed`。
    fixed = FACTS + "\n表结构：" + schema
    # 按 `output / 'baseline'` 计算，保存为`base`。
    base = output / "baseline"
    # 创建本轮所需目录。
    base.mkdir()
    # 按指定编码写出文本。
    (base / "prompt.md").write_text(PROMPT + "\n\n" + fixed, encoding="utf-8")
    # 调用 `load_harness` 处理本步数据，保存为`baseline`。
    baseline = load_harness(base)

    # 初始化为未设置，保存为`prior`。
    prior = None
    # 检查 `args.prior_report is not None`，满足该条件才走这个分支。
    if args.prior_report is not None:
        # 将 JSON 文本解析成对象，保存为`prior`。
        prior = json.loads(args.prior_report.read_text(encoding="utf-8"))
        # Round-one evaluation has already been inspected, so it is development evidence here.
        development = prior["development"] + prior["baseline"] + prior["revised"]
    # 检查 `args.replay is None`，满足该条件才走这个分支。
    elif args.replay is None:
        # 调用 `run` 处理本步数据，保存为`development`。
        development = run(model, baseline, fixture, DEV)
    else:
        # 调用 `args.replay.with_name` 处理本步数据，保存为`evidence_file`。
        evidence_file = args.replay.with_name("development.json")
        # 将 JSON 文本解析成对象，保存为`development`。
        development = json.loads(evidence_file.read_text(encoding="utf-8"))
    # 按指定编码写出文本。
    (output / "development.json").write_text(
        json.dumps(development, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    # 收集符合筛选条件的各项，保存为`failures`。
    failures = [row for row in development if not row["correct"]]
    # 检查 `not failures and args.replay is None`，满足该条件才走这个分支。
    if not failures and args.replay is None:
        # 抛出 `SystemExit('No development failure observed. No candidate was generated.')`，阻止无效输入继续进入后续流程。
        raise SystemExit("No development failure observed. No candidate was generated.")
    # 设置后续运行要使用的固定文本，保存为`instruction`。
    instruction = (
        "你是 Evolution Agent。根据真实失败轨迹设计一项可泛化的 Runtime 行为改进。"
        "只返回 JSON 对象，字段 kind 为 prompt 或 skill，字段 text 为要追加的中文行为文本。"
        "skill 文本第一行是标题，第二行是用途描述。保持固定业务口径。"
        "不得写入题号、测试答案、固定数据值或可执行程序。"
    )
    # 汇集成列表，保存为`evidence`。
    evidence = []
    # 逐项遍历`failures`，当前项绑定到 `row`。
    for row in failures:
        # 按记录的标识重建索引，保存为`item`。
        item = {key: row[key] for key in ("question", "expected", "answer")}
        # 汇集成列表，保存为`queries`。
        queries = []
        # 逐项遍历`row['messages']`，当前项绑定到 `message`。
        for message in row["messages"]:
            # 逐项遍历`message.get('tool_calls', [])`，当前项绑定到 `call`。
            for call in message.get("tool_calls", []):
                # 检查 `call['name'] == 'query'`，满足该条件才走这个分支。
                if call["name"] == "query":
                    # 将本项记入有序记录。
                    queries.append({"sql": call["args"].get("sql")})
            # 检查 `message.get('name') == 'query' and message['type'] == 'tool' and queries`，满足该条件才走这个分支。
            if message.get("name") == "query" and message["type"] == "tool" and queries:
                # 从 `message` 提取 `'content'` 对应的数据，保存为`queries[-1]['result']`。
                queries[-1]["result"] = message["content"]
        # 引用现有的 `queries`，保存为`item['queries']`。
        item["queries"] = queries
        # 将本项记入有序记录。
        evidence.append(item)
    # 检查 `prior is not None`，满足该条件才走这个分支。
    if prior is not None:
        # 设置后续运行要使用的固定文本，更新`instruction`。
        instruction += (
            "区分查询错误、数据口径错误及答案格式错误。"
            "既有候选未提高严格准确率。选择能直接解决反复出现的失败的行为，"
            "并说明 Runtime 在何时如何执行。不要只是重复固定业务口径。"
        )
        # 组织 `first_round_candidate`、`original_development_failures`、`prior_comparison_failures` 字段，保存为`evidence`。
        evidence = {
            "first_round_candidate": prior["candidate"],
            "original_development_failures": evidence[:len(prior["development"])],
            "prior_comparison_failures": evidence[len(prior["development"]):],
        }
    # 调用 `CASE_ID.sub` 处理本步数据，保存为`evidence`。
    evidence = CASE_ID.sub("<询价单编号>", json.dumps(evidence, ensure_ascii=False))
    # 根据 `args.replay is None` 选择本步使用的值，保存为`proposal`。
    proposal = evolution_model.invoke([
        ("system", instruction), ("user", f"{PROMPT}\n{fixed}\n开发失败：{evidence}"),
    ]) if args.replay is None else None
    # 根据 `proposal is None` 选择本步使用的值，保存为`raw`。
    raw = args.replay.read_text(encoding="utf-8") if proposal is None else proposal.content
    # 按指定编码写出文本。
    (output / "candidate-raw.json").write_text(raw, encoding="utf-8")
    # 将 JSON 文本解析成对象，保存为尚未获准的候选。
    candidate = json.loads(raw)
    # 检查 `candidate['kind'] not in {'prompt', 'skill'} or not isinstance(candidate['text'], str)`，满足该条件才走这个分支。
    if candidate["kind"] not in {"prompt", "skill"} or not isinstance(candidate["text"], str):
        # 抛出 `ValueError('Expected a Prompt or Skill text candidate')`，阻止无效输入继续进入后续流程。
        raise ValueError("Expected a Prompt or Skill text candidate")
    # 调用 `candidate['text'].strip` 处理本步数据，保存为供输出、解析或归档的文本。
    text = candidate["text"].strip()
    # 检查 `CASE_ID.search(text)`，满足该条件才走这个分支。
    if CASE_ID.search(text):
        # 抛出 `ValueError('Candidate contains a fixture-specific inquiry ID')`，阻止无效输入继续进入后续流程。
        raise ValueError("Candidate contains a fixture-specific inquiry ID")
    # 检查 `not text or len(text) > 5000`，满足该条件才走这个分支。
    if not text or len(text) > 5000:
        # 抛出 `ValueError('Candidate text exceeds the supported size or is empty')`，阻止无效输入继续进入后续流程。
        raise ValueError("Candidate text exceeds the supported size or is empty")
    # 按 `output / 'candidate'` 计算，保存为`folder`。
    folder = output / "candidate"
    # 创建本轮所需目录。
    folder.mkdir()
    # 引用现有的 `PROMPT`，保存为准备交给模型的提示词。
    prompt = PROMPT
    # 检查 `candidate['kind'] == 'prompt'`，满足该条件才走这个分支。
    if candidate["kind"] == "prompt":
        # 按 `'\n\n' + text` 计算，更新准备交给模型的提示词。
        prompt += "\n\n" + text
    else:
        # 按 `folder / 'skills' / 'procurement' / 'SKILL.md'` 计算，保存为`skill`。
        skill = folder / "skills" / "procurement" / "SKILL.md"
        # 创建本轮所需目录。
        skill.parent.mkdir(parents=True)
        # 按指定编码写出文本。
        skill.write_text(text, encoding="utf-8")
    # 按指定编码写出文本。
    (folder / "prompt.md").write_text(prompt + "\n\n" + fixed, encoding="utf-8")
    # 调用 `load_harness` 处理本步数据，保存为`revised`。
    revised = load_harness(folder)
    # 将这一步的状态输出到终端。
    print(f"Candidate {candidate['kind']}: {text}", flush=True)
    # 根据 `prior is not None` 选择本步使用的值，保存为`tasks`。
    tasks = NEXT_HOLDOUT if prior is not None else HOLDOUT
    # 组织 `prior_report`、`provider`、`model`、`seed`、`fixture_sha256` 等字段，保存为`report`。
    report = {
        "prior_report": str(args.prior_report) if args.prior_report else None,
        "provider": args.provider, "model": model_name,
        "seed": 42 if args.provider == "ollama" else None, "fixture_sha256": hashlib.sha256(fixture.read_bytes()).hexdigest(),
        "baseline_version": baseline.version, "candidate_version": revised.version,
        "candidate": candidate, "development": development,
        "baseline": run(model, baseline, fixture, tasks),
        "revised": run(model, revised, fixture, tasks),
    }
    # 按指定编码写出文本。
    (output / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2),
                                      encoding="utf-8")


# 仅直接运行脚本时执行入口；模块被导入时不启动。
if __name__ == "__main__":
    # 调用 `main` 处理本步数据。
    main()
