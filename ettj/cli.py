# 命令行入口：选择运行方式，并把用户输入交给同一套查询 Agent。
"""命令行入口：python -m ettj.cli {check,ask,chat}"""

from __future__ import annotations

import argparse
import logging
import sys
import uuid
from pathlib import Path

from rich.console import Console
from rich.markdown import Markdown

from .agents.sql_agent import build_sql_agent
from .config import settings
from .memory.checkpointer import get_checkpointer, thread_config
from .models import get_model
from .observability.tracing import setup_tracing
from .tools.sql import get_engine, list_tables, refresh_schema_cache

# 调用 `Console` 处理本步数据，保存为`console`。
console = Console()


# 封装 `setup_logging` 对应的职责。
def setup_logging() -> None:
    # 调用 `settings.resolve` 处理本步数据，保存为`log_dir`。
    log_dir = settings.resolve(settings.log_dir)
    # 创建本轮所需目录。
    log_dir.mkdir(parents=True, exist_ok=True)
    # 调用 `logging.FileHandler` 处理本步数据，保存为`file_handler`。
    file_handler = logging.FileHandler(log_dir / "ettj.log", encoding="utf-8")
    # 调用 `file_handler.setLevel` 处理本步数据。
    file_handler.setLevel(logging.INFO)
    # 调用 `logging.StreamHandler` 处理本步数据，保存为`console_handler`。
    console_handler = logging.StreamHandler(sys.stderr)
    # 调用 `console_handler.setLevel` 处理本步数据。
    console_handler.setLevel(getattr(logging, "WARNING", logging.WARNING))
    # 调用 `logging.basicConfig` 处理本步数据。
    logging.basicConfig(
        level=getattr(logging, settings.log_level, logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s | %(message)s",
        handlers=[file_handler, console_handler],
        force=True,
    )


# 封装 `_last_ai_text` 对应的职责；输入为 传给模型或从检查点读出的消息。
def _last_ai_text(messages: list) -> str:
    # 逐项遍历`reversed(messages)`，当前项绑定到 `message`。
    for message in reversed(messages):
        # 检查 `getattr(message, 'type', '') != 'ai'`，满足该条件才走这个分支。
        if getattr(message, "type", "") != "ai":
            # 跳过当前项，继续循环处理下一项。
            continue
        # 调用 `getattr` 处理本步数据，保存为供输出、解析或归档的文本。
        text = getattr(message, "text", None)
        # 检查 `isinstance(text, str) and text.strip()`，满足该条件才走这个分支。
        if isinstance(text, str) and text.strip():
            # 调用 `text.strip` 处理本步数据，将结果交回调用方。
            return text.strip()
        # 调用 `getattr` 处理本步数据，保存为`content`。
        content = getattr(message, "content", "")
        # 根据 `isinstance(content, str)` 选择本步使用的值，将结果交回调用方。
        return content if isinstance(content, str) else str(content)
    # 设为初始值 `''`，将结果交回调用方。
    return ""


# 封装 `_print_trace` 对应的职责；输入为 传给模型或从检查点读出的消息。
def _print_trace(messages: list) -> None:
    # 逐项遍历传给模型或从检查点读出的消息，当前项绑定到 `message`。
    for message in messages:
        # 逐项遍历`getattr(message, 'tool_calls', None) or []`，当前项绑定到 `call`。
        for call in getattr(message, "tool_calls", None) or []:
            # 将这一步的状态输出到终端。
            console.print(f"  [dim]-> {call.get('name')}({call.get('args')})[/dim]")
        # 检查 `getattr(message, 'type', '') == 'tool'`，满足该条件才走这个分支。
        if getattr(message, "type", "") == "tool":
            # 从 `str(getattr(message, 'content', ''))` 提取 `:300` 对应的数据，保存为`preview`。
            preview = str(getattr(message, "content", ""))[:300]
            # 将这一步的状态输出到终端。
            console.print(f"  [dim]<- {preview}[/dim]")


# --------------------------------------------------------------- 子命令
def cmd_check() -> int:
    # 将这一步的状态输出到终端。
    console.print(f"模型: [cyan]{settings.model}[/cyan]")
    # 将这一步的状态输出到终端。
    console.print(f"数据库: [cyan]{settings.mask_mysql()}[/cyan]")
    # 将这一步的状态输出到终端。
    console.print(f"只读模式: [cyan]{settings.sql_read_only}[/cyan]")

    # 调用 `settings.missing_required` 处理本步数据，保存为`missing`。
    missing = settings.missing_required()
    # 检查 `missing`，满足该条件才走这个分支。
    if missing:
        # 将这一步的状态输出到终端。
        console.print(f"[red]缺少必填项: {', '.join(missing)}[/red]")
        # 设为初始值 `1`，将结果交回调用方。
        return 1

    # 用上下文管理器管理 `get_engine().connect()` 的生命周期。
    with get_engine().connect() as conn:
        # 调用 `conn.exec_driver_sql('SELECT VERSION()').scalar` 处理本步数据，保存为当前 Harness 版本。
        version = conn.exec_driver_sql("SELECT VERSION()").scalar()
        # 调用 `conn.exec_driver_sql('SELECT DATABASE()').scalar` 处理本步数据，保存为`database`。
        database = conn.exec_driver_sql("SELECT DATABASE()").scalar()
    # 调用 `list_tables` 处理本步数据，保存为`tables`。
    tables = list_tables()
    # 将这一步的状态输出到终端。
    console.print(f"连接成功 | MySQL {version} | 当前库 {database} | 表 {len(tables)} 张")
    # 检查 `tables`，满足该条件才走这个分支。
    if tables:
        # 将这一步的状态输出到终端。
        console.print("表名: " + ", ".join(tables[:30]) + ("..." if len(tables) > 30 else ""))
    # 设为初始值 `0`，将结果交回调用方。
    return 0


# 封装 `_invoke` 对应的职责；输入为 `agent`、`question`、区分会话状态的线程标识、`verbose`。
def _invoke(agent, question: str, thread_id: str | None, verbose: bool) -> None:
    # 根据 `thread_id` 选择本步使用的值，保存为当前生效的配置。
    config = thread_config(thread_id) if thread_id else None
    # 组织 `messages` 字段，保存为运行时传给候选工具的 JSON 数据。
    payload = {"messages": [{"role": "user", "content": question}]}
    # 根据 `config` 选择本步使用的值，保存为返回给调用方的结果。
    result = agent.invoke(payload, config=config) if config else agent.invoke(payload)
    # 从 `result` 提取 `'messages'` 对应的数据，保存为传给模型或从检查点读出的消息。
    messages = result["messages"]
    # 检查 `verbose`，满足该条件才走这个分支。
    if verbose:
        # 调用 `_print_trace` 处理本步数据。
        _print_trace(messages)
    # 将这一步的状态输出到终端。
    console.print(Markdown(_last_ai_text(messages)))


# 封装 `cmd_ask` 对应的职责；输入为 `question`、`model_id`、`verbose`。
def cmd_ask(question: str, model_id: str | None, verbose: bool) -> int:
    # 调用 `build_sql_agent` 处理本步数据，保存为`agent`。
    agent = build_sql_agent(model=get_model(model_id) if model_id else None)
    # 调用 `_invoke` 处理本步数据。
    _invoke(agent, question, None, verbose)
    # 设为初始值 `0`，将结果交回调用方。
    return 0


# 封装 `cmd_chat` 对应的职责；输入为 `model_id`、`verbose`。
def cmd_chat(model_id: str | None, verbose: bool) -> int:
    # 调用 `get_checkpointer` 处理本步数据，保存为保存和恢复对话状态的检查点对象。
    checkpointer = get_checkpointer()
    # 调用 `build_sql_agent` 处理本步数据，保存为`agent`。
    agent = build_sql_agent(
        model=get_model(model_id) if model_id else None,
        checkpointer=checkpointer,
    )
    # 从 `uuid.uuid4().hex` 提取 `:12` 对应的数据，保存为区分会话状态的线程标识。
    thread_id = uuid.uuid4().hex[:12]
    # 将这一步的状态输出到终端。
    console.print(f"会话 ID: [cyan]{thread_id}[/cyan]（/new 开新会话，/exit 退出）")
    # 将这一步的状态输出到终端。
    console.print("命令: /tables 列表  /refresh 清表结构缓存  /new 新会话  /exit 退出")

    # 只要 `True` 成立就继续执行本循环。
    while True:
        # 把可能失败的操作放入显式异常处理范围。
        try:
            # 调用 `console.input('\n[bold]> [/bold]').strip` 处理本步数据，保存为`question`。
            question = console.input("\n[bold]> [/bold]").strip()
        # 捕获 `(EOFError, KeyboardInterrupt)`，进入本地错误处理。
        except (EOFError, KeyboardInterrupt):
            # 将这一步的状态输出到终端。
            console.print("\n再见")
            # 设为初始值 `0`，将结果交回调用方。
            return 0
        # 检查 `not question`，满足该条件才走这个分支。
        if not question:
            # 跳过当前项，继续循环处理下一项。
            continue
        # 检查 `question in ('/exit', '/quit')`，满足该条件才走这个分支。
        if question in ("/exit", "/quit"):
            # 设为初始值 `0`，将结果交回调用方。
            return 0
        # 检查 `question == '/tables'`，满足该条件才走这个分支。
        if question == "/tables":
            # 将这一步的状态输出到终端。
            console.print(", ".join(list_tables()))
            # 跳过当前项，继续循环处理下一项。
            continue
        # 检查 `question == '/refresh'`，满足该条件才走这个分支。
        if question == "/refresh":
            # 调用 `refresh_schema_cache` 处理本步数据。
            refresh_schema_cache()
            # 将这一步的状态输出到终端。
            console.print("表结构缓存已清空")
            # 跳过当前项，继续循环处理下一项。
            continue
        # 检查 `question == '/new'`，满足该条件才走这个分支。
        if question == "/new":
            # 从 `uuid.uuid4().hex` 提取 `:12` 对应的数据，保存为区分会话状态的线程标识。
            thread_id = uuid.uuid4().hex[:12]
            # 将这一步的状态输出到终端。
            console.print(f"新会话: [cyan]{thread_id}[/cyan]")
            # 跳过当前项，继续循环处理下一项。
            continue
        # 把可能失败的操作放入显式异常处理范围。
        try:
            # 调用 `_invoke` 处理本步数据。
            _invoke(agent, question, thread_id, verbose)
        except Exception as exc:  # 交互模式下不退出
            console.print(f"[red]执行出错: {exc}[/red]")


# 脚本入口：集中读取参数、执行操作并给出运行结果。
def main(argv: list[str] | None = None) -> int:
    # 调用 `argparse.ArgumentParser` 处理本步数据，保存为命令行参数解析器。
    parser = argparse.ArgumentParser(prog="ettj", description="ETTJ 只读 SQL 问答 Agent")
    # 配置命令行选项 `'--model'`。
    parser.add_argument("--model", help="覆盖 .env 的 MODEL，如 openai:gpt-6.1-sol")
    # 配置命令行选项 `'-v'`。
    parser.add_argument("-v", "--verbose", action="store_true", help="打印工具调用过程")
    # 调用 `parser.add_subparsers` 处理本步数据，保存为`sub`。
    sub = parser.add_subparsers(dest="command")

    # 调用 `sub.add_parser` 处理本步数据。
    sub.add_parser("check", help="检查配置与数据库连通")
    # 调用 `sub.add_parser` 处理本步数据，保存为`ask_parser`。
    ask_parser = sub.add_parser("ask", help="问一个问题后退出")
    # 配置命令行选项 `'question'`。
    ask_parser.add_argument("question")
    # 调用 `sub.add_parser` 处理本步数据。
    sub.add_parser("chat", help="多轮交互（带对话记忆）")

    # 解析并校验用户给出的命令行参数，保存为命令行解析得到的参数。
    args = parser.parse_args(argv)
    # 调用 `setup_logging` 处理本步数据。
    setup_logging()
    # 调用 `setup_tracing` 处理本步数据。
    setup_tracing()

    # 检查 `args.command == 'check'`，满足该条件才走这个分支。
    if args.command == "check":
        # 调用 `cmd_check` 处理本步数据，将结果交回调用方。
        return cmd_check()
    # 检查 `args.command == 'ask'`，满足该条件才走这个分支。
    if args.command == "ask":
        # 调用 `cmd_ask` 处理本步数据，将结果交回调用方。
        return cmd_ask(args.question, args.model, args.verbose)
    # 检查 `args.command == 'chat'`，满足该条件才走这个分支。
    if args.command == "chat":
        # 调用 `cmd_chat` 处理本步数据，将结果交回调用方。
        return cmd_chat(args.model, args.verbose)

    # 调用 `parser.print_help` 处理本步数据。
    parser.print_help()
    # 设为初始值 `0`，将结果交回调用方。
    return 0


# 仅直接运行脚本时执行入口；模块被导入时不启动。
if __name__ == "__main__":
    # 抛出 `SystemExit(main())`，阻止无效输入继续进入后续流程。
    raise SystemExit(main())
