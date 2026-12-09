# 在终端直接体验查询 Agent，支持单轮、交互和调试输出。
"""自己测试问题：看火山模型写了什么 SQL、查到什么数据、最后怎么回答。

用法：
    python scripts/try_ask.py "物料 AAHC3901-0018 历史最低价"       # 问一条，只打印回答
    python scripts/try_ask.py -v "..."                             # 加 -v 才打印 SQL 和中间数据
    python scripts/try_ask.py                                      # 进入多轮模式，可以接着追问
    python scripts/try_ask.py -e "..."                             # 出错时打印完整 traceback

多轮模式里：
- 同一个会话内可以直接追问（"那只看租户 000001 呢"），模型记得上一轮问的是什么
- 输入 /new 开一个新会话（旧上下文丢弃），输入 exit 退出
"""

import sys
import uuid
from pathlib import Path

# 让脚本能 import 到 ettj 包
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ettj.agents.sql_agent import build_sql_agent  # 建 Agent：模型 + 工具 + 提示词
from ettj.config import settings  # 读 .env 的配置，用来确认连的是哪个模型/库
from ettj.memory.checkpointer import get_checkpointer, thread_config  # 多轮对话的记忆


# 封装 `show` 对应的职责；输入为 `question`、`agent`、`verbose`、当前生效的配置。
def show(question: str, agent, verbose: bool, config: dict | None = None) -> None:
    # 保留原文档字符串；它也可能被工具接口用作模型可见说明。
    """跑一个问题。config 里带 thread_id 时，Agent 会自动带上这个会话的历史。"""
    # 组织 `messages` 字段，保存为运行时传给候选工具的 JSON 数据。
    payload = {"messages": [{"role": "user", "content": question}]}
    # 有 config 就走"记住上下文"的路径，没有就是一次性问答
    result = agent.invoke(payload, config=config) if config else agent.invoke(payload)

    # 检查 `verbose`，满足该条件才走这个分支。
    if verbose:
        # 只有加了 -v 才打印中间过程：模型调了什么工具、写了什么 SQL、数据库回了什么
        for msg in result["messages"]:
            # 逐项遍历`getattr(msg, 'tool_calls', None) or []`，当前项绑定到 `call`。
            for call in getattr(msg, "tool_calls", None) or []:
                # 检查 `call.get('name') == 'mysql_run_query'`，满足该条件才走这个分支。
                if call.get("name") == "mysql_run_query":
                    # 将这一步的状态输出到终端。
                    print("\nSQL  ->", call["args"].get("sql"))
                else:
                    # 将这一步的状态输出到终端。
                    print("\n工具 ->", call.get("name"), call.get("args"))
            # 检查 `getattr(msg, 'type', '') == 'tool'`，满足该条件才走这个分支。
            if getattr(msg, "type", "") == "tool":
                # 将这一步的状态输出到终端。
                print("数据 <-", str(msg.content).replace("\n", " ")[:600])

    # 最终回答：倒序找最后一条有文字的 AI 消息
    for msg in reversed(result["messages"]):
        # 检查 `getattr(msg, 'type', '') == 'ai' and getattr(msg, 'text', '').strip()`，满足该条件才走这个分支。
        if getattr(msg, "type", "") == "ai" and getattr(msg, "text", "").strip():
            # 将这一步的状态输出到终端。
            print("\n回答:", msg.text)
            # 结束当前调用，不再执行后续分支。
            return


# 脚本入口：集中读取参数、执行操作并给出运行结果。
def main() -> None:
    # 先把开关参数摘出来，剩下的词才是问题本身
    raw = sys.argv[1:]
    verbose = "-v" in raw or "--verbose" in raw  # 打印 SQL / 数据
    show_stack = "-e" in raw  # 出错时打印完整调用栈
    question = " ".join(a for a in raw if a not in ("-v", "--verbose", "-e"))

    # 将这一步的状态输出到终端。
    print("模型:", settings.model)
    # 将这一步的状态输出到终端。
    print("数据库:", settings.mask_mysql())

    # 带 checkpointer 建 Agent：它负责把每轮消息存进 SQLite，key 就是 thread_id
    agent = build_sql_agent(checkpointer=get_checkpointer())
    thread_id = uuid.uuid4().hex[:8]  # 一个 thread_id = 一段独立对话
    print("会话:", thread_id, "（输入 /new 换新会话，exit 退出）")

    # 把可能失败的操作放入显式异常处理范围。
    try:
        # 命令行直接带问题：问一次就结束
        if question:
            # 调用 `show` 处理本步数据。
            show(question, agent, verbose, thread_config(thread_id))
            # 结束当前调用，不再执行后续分支。
            return

        # 不带问题：进循环，一行一问，可以接着追问
        while True:
            # 把可能失败的操作放入显式异常处理范围。
            try:
                # 调用 `input('\n问题> ').strip` 处理本步数据，保存为`q`。
                q = input("\n问题> ").strip()
            # 捕获 `(EOFError, KeyboardInterrupt)`，进入本地错误处理。
            except (EOFError, KeyboardInterrupt):
                # 将这一步的状态输出到终端。
                print("\n再见")
                # 结束当前调用，不再执行后续分支。
                return
            # 检查 `not q or q in ('exit', 'quit')`，满足该条件才走这个分支。
            if not q or q in ("exit", "quit"):
                # 结束当前调用，不再执行后续分支。
                return
            # 检查 `q == '/new'`，满足该条件才走这个分支。
            if q == "/new":
                # 从 `uuid.uuid4().hex` 提取 `:8` 对应的数据，保存为区分会话状态的线程标识。
                thread_id = uuid.uuid4().hex[:8]
                # 将这一步的状态输出到终端。
                print("新会话:", thread_id, "（之前的上下文不会再带上）")
                # 跳过当前项，继续循环处理下一项。
                continue
            # 调用 `show` 处理本步数据。
            show(q, agent, verbose, thread_config(thread_id))
    # 捕获 `Exception`，进入本地错误处理。
    except Exception as exc:
        # 默认只打一行错误；想看完整调用栈就加 -e 重跑
        print("\n出错:", str(exc)[:300])
        # 检查 `show_stack`，满足该条件才走这个分支。
        if show_stack:
            # 重新抛出异常，交给外层处理。
            raise


# 仅直接运行脚本时执行入口；模块被导入时不启动。
if __name__ == "__main__":
    # 调用 `main` 处理本步数据。
    main()
