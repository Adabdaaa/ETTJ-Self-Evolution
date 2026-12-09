# 读取已有检查点并导出对话记录，便于离线查看。
"""把某个会话的对话导出成 Markdown 文件（只在代码端做，界面上不加按钮）。

用法：
    python scripts/try_export.py                  # 列出所有会话（编号 + 消息数 + 最后时间）
    python scripts/try_export.py f1b19644         # 把这一个会话导出到 docs\会话记录\f1b19644.md
    python scripts/try_export.py f1b19644 -f      # 连工具调用和查询结果一起导出（默认只导问答文字）
"""

import sqlite3
import sys
from datetime import datetime
from pathlib import Path

# 让脚本能 import 到项目里的 ettj 包
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ettj.config import settings  # 用来拿到 checkpoint 数据库的路径
from ettj.memory.checkpointer import get_checkpointer, thread_config  # 读回历史消息

OUT_DIR = Path(__file__).resolve().parents[1] / "docs" / "会话记录"  # 导出文件放这里

# 组织 `human`、`ai`、`tool`、`system` 字段，保存为`ROLE_NAMES`。
ROLE_NAMES = {"human": "你", "ai": "助手", "tool": "工具结果", "system": "系统提示词"}


# 封装 `list_sessions` 对应的职责。
def list_sessions() -> None:
    # 保留原文档字符串；它也可能被工具接口用作模型可见说明。
    """列出所有会话：按最后更新时间倒序，并显示对话的第一句话，方便认出是哪一个。"""
    # 引用现有的 `settings.checkpoint_path`，保存为本次读取或写入的路径。
    path = settings.checkpoint_path
    # 检查 `not path.exists()`，满足该条件才走这个分支。
    if not path.exists():
        # 将这一步的状态输出到终端。
        print("还没有任何会话记录:", path)
        # 结束当前调用，不再执行后续分支。
        return

    # 先从 sqlite 里按 thread_id 分组，拿到每个会话有多少条 checkpoint 记录
    conn = sqlite3.connect(str(path))
    # 调用 `conn.execute('SELECT thread_id, COUNT(*) FROM checkpoints GROUP BY thread_id').fetchall` 处理本步数据，保存为本次查询或评估返回的记录。
    rows = conn.execute(
        "SELECT thread_id, COUNT(*) FROM checkpoints GROUP BY thread_id"
    ).fetchall()
    # 调用 `conn.close` 处理本步数据。
    conn.close()

    # 再用 checkpointer 读回每个会话的最后状态，拿时间和第一句问话
    checkpointer = get_checkpointer()
    # 汇集成列表，保存为`sessions`。
    sessions = []
    # 逐项遍历本次查询或评估返回的记录，当前项绑定到 `(thread_id, count)`。
    for thread_id, count in rows:
        # 按 `checkpointer.get(thread_config(thread_id)) or {}` 计算，保存为`saved`。
        saved = checkpointer.get(thread_config(thread_id)) or {}
        # 按键读取数据，缺失时采用默认值，保存为传给模型或从检查点读出的消息。
        messages = saved.get("channel_values", {}).get("messages", [])
        # 调用 `next` 处理本步数据，保存为`first_ask`。
        first_ask = next(
            (message_text(m) for m in messages if getattr(m, "type", "") == "human"), ""
        )
        # 将本项记入有序记录。
        sessions.append(
            {
                "thread_id": thread_id,
                "count": count,
                "msg": len(messages),
                "ts": str(saved.get("ts", "")),  # 形如 2026-11-20T03:46:01.857814+00:00
                "first": first_ask.replace("\n", " ")[:34],
            }
        )

    sessions.sort(key=lambda s: s["ts"], reverse=True)  # 最近的排最前

    # 将这一步的状态输出到终端。
    print(f"checkpoint 文件: {path}")
    # 将这一步的状态输出到终端。
    print(f"共 {len(sessions)} 个会话（按最后更新时间倒序）：\n")
    # 将这一步的状态输出到终端。
    print("时间(UTC)            会话        消息数  对话开头")
    # 逐项遍历`sessions`，当前项绑定到 `s`。
    for s in sessions:
        ts = s["ts"][:16].replace("T", " ")  # 只留到分钟
        print(f"{ts:20s} {s['thread_id']:10s} {s['msg']:>4}   {s['first']}")
    # 将这一步的状态输出到终端。
    print("\n导出某一个：python scripts/try_export.py <会话编号>")


# 封装 `message_text` 对应的职责；输入为 `msg`。
def message_text(msg) -> str:
    # 保留原文档字符串；它也可能被工具接口用作模型可见说明。
    """取出一条消息里的文字内容（不同消息类型的存放位置不一样）。"""
    # 调用 `getattr` 处理本步数据，保存为供输出、解析或归档的文本。
    text = getattr(msg, "text", None)
    # 检查 `isinstance(text, str) and text.strip()`，满足该条件才走这个分支。
    if isinstance(text, str) and text.strip():
        # 引用现有的 供输出、解析或归档的文本，将结果交回调用方。
        return text
    # 调用 `getattr` 处理本步数据，保存为`content`。
    content = getattr(msg, "content", "")
    # 根据 `isinstance(content, str)` 选择本步使用的值，将结果交回调用方。
    return content if isinstance(content, str) else str(content)


# 封装 `export` 对应的职责；输入为 区分会话状态的线程标识、`with_tools`。
def export(thread_id: str, with_tools: bool) -> None:
    # 保留原文档字符串；它也可能被工具接口用作模型可见说明。
    """从 checkpointer 里读回这个会话的全部消息，写成 markdown。"""
    # 调用 `get_checkpointer` 处理本步数据，保存为保存和恢复对话状态的检查点对象。
    checkpointer = get_checkpointer()
    saved = checkpointer.get(thread_config(thread_id))  # 拿到该会话最后存下的状态
    messages = (saved or {}).get("channel_values", {}).get("messages", [])

    # 检查 `not messages`，满足该条件才走这个分支。
    if not messages:
        # 将这一步的状态输出到终端。
        print(f"会话 {thread_id} 里没有消息，编号对吗？先用不带参数的方式看一下列表")
        # 结束当前调用，不再执行后续分支。
        return

    # 汇集成列表，保存为`lines`。
    lines = [
        f"# 会话 {thread_id}",
        "",
        f"- 导出时间：{datetime.now():%Y-%m-%d %H:%M:%S}",
        f"- 消息条数：{len(messages)}",
        f"- 数据来源：{settings.checkpoint_path}",
        "",
        "---",
        "",
    ]

    # 逐项遍历传给模型或从检查点读出的消息，当前项绑定到 `msg`。
    for msg in messages:
        # 调用 `getattr` 处理本步数据，保存为`kind`。
        kind = getattr(msg, "type", "")
        # 检查 `kind == 'system'`，满足该条件才走这个分支。
        if kind == "system":
            continue  # 提示词太长，不导出

        # 检查 `kind == 'tool' and (not with_tools)`，满足该条件才走这个分支。
        if kind == "tool" and not with_tools:
            continue  # 默认不导工具返回的原始数据

        # AI 消息如果调用了工具，额外标一行调了什么（只标名字，不贴整段 SQL，除非 -f）
        calls = getattr(msg, "tool_calls", None) or []
        # 检查 `calls and (with_tools or kind == 'ai')`，满足该条件才走这个分支。
        if calls and (with_tools or kind == "ai"):
            # 逐项遍历已发出的模型调用数，当前项绑定到 `call`。
            for call in calls:
                # 按键读取数据，缺失时采用默认值，保存为`sql`。
                sql = (call.get("args") or {}).get("sql")
                # 按 `f"`{call.get('name')}`" + (f' → `{sql[:120]}`' if sql and with_tools else '')` 计算，保存为`label`。
                label = f"`{call.get('name')}`" + (f" → `{sql[:120]}`" if sql and with_tools else "")
                # 将本项记入有序记录。
                lines.append(f"> 调用 {label}")
            # 将本项记入有序记录。
            lines.append("")

        # 调用 `message_text(msg).strip` 处理本步数据，保存为供输出、解析或归档的文本。
        text = message_text(msg).strip()
        # 检查 `text`，满足该条件才走这个分支。
        if text:
            # 将本项记入有序记录。
            lines.append(f"**{ROLE_NAMES.get(kind, kind)}**：{text}")
            # 将本项记入有序记录。
            lines.append("")

    # 创建本轮所需目录。
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    # 按 `OUT_DIR / f'{thread_id}.md'` 计算，保存为`out_file`。
    out_file = OUT_DIR / f"{thread_id}.md"
    # 按指定编码写出文本。
    out_file.write_text("\n".join(lines), encoding="utf-8")
    # 将这一步的状态输出到终端。
    print(f"已导出 {len(messages)} 条消息 -> {out_file}")


# 脚本入口：集中读取参数、执行操作并给出运行结果。
def main() -> None:
    # 从 `sys.argv` 提取 `1:` 对应的数据，保存为`raw`。
    raw = sys.argv[1:]
    with_tools = "-f" in raw  # 是否连工具调用与查询结果一起导出
    args = [a for a in raw if a != "-f"]

    # 检查 `not args`，满足该条件才走这个分支。
    if not args:
        # 调用 `list_sessions` 处理本步数据。
        list_sessions()
        # 结束当前调用，不再执行后续分支。
        return

    # 调用 `export` 处理本步数据。
    export(args[0], with_tools)


# 仅直接运行脚本时执行入口；模块被导入时不启动。
if __name__ == "__main__":
    # 把可能失败的操作放入显式异常处理范围。
    try:
        # 调用 `main` 处理本步数据。
        main()
    # 捕获 `Exception`，进入本地错误处理。
    except Exception as exc:
        # 出错只打一行，不甩整屏 traceback
        print("出错:", str(exc)[:300])
