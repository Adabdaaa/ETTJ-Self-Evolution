# 提供 SQLite 持久化的 LangGraph 检查点，用于恢复对话状态。
"""记忆层：LangGraph 的 SQLite checkpointer，按 thread_id 保存对话状态。"""

from __future__ import annotations

import sqlite3

from langgraph.checkpoint.sqlite import SqliteSaver

from ..config import settings


# 取得保存和恢复对话状态的检查点对象。
def get_checkpointer() -> SqliteSaver:
    # 保留原文档字符串；它也可能被工具接口用作模型可见说明。
    """返回基于本地 SQLite 的 checkpointer，库文件路径来自 CHECKPOINT_DB。"""
    # 引用现有的 `settings.checkpoint_path`，保存为本次读取或写入的路径。
    path = settings.checkpoint_path
    # 创建本轮所需目录。
    path.parent.mkdir(parents=True, exist_ok=True)
    # 调用 `sqlite3.connect` 处理本步数据，保存为本次数据库连接。
    conn = sqlite3.connect(str(path), check_same_thread=False)
    # 调用 `SqliteSaver` 处理本步数据，将结果交回调用方。
    return SqliteSaver(conn)


# 封装 `thread_config` 对应的职责；输入为 区分会话状态的线程标识。
def thread_config(thread_id: str) -> dict:
    # 保留原文档字符串；它也可能被工具接口用作模型可见说明。
    """多轮对话用的 config，传给 agent.invoke(..., config=...)。"""
    # 组织 `configurable` 字段，将结果交回调用方。
    return {"configurable": {"thread_id": thread_id}}
