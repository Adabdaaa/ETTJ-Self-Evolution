# 提供最小的图编排入口，接入执行查询的 Agent。
"""编排层：用 LangGraph 把 agent 包成一张图，后续加节点（校验、人工确认、汇总）都在这层。"""

from __future__ import annotations

from langgraph.graph import END, START, MessagesState, StateGraph

from ..agents.sql_agent import build_sql_agent


# 组装`sql_graph`；输入为 保存和恢复对话状态的检查点对象。
def build_sql_graph(checkpointer=None):
    # 保留原文档字符串；它也可能被工具接口用作模型可见说明。
    """单节点图：把 SQL agent 作为节点接进 LangGraph 运行时。

    节点只把本轮新增的消息写回 state，避免历史被重复追加。
    """
    # 调用 `build_sql_agent` 处理本步数据，保存为`agent`。
    agent = build_sql_agent(checkpointer=None)

    # 封装 `agent_node` 对应的职责；输入为 从日志恢复的当前实验状态。
    def agent_node(state: MessagesState) -> dict:
        # 按键读取数据，缺失时采用默认值，保存为较早轮次的结果摘要。
        history = state.get("messages", [])
        # 向下游发起当前调用，保存为返回给调用方的结果。
        result = agent.invoke({"messages": history})
        # 从 `result` 提取 `'messages'` 对应的数据，保存为`produced`。
        produced = result["messages"]
        # 按 `produced[len(history):] or produced[-1:]` 计算，保存为`new_messages`。
        new_messages = produced[len(history):] or produced[-1:]
        # 组织 `messages` 字段，将结果交回调用方。
        return {"messages": new_messages}

    # 调用 `StateGraph` 处理本步数据，保存为`builder`。
    builder = StateGraph(MessagesState)
    # 调用 `builder.add_node` 处理本步数据。
    builder.add_node("agent", agent_node)
    # 调用 `builder.add_edge` 处理本步数据。
    builder.add_edge(START, "agent")
    # 调用 `builder.add_edge` 处理本步数据。
    builder.add_edge("agent", END)
    # 调用 `builder.compile` 处理本步数据，将结果交回调用方。
    return builder.compile(checkpointer=checkpointer)
