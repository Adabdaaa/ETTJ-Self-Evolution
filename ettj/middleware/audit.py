# 记录查询 Agent 的工具调用和结果，供调试追踪。
"""审计中间件：不接 LangSmith 时，把每轮上下文规模和 token 用量打到日志里。"""

from __future__ import annotations

import logging
from typing import Any

from langchain.agents.middleware.types import AgentMiddleware

# 调用 `logging.getLogger` 处理本步数据，保存为`logger`。
logger = logging.getLogger("ettj.audit")


# 封装 `AuditMiddleware` 对应的职责。
class AuditMiddleware(AgentMiddleware):
    # 保留原文档字符串；它也可能被工具接口用作模型可见说明。
    """在 agent 生命周期上挂日志钩子，不改变执行结果。"""

    # 设为初始值 `'audit'`，保存为`name`。
    name = "audit"

    @staticmethod
    # 封装 `_messages` 对应的职责；输入为 从日志恢复的当前实验状态。
    def _messages(state: Any) -> list[Any]:
        # 检查 `isinstance(state, dict)`，满足该条件才走这个分支。
        if isinstance(state, dict):
            # 按 `state.get('messages', []) or []` 计算，将结果交回调用方。
            return state.get("messages", []) or []
        # 按 `getattr(state, 'messages', []) or []` 计算，将结果交回调用方。
        return getattr(state, "messages", []) or []

    def before_agent(self, state, runtime):  # noqa: ANN001
        logger.info("[agent] 开始，历史消息 %d 条", len(self._messages(state)))
        # 初始化为未设置，将结果交回调用方。
        return None

    def before_model(self, state, runtime):  # noqa: ANN001
        messages = self._messages(state)
        # 累加各条记录的可加数值，保存为`chars`。
        chars = sum(len(str(getattr(m, "content", "") or "")) for m in messages)
        # 调用 `logger.info` 处理本步数据。
        logger.info("[model] 输入 %d 条消息 / 约 %d 字符", len(messages), chars)
        # 初始化为未设置，将结果交回调用方。
        return None

    def after_model(self, state, runtime):  # noqa: ANN001
        messages = self._messages(state)
        # 检查 `not messages`，满足该条件才走这个分支。
        if not messages:
            # 初始化为未设置，将结果交回调用方。
            return None
        # 从 `messages` 提取 `-1` 对应的数据，保存为`last`。
        last = messages[-1]
        # 按 `getattr(last, 'usage_metadata', None) or {}` 计算，保存为提供方报告的累计 Token 用量。
        usage = getattr(last, "usage_metadata", None) or {}
        # 按 `getattr(last, 'tool_calls', None) or []` 计算，保存为已发出的模型调用数。
        calls = getattr(last, "tool_calls", None) or []
        # 调用 `logger.info` 处理本步数据。
        logger.info(
            "[model] 输出 tool_calls=%d tokens=%s",
            len(calls),
            usage.get("total_tokens", "-"),
        )
        # 初始化为未设置，将结果交回调用方。
        return None
