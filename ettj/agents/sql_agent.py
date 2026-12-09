# 装配执行用户查询的 Runtime Agent：把模型、提示词、只读工具和会话状态接起来。
"""Agent 层：LangChain 1.5 的 create_agent 组装，模型与工具都从下层注入。"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

from langchain.agents import create_agent
from langchain_core.tools import BaseTool, tool

from ..config import PROJECT_ROOT
from ..harness import Harness
from ..middleware.audit import AuditMiddleware
from ..middleware.trim import build_trim_middleware
from ..models import get_model
from ..tools.sql import SQL_TOOLS

# 按 `PROJECT_ROOT / 'ettj' / 'prompts' / 'sql_agent.md'` 计算，保存为`PROMPT_PATH`。
PROMPT_PATH: Path = PROJECT_ROOT / "ettj" / "prompts" / "sql_agent.md"


# 统一从独立的 Markdown 文件加载默认 Runtime 系统提示。
def load_system_prompt() -> str:
    # 调用 `PROMPT_PATH.read_text(encoding='utf-8').strip` 处理本步数据，将结果交回调用方。
    return PROMPT_PATH.read_text(encoding="utf-8").strip()


# 组装执行 SQL 问答的 Runtime Agent，不负责改动 Harness 或给候选打分。
def build_sql_agent(
    *,
    model=None,
    tools: Sequence[BaseTool] | None = None,
    harness: Harness | None = None,
    checkpointer=None,
    use_audit: bool = True,
    use_trim: bool = True,
    debug: bool = False,
):
    # 保留原文档字符串；它也可能被工具接口用作模型可见说明。
    """构建只读 SQL Agent。

    checkpointer 传入 LangGraph 的持久化实现后，同一个 thread_id 下可多轮对话。
    use_trim 打开后，会话变长会自动清理旧的查询结果，避免撑爆模型上下文。
    """
    # 汇集成列表，保存为`middleware`。
    middleware = []
    # 检查 `use_audit`，满足该条件才走这个分支。
    if use_audit:
        middleware.append(AuditMiddleware())   # 打日志：每轮用了什么工具、写了什么 SQL
    if use_trim:
        middleware.append(build_trim_middleware())   # 上下文裁剪：只清旧工具返回，不动对话
    system_prompt = load_system_prompt() if harness is None else harness.prompt
    # 调用 `list` 处理本步数据，保存为`agent_tools`。
    agent_tools = list(SQL_TOOLS if tools is None else tools)
    # 检查 `harness is not None and harness.skills`，满足该条件才走这个分支。
    if harness is not None and harness.skills:
        @tool
        # 只有模型明确请求某个技能时才读取正文，避免把所有技能内容塞进系统提示。
        def read_skill(name: str) -> str:
            # 保留原文档字符串；它也可能被工具接口用作模型可见说明。
            """Read the full instructions for a skill by its listed name."""
            # 按键读取数据，缺失时采用默认值，将结果交回调用方。
            return harness.skills.get(name, "Unknown skill")

        # 用指定分隔符连接各项，保存为`catalog`。
        catalog = "\n".join(
            f"- {name}: {' '.join(body.splitlines()[:2])}"
            for name, body in harness.skills.items()
        )
        # 按 `'\n\nAvailable skills (read with read_skill when relevant):\n' + catalog` 计算，更新`system_prompt`。
        system_prompt += "\n\nAvailable skills (read with read_skill when relevant):\n" + catalog
        # 将本项记入有序记录。
        agent_tools.append(read_skill)
    # 使用选定模型与当前可用的工具，同时注入会话检查点和中间件。
    return create_agent(
        model if model is not None else get_model(),
        tools=agent_tools,
        system_prompt=system_prompt,
        middleware=middleware,
        checkpointer=checkpointer,
        debug=debug,
        name="sql_agent",
    )
