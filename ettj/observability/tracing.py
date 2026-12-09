# 配置可选的 LangSmith 追踪，将观测开关与 Agent 逻辑分离。
"""可观测层：LangSmith 开关与初始化，全部由 .env 控制。"""

from __future__ import annotations

import logging
import os

from ..config import settings

# 调用 `logging.getLogger` 处理本步数据，保存为`logger`。
logger = logging.getLogger("ettj.tracing")


# 封装 `setup_tracing` 对应的职责。
def setup_tracing() -> bool:
    # 保留原文档字符串；它也可能被工具接口用作模型可见说明。
    """按 .env 配置打开 LangSmith 轨迹上报，返回是否真正启用。

    必须在 agent 首次调用之前执行；环境变量是 LangSmith SDK 唯一的读取来源。
    """
    # 检查 `not settings.langsmith_tracing`，满足该条件才走这个分支。
    if not settings.langsmith_tracing:
        # 调用 `logger.debug` 处理本步数据。
        logger.debug("LangSmith 未启用（LANGSMITH_TRACING=false）")
        # 设为初始值 `False`，将结果交回调用方。
        return False

    # 检查 `not settings.langsmith_api_key`，满足该条件才走这个分支。
    if not settings.langsmith_api_key:
        # 调用 `logger.warning` 处理本步数据。
        logger.warning("LANGSMITH_TRACING=true 但缺少 LANGSMITH_API_KEY，已跳过")
        # 设为初始值 `False`，将结果交回调用方。
        return False

    # 设为初始值 `'true'`，保存为`os.environ['LANGSMITH_TRACING']`。
    os.environ["LANGSMITH_TRACING"] = "true"
    # 引用现有的 `settings.langsmith_api_key`，保存为`os.environ['LANGSMITH_API_KEY']`。
    os.environ["LANGSMITH_API_KEY"] = settings.langsmith_api_key
    # 引用现有的 `settings.langsmith_project`，保存为`os.environ['LANGSMITH_PROJECT']`。
    os.environ["LANGSMITH_PROJECT"] = settings.langsmith_project
    # 引用现有的 `settings.langsmith_endpoint`，保存为`os.environ['LANGSMITH_ENDPOINT']`。
    os.environ["LANGSMITH_ENDPOINT"] = settings.langsmith_endpoint
    # 调用 `logger.info` 处理本步数据。
    logger.info("LangSmith 已启用，项目 %s", settings.langsmith_project)
    # 设为初始值 `True`，将结果交回调用方。
    return True


# 封装 `trace_url` 对应的职责；输入为 `run_id`。
def trace_url(run_id: str | None = None) -> str:
    # 保留原文档字符串；它也可能被工具接口用作模型可见说明。
    """给终端输出一个可点的项目地址。"""
    # 调用 `settings.langsmith_endpoint.rstrip` 处理本步数据，保存为`base`。
    base = settings.langsmith_endpoint.rstrip("/")
    # 检查 `run_id`，满足该条件才走这个分支。
    if run_id:
        # 计算 `f'{base}/o/{settings.langsmith_project}/r/{run_id}'`，将结果交回调用方。
        return f"{base}/o/{settings.langsmith_project}/r/{run_id}"
    # 计算 `f'{base}/o/{settings.langsmith_project}'`，将结果交回调用方。
    return f"{base}/o/{settings.langsmith_project}"
