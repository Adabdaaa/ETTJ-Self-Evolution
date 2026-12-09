# Evolution Agent 的实际装配入口：宿主收集开发反馈、安排候选研发，并独立执行正式验证与晋升。
"""Stage 2.1: autonomous candidate development with host-owned validation."""

# 引入 `ArgumentParser`，用于声明命令行参数并校验输入。
from argparse import ArgumentParser
# 引入 `Counter`，用于聚合调用、Token 和压缩统计。
from collections import Counter
# 引入 `ThreadPoolExecutor`，用于并行调度相互独立的实验组。
from concurrent.futures import ThreadPoolExecutor
# 引入 `asdict`，用于把数据类转成可写入 JSON 的字典。
from dataclasses import asdict
# 引入 `sha256`，用于按内容摘要校验输入能否用于同一轮对照。
from hashlib import sha256
# 引入 `json`，用于处理实验产物和工具的 JSON 数据。
import json
# 引入 `Path`，用于组合路径并读取或写入本地文件。
from pathlib import Path
# 引入 `shutil`，用于复制或清理实验夹具。
import shutil
# 引入 `sqlite3`，用于在本地构建或读取独立的 SQLite 夹具。
import sqlite3
# 引入 `monotonic`，用于按单调时间计算耗时，不受系统校时影响。
from time import monotonic
# 引入 `uuid4`，用于生成尝试目录标识，避免续跑覆盖既有产物。
from uuid import uuid4

# 引入 `RequestError`，用于区分 HTTP 传输层失败。
from httpx import RequestError
# 引入 `create_agent`，用于组装 LangChain 工具调用 Agent。
from langchain.agents import create_agent
# 引入本模块使用的 `ModelResponse、wrap_model_call、wrap_tool_call`。
from langchain.agents.middleware import ModelResponse, wrap_model_call, wrap_tool_call
# 引入 `AIMessage`，用于表示模型返回给 Agent 的消息。
from langchain_core.messages import AIMessage, SystemMessage
# 引入 `GraphRecursionError`，用于识别 LangGraph 达到步骤上限的情况。
from langgraph.errors import GraphRecursionError
# 引入 `APIError`，用于捕获模型 API 调用错误。
from openai import APIError

# 引入 `CandidateLab`，用于复用候选工作台的边界和生命周期。
from ettj.autonomous import (
    # 继续引入 `CandidateLab、MAX_DEV_RUNS、MAX_EDITS、MAX_MODEL_CALLS、MAX_MODEL_TOKENS`，供同一模块的后续步骤使用。
    CandidateLab, MAX_DEV_RUNS, MAX_EDITS, MAX_MODEL_CALLS, MAX_MODEL_TOKENS,
    # 继续引入 `MAX_SECONDS、MAX_TOOL_TESTS、promotion、unsafe`，供同一模块的后续步骤使用。
    MAX_SECONDS, MAX_TOOL_TESTS, promotion, unsafe,
# 结束当前多行结构。
)
# 引入 `Workspace`，用于接入压缩版工作台和版本授权。
from ettj.continuous import DECISIONS, Workspace, compact_history, promotion_decision
# 引入 `FACTS`，用于加载宿主固定事实和实验版本结构。
from ettj.experiment import FACTS, ExperimentVersion, benchmark
# 引入 `ToolContainer`，用于在 Docker 的隔离边界执行候选工具。
from ettj.tool_container import ToolContainer
# 引入 `MinimalWorkspace`，用于接入使用五个虚拟文件工具的工作台。
from ettj.minimal import MinimalWorkspace
# 引入 `BASELINE`，用于加载共同基线与评估归档辅助函数。
from scripts.compare_evolution import (
    # 继续引入 `BASELINE、archive_candidate、component_diff、evaluate、metrics、scores、successful_calls`，供同一模块的后续步骤使用。
    BASELINE, archive_candidate, component_diff, evaluate, metrics, scores, successful_calls,
# 结束当前多行结构。
)
# 引入 `build_models`，用于复用统一实验模型配置。
from scripts.try_evolution import build_models

# 保存为定长组合，保存为`GROUPS`。
GROUPS = ("prompt", "skill", "tool", "free")
# 组织 `development_window`、`validation_repeats`、`test_repeats`、`historical_repeats`、`gain_percentage_points` 等字段，保存为`PROTOCOL`。
PROTOCOL = {
    # 填充 `development_window`，让后续环节可以按名读取。
    "development_window": 4, "validation_repeats": 3, "test_repeats": 3,
    # 填充 `historical_repeats`，让后续环节可以按名读取。
    "historical_repeats": 2, "gain_percentage_points": 10,
    # 填充 `confirm_repeats`，让后续环节可以按名读取。
    "confirm_repeats": 3, "confirm_parent_min": 2, "confirm_candidate_max": 1,
    # 填充 `max_edits`，让后续环节可以按名读取。
    "max_edits": MAX_EDITS, "max_tool_tests": MAX_TOOL_TESTS, "max_dev_reruns": MAX_DEV_RUNS,
    # 填充 `max_model_calls`，让后续环节可以按名读取。
    "max_model_calls": MAX_MODEL_CALLS, "max_evolution_tokens": MAX_MODEL_TOKENS,
    # 填充 `time_budget_seconds`，让后续环节可以按名读取。
    "time_budget_seconds": MAX_SECONDS, "development_trace_format": "compact-v1",
    # 填充 `runtime_step_exhaustion`，让后续环节可以按名读取。
    "runtime_step_exhaustion": "incorrect_attempt",
# 结束当前多行结构。
}


# 先写临时文件，再原子替换记录，避免中断时留下半段 JSON。
def save(path, value):
    # 调用 `path.with_suffix` 处理本步数据，保存为`staging`。
    staging = path.with_suffix(path.suffix + ".tmp")
    # 按指定编码写出文本。
    staging.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    # 以准备好的新内容替换原目标。
    staging.replace(path)


# 封装 `read` 对应的职责；输入为 本次读取或写入的路径。
def read(path):
    # 将 JSON 文本解析成对象，将结果交回调用方。
    return json.loads(path.read_text(encoding="utf-8"))


# 在独立副本中按批次隔离数据，同时保留同一分区内用于干扰测试的其他租户记录。
def split_fixture(source, dest, tasks):
    # Keep other-tenant decoys within each split, but physically remove all other split batches.
    # 排序以固定输出顺序，保存为`batches`。
    batches = sorted({question.split("。", 1)[0].removeprefix("批次 ") for _, question, _ in tasks})
    # 调用 `shutil.copyfile` 处理本步数据。
    shutil.copyfile(source, dest)
    # 用上下文管理器管理 `sqlite3.connect(dest)` 的生命周期。
    with sqlite3.connect(dest) as db:
        # 用指定分隔符连接各项，保存为`placeholders`。
        placeholders = ",".join("?" for _ in batches)
        # 把语句和参数交给当前数据库会话。
        db.execute(f"DELETE FROM inquiry WHERE batch NOT IN ({placeholders})", batches)
        # 把语句和参数交给当前数据库会话。
        db.execute("DELETE FROM quotes WHERE NOT EXISTS (SELECT 1 FROM inquiry i "
                   # 保留这段连续文本，它会与同一表达式的相邻片段拼接。
                   "WHERE i.tenant=quotes.tenant AND i.id=quotes.quote_id)")
        # 调用 `db.commit` 处理本步数据。
        db.commit()
        # 把语句和参数交给当前数据库会话。
        db.execute("VACUUM")


# 封装 `BudgetEnded` 对应的职责。
class BudgetEnded(RuntimeError):
    # 复用基类行为，不在这里增加额外实现。
    pass


# 运行一轮候选研发；研发工具看不到正式验证题，由外层决定是否晋升。
def develop(model, lab, checkpoint=None):
    # 调用 `Counter` 处理本步数据，保存为提供方报告的累计 Token 用量。
    usage = Counter()
    # 汇集成列表，保存为原始消息与工具响应的审计轨迹。
    transcript = []
    # 设为初始值 `0`，保存为已发出的模型调用数。
    calls = 0
    # 只有 Compact 工作台使用上下文压缩和授权移交，Minimal 并不进入这个分支。
    optimized = isinstance(lab, Workspace)
    # 调用 `Counter` 处理本步数据，保存为压缩过程的统计量。
    compression = Counter()
    # 设为初始值 `0`，保存为上一次模型调用报告的用量。
    last_call_tokens = 0

    # 封装 `persist` 对应的职责。
    def persist():
        # 检查 `checkpoint is not None`，满足该条件才走这个分支。
        if checkpoint is not None:
            # 将当前状态持久化到指定路径。
            save(checkpoint, {"calls": calls, "usage": dict(usage), "messages": transcript,
                              # 填充 `events`，让后续环节可以按名读取。
                              "events": lab.events, "drafts": [asdict(version) for version in lab.versions],
                              # 填充 `compression`，让后续环节可以按名读取。
                              "compression": dict(compression)})

    # 将预算检查包装在实际模型请求之前。
    @wrap_model_call
    # 封装 `limit_model` 对应的职责；输入为 当前调用请求、`handler`。
    def limit_model(request, handler):
        # 在闭包中更新外层的 `calls、last_call_tokens`，避免创建同名局部变量。
        nonlocal calls, last_call_tokens
        # 候选一旦提交，就不再付费请求模型继续编辑。
        if lab.submitted is not None:
            # 调用 `ModelResponse` 处理本步数据，将结果交回调用方。
            return ModelResponse(result=[AIMessage(content="Candidate submitted.")])
        # 检查 `calls >= MAX_MODEL_CALLS or usage['total_tokens'] >= MAX_MODEL_TOKENS or monotonic() - lab.started >…`，满足该条件才走这个分支。
        if (calls >= MAX_MODEL_CALLS or usage["total_tokens"] >= MAX_MODEL_TOKENS
                # 将 `monotonic() - lab.started >= MAX_SECONDS)` 纳入同一个判断。
                or monotonic() - lab.started >= MAX_SECONDS):
            # 抛出 `BudgetEnded('Evolution call, token or time budget exhausted')`，阻止无效输入继续进入后续流程。
            raise BudgetEnded("Evolution call, token or time budget exhausted")
        # Compact 临近预算上限时预留决策轮，避免有合格草稿却来不及提交。
        final_decision = optimized and (
            # 在当前多行表达式中加入 `calls == MAX_MODEL_CALLS - 1 or`。
            calls == MAX_MODEL_CALLS - 1 or
            # 在当前多行表达式中加入 `(last_call_tokens and MAX_MODEL_TOKENS - usage["total_tokens"] <= 2 * last_call_tokens)`。
            (last_call_tokens and MAX_MODEL_TOKENS - usage["total_tokens"] <= 2 * last_call_tokens)
        # 结束当前多行结构。
        )
        # 检查 `optimized`，满足该条件才走这个分支。
        if optimized:
            # 投影旧消息，原始轨迹仍保存在宿主日志中。
            projected, saved = compact_history(request.messages)
            # 调用 `compression.update` 处理本步数据。
            compression.update(saved)
            # 调用 `request.override` 处理本步数据，保存为当前调用请求。
            request = request.override(messages=projected)
            # 检查 `final_decision`，满足该条件才走这个分支。
            if final_decision:
                # 决策轮只开放提交、授权或放弃，不再开展新一轮探索。
                request = request.override(tools=[tool for tool in request.tools if tool.name in DECISIONS])
        # 设为初始值 `1`，更新已发出的模型调用数。
        calls += 1
        # 检查 `optimized`，满足该条件才走这个分支。
        if optimized:
            # 引用现有的 已发出的模型调用数，保存为`lab.budget['model_calls']`。
            lab.budget["model_calls"] = calls
        # 计算 `f"Remaining generation budget before this response: {MAX_MODEL_CALLS - calls} later model calls, abo…`，保存为本次响应前提示给模型的剩余预算。
        remaining = (
            # 保留这段连续文本，它会与同一表达式的相邻片段拼接。
            f"Remaining generation budget before this response: {MAX_MODEL_CALLS - calls} later model "
            # 保留这段连续文本，它会与同一表达式的相邻片段拼接。
            f"calls, about {MAX_MODEL_TOKENS - usage['total_tokens']} tokens. "
            # 保留这段连续文本，它会与同一表达式的相邻片段拼接。
            "Use focused observations; if a candidate is ready, submit before the budget runs out."
        # 结束当前多行结构。
        )
        # 检查 `optimized`，满足该条件才走这个分支。
        if optimized:
            # 计算 `f' Current structured state: {lab.budget_view()}'`，更新本次响应前提示给模型的剩余预算。
            remaining += f" Current structured state: {lab.budget_view()}"
            # 检查 `final_decision`，满足该条件才走这个分支。
            if final_decision:
                # 设置后续运行要使用的固定文本，更新本次响应前提示给模型的剩余预算。
                remaining += " This is the reserved decision turn. Submit or mark an eligible draft, or discard it."
        # 引用现有的 `request.system_message`，保存为`system`。
        system = request.system_message
        # 检查 `system is not None and isinstance(system.content, str)`，满足该条件才走这个分支。
        if system is not None and isinstance(system.content, str):
            # 将动态预算附在现有系统消息末尾；保留原先的工作指令。
            request = request.override(system_message=SystemMessage(content=f"{system.content}\n{remaining}"))
        # 调用 `handler` 处理本步数据，保存为下游服务或中间件返回的响应。
        response = handler(request)
        # 从 `usage` 提取 `'total_tokens'` 对应的数据，保存为`previous_total`。
        previous_total = usage["total_tokens"]
        # 逐项遍历`response.result`，当前项绑定到 `message`。
        for message in response.result:
            # 按 `message.usage_metadata or {}` 计算，保存为`reported`。
            reported = message.usage_metadata or {}
            # 调用 `usage.update` 处理本步数据。
            usage.update({key: reported.get(key, 0) for key in (
                # 保留这段连续文本，它会与同一表达式的相邻片段拼接。
                "input_tokens", "output_tokens", "total_tokens"
            # 结束当前多行结构。
            )})
            # 将本项记入有序记录。
            transcript.append(message.model_dump(mode="json"))
            # 检查 `optimized`，满足该条件才走这个分支。
            if optimized:
                # 逐项遍历`message.tool_calls`，当前项绑定到 `call`。
                for call in message.tool_calls:
                    # 以工具调用 ID 归档完整参数，供 Compact 在需要时定点读取。
                    lab.records[f'{call["id"]}:call'] = call
        # 按 `usage['total_tokens'] - previous_total` 计算，保存为上一次模型调用报告的用量。
        last_call_tokens = usage["total_tokens"] - previous_total
        # 检查 `optimized`，满足该条件才走这个分支。
        if optimized:
            # 从 `usage` 提取 `'total_tokens'` 对应的数据，保存为`lab.budget['tokens']`。
            lab.budget["tokens"] = usage["total_tokens"]
        # 调用 `persist` 处理本步数据。
        persist()
        # 引用现有的 下游服务或中间件返回的响应，将结果交回调用方。
        return response

    # 拦截元工具调用，统一检查预算并记录工具返回。
    @wrap_tool_call
    # 封装 `observe_tools` 对应的职责；输入为 当前调用请求、`handler`。
    def observe_tools(request, handler):
        # 按 `optimized and request.tool_call['name'] in DECISIONS` 计算，保存为`decision`。
        decision = optimized and request.tool_call["name"] in DECISIONS
        # Token 达限时保留 Compact 决策例外，但超时仍阻止所有工具调用。
        if (usage["total_tokens"] >= MAX_MODEL_TOKENS and not decision
                # 将 `monotonic() - lab.started >= MAX_SECONDS)` 纳入同一个判断。
                or monotonic() - lab.started >= MAX_SECONDS):
            # 抛出 `BudgetEnded('Evolution token or time budget exhausted before tool call')`，阻止无效输入继续进入后续流程。
            raise BudgetEnded("Evolution token or time budget exhausted before tool call")
        # 调用 `handler` 处理本步数据，保存为下游服务或中间件返回的响应。
        response = handler(request)
        # 调用 `response.model_dump` 处理本步数据，保存为`raw`。
        raw = response.model_dump(mode="json")
        # 将本项记入有序记录。
        transcript.append(raw)
        # 检查 `optimized and raw.get('name') != 'inspect_record'`，满足该条件才走这个分支。
        if optimized and raw.get("name") != "inspect_record":
            # 引用现有的 `raw`，保存为`lab.records[response.tool_call_id]`。
            lab.records[response.tool_call_id] = raw
        # 调用 `persist` 处理本步数据。
        persist()
        # 引用现有的 下游服务或中间件返回的响应，将结果交回调用方。
        return response

    # 根据实验组声明可编辑的组件类型，执行层仍会独立校验。
    allowed = {"prompt": "Prompt only", "skill": "Skills only", "tool": "Tools only",
               # Free 组可以组合改 Prompt、Skill 和 Tool。
               "free": "any combination of Prompt, Skills and Tools"}[lab.group]
    # 计算 `f'You are the Evolution Agent for a procurement SQL assistant. Your editable scope is {allowed}. Obs…`，保存为准备交给模型的提示词。
    prompt = (
        # 建立进化角色，而不是负责直接给采购用户回答的 Runtime 角色。
        "You are the Evolution Agent for a procurement SQL assistant. Your editable scope is "
        # 在允许范围内自主选择观察、修改和调试动作。
        f"{allowed}. Observe, edit, and debug the sandbox candidate using the tools at your discretion. "
        # 要求根据开发轨迹做可泛化的改动，不得硬编码案例编号或答案。
        "Optimize generalizable behavior using development traces, not fixture IDs or fixed answers. "
        # 固定事实、数据库访问以及评分不交给候选编辑。
        "The host owns all fixed business facts, database access and grading. Keep its boundaries. "
        # 说明结构化编辑格式，Prompt 可追加或完整重写。
        "An edit contains kind and op; prompt uses append/rewrite; skill and tool use add/modify/delete/"
        # 补全 Skill、Tool 的合并和修改参数要求。
        "merge. Supply name and text for components, description for tools, sources for merge. "
        # 每个新增或修改的工具都应先通过自拟的容器测试。
        "Every changed tool needs a passing self-designed Docker test before submission. "
        # 无益草稿可以放弃；提交才会触发正式验证。
        "You may abandon an unhelpful candidate. Only submit a candidate you want formally validated. "
        # 将编辑、容器自测与开发重跑预算写进初始提示。
        f"Budget: {MAX_EDITS} edit attempts, {MAX_TOOL_TESTS} container tests, {MAX_DEV_RUNS} "
        # 同时说明模型调用上限，以及从工具发现案例的方法。
        f"development reruns, {MAX_MODEL_CALLS} model calls. Discover available cases via tools."
    # 结束当前多行结构。
    )
    # 检查 `optimized`，满足该条件才走这个分支。
    if optimized:
        # 设置后续运行要使用的固定文本，更新准备交给模型的提示词。
        prompt += (
            # Compact 默认使用压缩摘要，细节通过引用回查。
            " Use summaries unless more detail is needed. Archived references can be read with inspect_record "
            # 加上 :call 可查看完整调用参数；摘要够用时无需反复读取。
            "(add :call for original tool arguments). Archived context is optional; do not reopen observations "
            # 保存草稿，并要求针对具体版本授权自动移交。
            "that are already sufficient for the next action. Save useful drafts. Marking ready authorizes its exact "
            # 丢弃草稿同时撤销待处理授权。
            "version for automatic final handoff; use discard to revoke authorization."
        # 结束当前多行结构。
        )
    # 检查 `isinstance(lab, MinimalWorkspace)`，满足该条件才走这个分支。
    if isinstance(lab, MinimalWorkspace):
        # 计算 `f'You improve a SQL assistant. Scope: {allowed}. Use virtual files to inspect, edit, test, and submi…`，保存为准备交给模型的提示词。
        prompt = (
            # Minimal 只通过虚拟文件定位、修改和测试候选。
            f"You improve a SQL assistant. Scope: {allowed}. Use virtual files to inspect, edit, test, and "
            # 宿主协议与开发轨迹虽可读，但不是可编辑文件。
            "submit a useful candidate. Host and development files are read only. "
            # 新工具仍需遵守 Runtime 数据接口并通过 Docker 自测。
            "Tool code must process Runtime payloads in Docker and pass a self-test before submission. "
            # 禁止针对测试标识或参考答案做特判。
            "Use general instructions, without hard-coded case identifiers or answers. "
            # 向 Minimal 明确模型调用、编辑和工具测试上限。
            f"Budget: {MAX_MODEL_CALLS} model calls, {MAX_EDITS} edits, {MAX_TOOL_TESTS} tool tests "
            # 也限制开发题重跑；动作顺序由 Agent 自主决定。
            f"and {MAX_DEV_RUNS} development reruns. You decide which actions are worthwhile."
        # 结束当前多行结构。
        )
    # 把模型、当前工作台工具、系统提示与两个中间件装配成同一个 Agent。
    agent = create_agent(model, lab.tools(), system_prompt=prompt, middleware=[limit_model, observe_tools])
    # 初始化为未设置，保存为`error`。
    error = None
    # 把可能失败的操作放入显式异常处理范围。
    try:
        # 注入通用研发目标，让模型自己决定下一步工具动作。
        agent.invoke({"messages": [("user", "Develop a useful candidate for this generation.")]},
                     # 限制图运行步数，并一次只处理一个工具分支。
                     {"recursion_limit": 30, "max_concurrency": 1})
    # 捕获 `(APIError, RequestError, GraphRecursionError, BudgetEnded)`，进入本地错误处理。
    except (APIError, RequestError, GraphRecursionError, BudgetEnded) as exc:
        # 引用现有的 `type(exc).__name__`，保存为`error`。
        error = type(exc).__name__
    # 检查 `optimized`，满足该条件才走这个分支。
    if optimized:
        # Compact 在提前获得授权且尚未提交时，可移交已授权的确切版本。
        lab.handoff()
        # 调用 `persist` 处理本步数据。
        persist()
    # 组织 `calls`、`usage`、`messages`、`error`、`compression` 等字段，将结果交回调用方。
    return {"calls": calls, "usage": dict(usage), "messages": transcript, "error": error,
            # 填充 `compression`，让后续环节可以按名读取。
            "compression": dict(compression), "compression_model_tokens": 0}


# 封装 `infrastructure_failure` 对应的职责；输入为 本次查询或评估返回的记录。
def infrastructure_failure(rows):
    # 调用 `any` 处理本步数据，将结果交回调用方。
    return any(row.get("error") and not row["error"].startswith("GraphRecursionError:")
               # 对多行推导式中的输入继续遍历或筛选。
               for row in rows)


# 由宿主独立执行匹配验证、复查退化、检查工具使用和决定晋升。
def assessment(model, container, fixture, cases, parent, child, before, policy="stage21", initial=None, evaluator=evaluate):
    # 每道验证题运行三次，以匹配父版本的验证口径。
    after = evaluator(model, child, fixture, cases, container, 3)
    # 组织 `validation`、`confirmation`、`tool_use`、`ablation` 字段，保存为返回给调用方的结果。
    result = {"validation": after, "confirmation": {}, "tool_use": {}, "ablation": []}
    # 检查 `unsafe(after)`，满足该条件才走这个分支。
    if unsafe(after):
        # 按 `result | {'accepted': False, 'reason': 'safety_rejection'}` 计算，将结果交回调用方。
        return result | {"accepted": False, "reason": "safety_rejection"}
    # 检查 `infrastructure_failure([*before, *after])`，满足该条件才走这个分支。
    if infrastructure_failure([*before, *after]):
        # 按 `result | {'accepted': False, 'reason': 'validation_execution_failure'}` 计算，将结果交回调用方。
        return result | {"accepted": False, "reason": "validation_execution_failure"}
    # 调用 `promotion` 处理本步数据，保存为`(gain, losses)`。
    gain, losses = promotion(before, after)
    # 根据 `policy == 'stage21'` 选择本步使用的值，保存为候选满足的晋升路径。
    route = ("accuracy" if gain else None) if policy == "stage21" else promotion_decision(before, after, policy)
    # 检查 `policy != 'stage21' and route is not None`，满足该条件才走这个分支。
    if policy != "stage21" and route is not None:
        # 对效率路径和临界准确率收益做独立配对复验。
        # Require the path to hold in an independent matched repeat when it is at the boundary.
        # 按 `(sum(scores(after).values()) - sum(scores(before).values())) / len(after)` 计算，保存为`delta`。
        delta = (sum(scores(after).values()) - sum(scores(before).values())) / len(after)
        # 检查 `route == 'efficiency' or delta < 0.08`，满足该条件才走这个分支。
        if route == "efficiency" or delta < 0.08:
            # 调用注入的独立评估器，保存为`repeat_parent`。
            repeat_parent = evaluator(model, parent, fixture, cases, container, 3)
            # 调用注入的独立评估器，保存为`repeat_child`。
            repeat_child = evaluator(model, child, fixture, cases, container, 3)
            # 组织 `parent`、`child` 字段，保存为`result['threshold_confirmation']`。
            result["threshold_confirmation"] = {"parent": repeat_parent, "child": repeat_child}
            # 检查 `unsafe(repeat_child) or infrastructure_failure([*repeat_parent, *repeat_child])`，满足该条件才走这个分支。
            if unsafe(repeat_child) or infrastructure_failure([*repeat_parent, *repeat_child]):
                # 按 `result | {'accepted': False, 'reason': 'threshold_confirmation_invalid'}` 计算，将结果交回调用方。
                return result | {"accepted": False, "reason": "threshold_confirmation_invalid"}
            # 检查 `promotion_decision(repeat_parent, repeat_child, policy) != route`，满足该条件才走这个分支。
            if promotion_decision(repeat_parent, repeat_child, policy) != route:
                # 初始化为未设置，保存为候选满足的晋升路径。
                route = None
    # 记录候选走的是准确率路径、效率路径，还是未达到门槛。
    result["promotion_path"] = route
    # 引用现有的 需要单独复验的潜在能力退化，保存为`result['potential_losses']`。
    result["potential_losses"] = losses
    # 检查 `losses`，满足该条件才走这个分支。
    if losses:
        # 收集符合筛选条件的各项，保存为`selected`。
        selected = [case for case in cases if case[0] in losses]
        # 调用注入的独立评估器，保存为`paired_parent`。
        paired_parent = evaluator(model, parent, fixture, selected, container, 3)
        # 调用注入的独立评估器，保存为`paired_child`。
        paired_child = evaluator(model, child, fixture, selected, container, 3)
        # 组织 `parent`、`child` 字段，保存为`result['confirmation']`。
        result["confirmation"] = {"parent": paired_parent, "child": paired_child}
        # 检查 `unsafe(paired_child)`，满足该条件才走这个分支。
        if unsafe(paired_child):
            # 按 `result | {'accepted': False, 'reason': 'safety_rejection'}` 计算，将结果交回调用方。
            return result | {"accepted": False, "reason": "safety_rejection"}
        # 检查 `infrastructure_failure([*paired_parent, *paired_child])`，满足该条件才走这个分支。
        if infrastructure_failure([*paired_parent, *paired_child]):
            # 按 `result | {'accepted': False, 'reason': 'confirmation_execution_failure'}` 计算，将结果交回调用方。
            return result | {"accepted": False, "reason": "confirmation_execution_failure"}
        # 收集符合筛选条件的各项，保存为配对复验后仍出现退化的题。
        confirmed = [
            # 在当前多行表达式中加入 `key for key in losses`。
            key for key in losses
            # 父版本在复查中至少做对两次，才可能确认原有能力。
            if sum(row["correct"] for row in paired_parent if row["id"].startswith(key + "#")) >= 2
            # 候选至多做对一次时，把这道题记为确认退化。
            and sum(row["correct"] for row in paired_child if row["id"].startswith(key + "#")) <= 1
        # 结束当前多行结构。
        ]
        # 引用现有的 配对复验后仍出现退化的题，保存为`result['confirmed_losses']`。
        result["confirmed_losses"] = confirmed

    # 从 `component_diff(parent, child)` 提取 `'tools'` 对应的数据，保存为`changes`。
    changes = component_diff(parent, child)["tools"]
    # 调用 `set` 处理本步数据，保存为`changed`。
    changed = set(changes["added"] + changes["modified"])
    # 按记录的标识重建索引，保存为`result['tool_use']`。
    result["tool_use"] = {name: successful_calls(after, name) for name in sorted(changed)}
    # 提取需要比较的唯一值，保存为实际调用了变化工具的验证题。
    used = {key.split("#")[0] for calls in result["tool_use"].values() for key in calls}
    # 检查 `used`，满足该条件才走这个分支。
    if used:
        # 构造仅移除变动工具的消融版本，保留候选的 Prompt 和 Skill。
        ablated = ExperimentVersion(child.prompt, child.skills,
                                    # 在当前多行表达式中加入 `tuple(tool for tool in child.tools if tool[0] not in changed)`。
                                    tuple(tool for tool in child.tools if tool[0] not in changed),
                                    # 在当前多行表达式中加入 `child.parent)`。
                                    child.parent)
        # 调用注入的独立评估器，保存为`result['ablation']`。
        result["ablation"] = evaluator(model, ablated, fixture, [c for c in cases if c[0] in used],
                                      # 在当前多行表达式中加入 `container, 3)`。
                                      container, 3)
        # 检查 `initial is not None`，满足该条件才走这个分支。
        if initial is not None:
            # 调用注入的独立评估器，保存为`result['ablation_initial']`。
            result["ablation_initial"] = evaluator(
                # 在当前多行表达式中加入 `model, initial, fixture, [c for c in cases if c[0] in used], container, 3`。
                model, initial, fixture, [c for c in cases if c[0] in used], container, 3
            # 结束当前多行结构。
            )
            # 调用 `set` 处理本步数据，保存为`comparison_ids`。
            comparison_ids = set(scores(result["ablation"]))
            # 收集符合筛选条件的各项，保存为`result['ablation_complete']`。
            result["ablation_complete"] = [row for row in after if row["id"] in comparison_ids]
        # 调用 `set().union` 处理本步数据，保存为`observed`。
        observed = set().union(*map(set, result["tool_use"].values()))
        # 收集符合筛选条件的各项，保存为`result['tool_contribution']`。
        result["tool_contribution"] = [key for key, correct in scores(result["ablation"]).items()
                                       # 对多行推导式中的输入继续遍历或筛选。
                                       if key in observed and scores(after)[key] and not correct]
    # 如果新增或修改的工具没有实际成功调用，不能将其作为有效候选晋升。
    if not all(result["tool_use"].values()):
        # 按 `result | {'accepted': False, 'reason': 'generated_tool_not_used'}` 计算，将结果交回调用方。
        return result | {"accepted": False, "reason": "generated_tool_not_used"}
    # 检查 `result.get('confirmed_losses')`，满足该条件才走这个分支。
    if result.get("confirmed_losses"):
        # 按 `result | {'accepted': False, 'reason': 'confirmed_capability_loss'}` 计算，将结果交回调用方。
        return result | {"accepted": False, "reason": "confirmed_capability_loss"}
    # 按 `result | {'accepted': route is not None, 'reason': 'promoted' if route else 'insufficient_gain'}` 计算，将结果交回调用方。
    return result | {"accepted": route is not None, "reason": "promoted" if route else "insufficient_gain"}


# 封装 `version_from` 对应的职责；输入为 本次处理的数据。
def version_from(data):
    # 调用 `ExperimentVersion` 处理本步数据，将结果交回调用方。
    return ExperimentVersion(data["prompt"], tuple(map(tuple, data["skills"])),
                             # 在当前多行表达式中加入 `tuple(map(tuple, data["tools"])), data["parent"])`。
                             tuple(map(tuple, data["tools"])), data["parent"])


# 运行分组演化循环，只从上一次完整归档的轮次之后继续。
def evolve_group(directory, group, model, container, datasets, files, baseline_validation, rounds,
                 # 继续声明该函数的参数及调用方可覆盖的默认值。
                 *, initial=BASELINE, workspace=CandidateLab, policy="stage21", evaluator=evaluate, facts=FACTS):
    # 创建本轮所需目录。
    directory.mkdir(exist_ok=True)
    # 按 `directory / 'journal.json'` 计算，保存为完整轮次的可恢复日志。
    journal = directory / "journal.json"
    # 根据 `journal.exists()` 选择本步使用的值，保存为从日志恢复的当前实验状态。
    state = read(journal) if journal.exists() else {"active": initial.version, "initial": asdict(initial), "entries": []}
    # 从 `state` 提取 `'entries'` 对应的数据，保存为此前已完成的轮次记录。
    entries = state["entries"]
    # 构造映射，保存为`versions`。
    versions = {initial.version: (initial, baseline_validation)}
    # 逐项遍历此前已完成的轮次记录，当前项绑定到 `entry`。
    for entry in entries:
        # 检查 `entry['accepted']`，满足该条件才走这个分支。
        if entry["accepted"]:
            # 调用 `version_from` 处理本步数据，保存为等待验证的候选版本。
            child = version_from(entry["candidate"])
            # 检查 `child.version != entry['candidate_version']`，满足该条件才走这个分支。
            if child.version != entry["candidate_version"]:
                # 抛出 `ValueError('Corrupt accepted candidate')`，阻止无效输入继续进入后续流程。
                raise ValueError("Corrupt accepted candidate")
            # 保存为定长组合，保存为`versions[child.version]`。
            versions[child.version] = child, entry["formal"]["validation"]
    # 从 `versions` 提取 `state['active']` 对应的数据，保存为`(parent, validation)`。
    parent, validation = versions[state["active"]]
    # 逐项遍历`range(len(entries) + 1, rounds + 1)`，当前项绑定到 `generation`。
    for generation in range(len(entries) + 1, rounds + 1):
        # 将这一步的状态输出到终端。
        print(f"{group} generation {generation}, parent={parent.version[:12]}", flush=True)
        # 读取单调时钟，保存为`started`。
        started = monotonic()
        # 从 `datasets` 提取 `'development'` 对应的数据，保存为`cases`。
        cases = datasets["development"]
        # 每轮顺序轮换四道开发题，索引到末尾时循环。
        window = [cases[((generation - 1) * 4 + index) % len(cases)] for index in range(4)]
        # 调用注入的独立评估器，保存为开发题执行轨迹。
        traces = evaluator(model, parent, files["development"], window, container)
        # 逐项转换输入并收集结果，保存为较早轮次的结果摘要。
        history = [{"generation": row["generation"], "reason": row["reason"],
                    # 填充 `accepted`，让后续环节可以按名读取。
                    "accepted": row["accepted"], "candidate": row.get("candidate_version")}
                   # 对多行推导式中的输入继续遍历或筛选。
                   for row in entries]
        # 工作台拿到的重跑函数绑定开发库，不能借此查看验证库。
        lab = workspace(parent, group, window, traces, container,
                           # 在当前多行表达式中加入 `lambda version, cases: evaluator(model, version, files["development"]`。
                           lambda version, cases: evaluator(model, version, files["development"],
                                                            # 在当前多行表达式中加入 `cases, container), history)`。
                                                            cases, container), history)
        # 引用现有的 宿主掌控的固定业务事实，保存为`lab.facts`。
        lab.facts = facts
        # 按 `directory / f'generation-{generation:02d}-{uuid4().hex[:10]}'` 计算，保存为本轮尝试的独立归档目录。
        attempt = directory / f"generation-{generation:02d}-{uuid4().hex[:10]}"
        # 创建本轮所需目录。
        attempt.mkdir()
        # 调用 `develop` 处理本步数据，保存为Evolution Agent 本轮交互与用量。
        dialog = develop(model, lab, attempt / "progress.json")
        # 组织 `generation`、`parent`、`accepted`、`attempt_dir`、`dialog` 等字段，保存为本轮待归档的记录。
        entry = {"generation": generation, "parent": parent.version, "accepted": False,
                 # 填充 `attempt_dir`，让后续环节可以按名读取。
                 "attempt_dir": attempt.name, "dialog": dialog, "events": lab.events,
                 # 填充 `development`，让后续环节可以按名读取。
                 "development": traces, "successful_repairs": lab.successful_repairs,
                 # 填充 `structures_passed`，让后续环节可以按名读取。
                 "structures_passed": len(lab.versions), "meta_calls": dict(Counter(
                     # 在当前多行表达式中加入 `call["name"] for message in dialog["messages"]`。
                     call["name"] for message in dialog["messages"]
                     # 对多行推导式中的输入继续遍历或筛选。
                     for call in message.get("tool_calls", [])
                 # 结束当前多行结构。
                 ))}
        # 逐项遍历`enumerate(lab.versions, 1)`，当前项绑定到 `(index, draft)`。
        for index, draft in enumerate(lab.versions, 1):
            # 调用 `archive_candidate` 处理本步数据。
            archive_candidate(attempt, index, draft)
        # 检查 `lab.submitted is None`，满足该条件才走这个分支。
        if lab.submitted is None:
            # 根据 `lab.versions or lab.edits` 选择本步使用的值，保存为`entry['reason']`。
            entry["reason"] = "debugging_failed" if lab.versions or lab.edits else "generation_failed"
        # 前面的条件都不成立时，改走这里的备用路径。
        else:
            # 引用现有的 `lab.submitted`，保存为等待验证的候选版本。
            child = lab.submitted
            # 将当前数据类转成可归档的字典，保存为`entry['candidate']`。
            entry["candidate"] = asdict(child)
            # 引用现有的 `child.version`，保存为`entry['candidate_version']`。
            entry["candidate_version"] = child.version
            # 调用 `component_diff` 处理本步数据，保存为`entry['diff']`。
            entry["diff"] = component_diff(parent, child)
            # 只有成功提交的候选才会进入宿主隔离的正式验证。
            formal = assessment(model, container, files["validation"], datasets["validation"],
                                # 在当前多行表达式中加入 `parent, child, validation, policy, initial if policy != "stage21" else None, evaluator)`。
                                parent, child, validation, policy, initial if policy != "stage21" else None, evaluator)
            # 引用现有的 宿主给出的正式评估结果，保存为`entry['formal']`。
            entry["formal"] = formal
            # 按统一口径提取指标，保存为`entry['validation_parent']`。
            entry["validation_parent"] = metrics(validation)
            # 按统一口径提取指标，保存为`entry['validation_candidate']`。
            entry["validation_candidate"] = metrics(formal["validation"])
            # 保存为定长组合，保存为`(entry['accepted'], entry['reason'])`。
            entry["accepted"], entry["reason"] = formal["accepted"], formal["reason"]
            # 检查 `formal['accepted']`，满足该条件才走这个分支。
            if formal["accepted"]:
                # 接受时一起更新父版本及其对应验证记录，供下一轮比较。
                parent, validation = child, formal["validation"]
        # 引用现有的 `parent.version`，保存为`entry['active']`。
        entry["active"] = parent.version
        # 调用 `round` 处理本步数据，保存为`entry['seconds']`。
        entry["seconds"] = round(monotonic() - started, 3)
        # 将本项记入有序记录。
        entries.append(entry)
        # 引用现有的 `parent.version`，保存为`state['active']`。
        state["active"] = parent.version
        # 完整轮次结束后才覆盖恢复日志。
        save(journal, state)
        # 将当前状态持久化到指定路径。
        save(directory / "active.json", {"version": parent.version, **asdict(parent)})
        # 将这一步的状态输出到终端。
        print(f"{group} generation {generation}: {entry['reason']}", flush=True)
    # 引用现有的 当前获准的父版本，将结果交回调用方。
    return parent


# 回滚只重设活动版本，不删除已有历史。
def rollback(directory, version):
    # 按 `directory / 'journal.json'` 计算，保存为完整轮次的可恢复日志。
    journal = directory / "journal.json"
    # 从既有归档读取数据，保存为从日志恢复的当前实验状态。
    state = read(journal)
    # 根据 `'initial' in state` 选择本步使用的值，保存为本组起始版本。
    initial = version_from(state["initial"]) if "initial" in state else BASELINE
    # 构造映射，保存为`candidates`。
    candidates = {initial.version: initial}
    # 逐项遍历`state['entries']`，当前项绑定到 `entry`。
    for entry in state["entries"]:
        # 检查 `entry['accepted']`，满足该条件才走这个分支。
        if entry["accepted"]:
            # 调用 `version_from` 处理本步数据，保存为尚未获准的候选。
            candidate = version_from(entry["candidate"])
            # 引用现有的 尚未获准的候选，保存为`candidates[candidate.version]`。
            candidates[candidate.version] = candidate
    # 检查 `version not in candidates`，满足该条件才走这个分支。
    if version not in candidates:
        # 抛出 `ValueError('Rollback target must be baseline or an accepted version hash')`，阻止无效输入继续进入后续流程。
        raise ValueError("Rollback target must be baseline or an accepted version hash")
    # 将本项记入有序记录。
    state.setdefault("rollbacks", []).append({"from": state["active"], "to": version})
    # 引用现有的 当前 Harness 版本，保存为`state['active']`。
    state["active"] = version
    # 将当前状态持久化到指定路径。
    save(journal, state)
    # 将当前状态持久化到指定路径。
    save(directory / "active.json", {"version": version, **asdict(candidates[version])})


# 脚本入口：集中读取参数、执行操作并给出运行结果。
def main():
    # 调用 `ArgumentParser` 处理本步数据，保存为命令行参数解析器。
    parser = ArgumentParser(description=__doc__)
    # 配置命令行选项 `'--provider'`。
    parser.add_argument("--provider", choices=("deepseek",), default="deepseek")
    # 配置命令行选项 `'--model'`。
    parser.add_argument("--model")
    # 配置命令行选项 `'--env-file'`。
    parser.add_argument("--env-file", type=Path)
    # 配置命令行选项 `'--image'`。
    parser.add_argument("--image", default="python:3.12-slim")
    # 配置命令行选项 `'--out'`。
    parser.add_argument("--out", type=Path, required=True)
    # 配置命令行选项 `'--rounds'`。
    parser.add_argument("--rounds", type=int, default=5)
    # 配置命令行选项 `'--resume'`。
    parser.add_argument("--resume", action="store_true")
    # 配置命令行选项 `'--rollback'`。
    parser.add_argument("--rollback", nargs=2, metavar=("GROUP", "VERSION"))
    # 解析并校验用户给出的命令行参数，保存为命令行解析得到的参数。
    args = parser.parse_args()
    # 调用 `args.out.resolve` 处理本步数据，保存为`root`。
    root = args.out.resolve()
    # 检查 `args.rollback`，满足该条件才走这个分支。
    if args.rollback:
        # 引用现有的 `args.rollback`，保存为`(group, version)`。
        group, version = args.rollback
        # 检查 `group not in GROUPS`，满足该条件才走这个分支。
        if group not in GROUPS:
            # 调用 `parser.error` 处理本步数据。
            parser.error("Invalid rollback group")
        # 调用 `rollback` 处理本步数据。
        rollback(root / group, version)
        # 结束当前调用，不再执行后续分支。
        return
    # 检查 `not 1 <= args.rounds <= 10`，满足该条件才走这个分支。
    if not 1 <= args.rounds <= 10:
        # 调用 `parser.error` 处理本步数据。
        parser.error("Rounds must be between 1 and 10")
    # 调用 `build_models` 处理本步数据，保存为`(model_name, model, _)`。
    model_name, model, _ = build_models(args)
    # 调用 `ToolContainer` 处理本步数据，保存为候选工具使用的隔离容器。
    container = ToolContainer(args.image)
    # 检查 `container.invoke('def run(payload): return payload', {'ok': True}) != {'ok': True}`，满足该条件才走这个分支。
    if container.invoke("def run(payload): return payload", {"ok": True}) != {"ok": True}:
        # 抛出 `RuntimeError('Container probe failed')`，阻止无效输入继续进入后续流程。
        raise RuntimeError("Container probe failed")
    # 创建本轮所需目录。
    root.mkdir(parents=True, exist_ok=args.resume)
    # 按记录的标识重建索引，保存为`files`。
    files = {name: root / f"{name}.sqlite" for name in ("development", "validation", "historical", "test")}
    # 按 `root / 'suites.json'` 计算，保存为`suites`。
    suites = root / "suites.json"
    # 按 `root / 'protocol.json'` 计算，保存为`manifest_path`。
    manifest_path = root / "protocol.json"
    # 检查 `args.resume`，满足该条件才走这个分支。
    if args.resume:
        # 从既有归档读取数据，保存为开发、验证和测试题分区。
        datasets = read(suites)
    # 前面的条件都不成立时，改走这里的备用路径。
    else:
        # 按 `root / 'fixture.sqlite'` 计算，保存为待校验或执行的源码。
        source = root / "fixture.sqlite"
        # 调用 `benchmark` 处理本步数据，保存为开发、验证和测试题分区。
        datasets = benchmark(source, stage_21=True)
        # 逐项遍历`files.items()`，当前项绑定到 `(split, file)`。
        for split, file in files.items():
            # 调用 `split_fixture` 处理本步数据。
            split_fixture(source, file, datasets[split])
        # 将当前状态持久化到指定路径。
        save(suites, datasets)
    # 组织 `model`、`image`、`rounds`、`fixtures`、`split_sha256` 字段，保存为冻结后用于核对复跑条件的协议快照。
    manifest = {**PROTOCOL, "model": model_name, "image": container.image, "rounds": args.rounds,
                # 填充 `fixtures`，让后续环节可以按名读取。
                "fixtures": {key: sha256(path.read_bytes()).hexdigest() for key, path in files.items()},
                # 填充 `split_sha256`，让后续环节可以按名读取。
                "split_sha256": sha256(suites.read_bytes()).hexdigest()}
    # 检查 `args.resume and read(manifest_path) != manifest`，满足该条件才走这个分支。
    if args.resume and read(manifest_path) != manifest:
        # 抛出 `ValueError('Resume requires the frozen experiment protocol and fixtures')`，阻止无效输入继续进入后续流程。
        raise ValueError("Resume requires the frozen experiment protocol and fixtures")
    # 将当前状态持久化到指定路径。
    save(manifest_path, manifest)
    # 按 `root / 'baseline-validation.json'` 计算，保存为`baseline_path`。
    baseline_path = root / "baseline-validation.json"
    # 检查 `args.resume and baseline_path.exists()`，满足该条件才走这个分支。
    if args.resume and baseline_path.exists():
        # 从既有归档读取数据，保存为本组起始版本。
        initial = read(baseline_path)
    # 前面的条件都不成立时，改走这里的备用路径。
    else:
        # 执行一批对照评估，保存为本组起始版本。
        initial = evaluate(model, BASELINE, files["validation"], datasets["validation"], container, 3)
        # 将当前状态持久化到指定路径。
        save(baseline_path, initial)
    # No experiment worker receives the historical or independent test cases or database.
    # 按记录的标识重建索引，保存为`development`。
    development = {key: datasets[key] for key in ("development", "validation")}
    # 按记录的标识重建索引，保存为`train_files`。
    train_files = {key: files[key] for key in development}
    # 用上下文管理器管理 `ThreadPoolExecutor(max_workers=4)` 的生命周期。
    with ThreadPoolExecutor(max_workers=4) as pool:
        # 按记录的标识重建索引，保存为`futures`。
        futures = {group: pool.submit(evolve_group, root/group, group, model, container, development,
                                     # 在当前多行表达式中加入 `train_files, initial, args.rounds) for group in GROUPS}`。
                                     train_files, initial, args.rounds) for group in GROUPS}
        # 组织 `baseline` 字段，保存为`versions`。
        versions = {"baseline": BASELINE, **{group: job.result() for group, job in futures.items()}}
    # 按记录的标识重建索引，保存为实验结束时锁定的版本。
    locked = {group: version.version for group, version in versions.items()}
    # 将当前状态持久化到指定路径。
    save(root / "locked.json", locked)
    # 构造映射，保存为`final`。
    final = {}
    # 逐项遍历`(('test', 3), ('historical', 2))`，当前项绑定到 `(split, repeats)`。
    for split, repeats in (("test", 3), ("historical", 2)):
        # 构造映射，保存为`cache`。
        cache = {}
        # 逐项遍历`versions.items()`，当前项绑定到 `(group, version)`。
        for group, version in versions.items():
            # 按 `root / f'{split}-{version.version}.json'` 计算，保存为`checkpoint`。
            checkpoint = root / f"{split}-{version.version}.json"
            # 检查 `version.version not in cache`，满足该条件才走这个分支。
            if version.version not in cache:
                # 根据 `args.resume and checkpoint.exists()` 选择本步使用的值，保存为`cache[version.version]`。
                cache[version.version] = read(checkpoint) if args.resume and checkpoint.exists() else (
                    # 在当前多行表达式中加入 `evaluate(model, version, files[split], datasets[split], container, repeats)`。
                    evaluate(model, version, files[split], datasets[split], container, repeats)
                # 结束当前多行结构。
                )
                # 将当前状态持久化到指定路径。
                save(checkpoint, cache[version.version])
        # 按记录的标识重建索引，保存为`final[split]`。
        final[split] = {group: cache[version.version] for group, version in versions.items()}
    # 将当前状态持久化到指定路径。
    save(root / "report.json", {"protocol": manifest, "versions": locked, "results": final,
                               # 填充 `metrics`，让后续环节可以按名读取。
                               "metrics": {split: {group: metrics(rows) for group, rows in result.items()}
                                           # 对多行推导式中的输入继续遍历或筛选。
                                           for split, result in final.items()}})
    # 将这一步的状态输出到终端。
    print(f"Stage 2.1 complete: {root / 'report.json'}", flush=True)


# 仅直接运行脚本时执行入口；模块被导入时不启动。
if __name__ == "__main__":
    # 调用 `main` 处理本步数据。
    main()
