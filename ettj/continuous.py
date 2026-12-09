# 压缩版工作台：仅投影发给模型的旧消息；保存草稿、授权版本与审计记录仍由宿主维护。
"""Compact Evolution context and keep candidate authorization bound to a version."""

# 引入 `json`，用于处理实验产物和工具的 JSON 数据。
import json
# 引入 `monotonic`，用于按单调时间计算耗时，不受系统校时影响。
from time import monotonic

# 引入 `AIMessage`，用于表示模型返回给 Agent 的消息。
from langchain_core.messages import AIMessage, ToolMessage
# 引入 `StructuredTool`，用于将带类型和文档说明的函数注册为模型工具。
from langchain_core.tools import StructuredTool

# 引入 `CandidateLab`，用于复用候选工作台的边界和生命周期。
from ettj.autonomous import (
    # 继续引入 `CandidateLab、MAX_DEV_RUNS、MAX_EDITS、MAX_MODEL_CALLS、MAX_MODEL_TOKENS`，供同一模块的后续步骤使用。
    CandidateLab, MAX_DEV_RUNS, MAX_EDITS, MAX_MODEL_CALLS, MAX_MODEL_TOKENS,
    # 继续引入 `MAX_SECONDS、MAX_TOOL_TESTS、limited_json`，供同一模块的后续步骤使用。
    MAX_SECONDS, MAX_TOOL_TESTS, limited_json,
# 结束当前多行结构。
)

# 只有这些观察工具的重复输出可以按相同工具名和内容合并。
OBSERVATIONS = {
    # 保留这段连续文本，它会与同一表达式的相邻片段拼接。
    "inspect_harness", "inspect_prompt", "inspect_skill", "inspect_tool", "inspect_runtime",
    # 保留这段连续文本，它会与同一表达式的相邻片段拼接。
    "inspect_sandbox", "inspect_trace", "inspect_evolution_history", "inspect_record",
# 结束当前多行结构。
}
# 列出预算临界时仍可能允许的三个决策动作。
DECISIONS = {"submit_candidate", "mark_candidate_ready", "discard_candidate"}


# 为模型构造精简视图同时保留工具调用配对；不改写审计原件。
def compact_history(messages, keep=5):
    # 保留原文档字符串；它也可能被工具接口用作模型可见说明。
    """Return a model-only projection without changing tool pairing or the audit log."""
    # 按 `len(messages) - keep` 计算，保存为新旧历史的分界位置。
    boundary = len(messages) - keep
    # 保存为定长组合，保存为`(projected, seen)`。
    projected, seen = [], set()
    # 保存为定长组合，保存为`(removed, duplicates)`。
    removed, duplicates = 0, 0
    # 逐项遍历`enumerate(messages)`，当前项绑定到 `(i, message)`。
    for i, message in enumerate(messages):
        # 引用现有的 `message`，保存为复制后用于模型视图的消息。
        replacement = message
        # 检查 `isinstance(message, ToolMessage) and i < boundary`，满足该条件才走这个分支。
        if isinstance(message, ToolMessage) and i < boundary:
            # 仅压缩边界之前的工具消息，最新消息保持原样。
            content = str(message.content)
            # 保存为定长组合，保存为`key`。
            key = (message.name, content)
            # 按 `key in seen and message.name in OBSERVATIONS` 计算，保存为这条观察是否已经出现过。
            duplicate = key in seen and message.name in OBSERVATIONS
            # 调用 `seen.add` 处理本步数据。
            seen.add(key)
            # 检查 `len(content) > 240 or duplicate`，满足该条件才走这个分支。
            if len(content) > 240 or duplicate:
                # A retrieved archive window is not a new archive. Pointing back to its
                # response ID encourages the model to open nested envelopes indefinitely.
                # 检查 `message.name == 'inspect_record'`，满足该条件才走这个分支。
                if message.name == "inspect_record":
                    # 计算 `f'Previously read record window: {content[:125]}'`，保存为替代旧消息正文的简短引用。
                    stub = f"Previously read record window: {content[:125]}"
                # 前面的条件都不成立时，改走这里的备用路径。
                else:
                    # 计算 `f'Observed via {message.name}: {content[:125]} [ref {message.tool_call_id}]'`，保存为替代旧消息正文的简短引用。
                    stub = f"Observed via {message.name}: {content[:125]} [ref {message.tool_call_id}]"
                # 检查 `duplicate`，满足该条件才走这个分支。
                if duplicate:
                    # 计算 `f'Duplicate observation from {message.name}; no new information.'`，保存为替代旧消息正文的简短引用。
                    stub = f"Duplicate observation from {message.name}; no new information."
                    # 复制工具消息，只替换正文，不改变调用 ID。
                    duplicates += 1
                # 在候选值中取上界，更新`removed`。
                removed += max(0, len(content) - len(stub))
                # 调用 `message.model_copy` 处理本步数据，保存为复制后用于模型视图的消息。
                replacement = message.model_copy(update={"content": stub})
        # 检查 `isinstance(message, AIMessage) and i < boundary and message.tool_calls`，满足该条件才走这个分支。
        elif isinstance(message, AIMessage) and i < boundary and message.tool_calls:
            # 汇集成列表，保存为已发出的模型调用数。
            calls = []
            # 长参数在模型视图中用归档 ID 替代，原始调用仍可按引用查回。
            for call in message.tool_calls:
                # 将对象序列化为 JSON 文本，保存为`raw`。
                raw = json.dumps(call["args"], ensure_ascii=False)
                # 检查 `len(raw) > 450`，满足该条件才走这个分支。
                if len(raw) > 450:
                    # 组织 `archived_call` 字段，保存为命令行解析得到的参数。
                    args = {"archived_call": call["id"]}
                    # 按 `len(raw) - len(json.dumps(args))` 计算，更新`removed`。
                    removed += len(raw) - len(json.dumps(args))
                    # 组织 `args` 字段，保存为一次模型工具调用。
                    call = {**call, "args": args}
                # 将本项记入有序记录。
                calls.append(call)
            # 清除供应商保留的旧工具参数副本，避免压缩后又被重复送给模型。
            extra = {key: value for key, value in message.additional_kwargs.items()
                     # 对多行推导式中的输入继续遍历或筛选。
                     if key != "tool_calls"}
            # 调用 `message.model_copy` 处理本步数据，保存为复制后用于模型视图的消息。
            replacement = message.model_copy(update={"tool_calls": calls, "additional_kwargs": extra})
        # 将本项记入有序记录。
        projected.append(replacement)
    # 保存为定长组合，将结果交回调用方。
    return projected, {"removed_chars": removed, "duplicate_observations": duplicates}


# 在原始工作台上加草稿快照、版本级授权和按需回查。
class Workspace(CandidateLab):
    # 初始化本对象持有的依赖及跨步骤复用的状态。
    def __init__(self, *args):
        # 调用 `super().__init__` 处理本步数据。
        super().__init__(*args)
        # 构造映射，保存为按版本标识索引的不可变草稿。
        self.snapshots = {}
        # 初始化为未设置，保存为授权自动移交的确切版本。
        self.authorized = None
        # 构造映射，保存为供按引用回查的完整记录。
        self.records = {}
        # 调用 `set` 处理本步数据，保存为`read_windows`。
        self.read_windows = set()
        # 组织 `model_calls`、`tokens` 字段，保存为`budget`。
        self.budget = {"model_calls": 0, "tokens": 0}

    # 封装 `budget_view` 对应的职责。
    def budget_view(self):
        # 按 `monotonic() - self.started` 计算，保存为从本轮启动以来的耗时。
        elapsed = monotonic() - self.started
        # 组织 `model_calls`、`tokens`、`edits`、`tool_tests`、`development_retests` 等字段，将结果交回调用方。
        return {
            # 填充 `model_calls`，让后续环节可以按名读取。
            "model_calls": max(0, MAX_MODEL_CALLS - self.budget["model_calls"]),
            # 填充 `tokens`，让后续环节可以按名读取。
            "tokens": max(0, MAX_MODEL_TOKENS - self.budget["tokens"]),
            # 填充 `edits`，让后续环节可以按名读取。
            "edits": MAX_EDITS - self.edits, "tool_tests": MAX_TOOL_TESTS - self.tool_tests,
            # 填充 `development_retests`，让后续环节可以按名读取。
            "development_retests": MAX_DEV_RUNS - self.dev_runs,
            # 填充 `elapsed_seconds`，让后续环节可以按名读取。
            "elapsed_seconds": round(elapsed, 2), "seconds_remaining": round(max(0, MAX_SECONDS - elapsed), 2),
            # 填充 `candidate`，让后续环节可以按名读取。
            "candidate": self.candidate.version if self.candidate else None,
            # 填充 `authorized`，让后续环节可以按名读取。
            "authorized": self.authorized.version if self.authorized else None,
            # 填充 `tested_tools`，让后续环节可以按名读取。
            "tested_tools": [
                # 在当前多行表达式中加入 `name for name, _, source in self.changed_tools() if (name, source) in self.passed`。
                name for name, _, source in self.changed_tools() if (name, source) in self.passed
            # 结束当前多行结构，随后继续同一表达式。
            ],
        # 结束当前多行结构。
        }

    # 授权绑定通过资格校验时的确切版本，而不是将来可能被编辑的草稿。
    def mark_ready(self):
        # 把可能失败的操作放入显式异常处理范围。
        try:
            # 调用 `self.guard` 处理本步数据。
            self.guard()
            # 调用 `self.eligible` 处理本步数据，保存为授权自动移交的确切版本。
            self.authorized = self.eligible(self.candidate)
            # 引用现有的 授权自动移交的确切版本，保存为`snapshots[self.authorized.version]`。
            self.snapshots[self.authorized.version] = self.authorized
            # 调用 `self.event` 处理本步数据。
            self.event("mark_candidate_ready", "ok", version=self.authorized.version)
            # 计算 `f'Authorized exact version {self.authorized.version}'`，将结果交回调用方。
            return f"Authorized exact version {self.authorized.version}"
        # 捕获 `ValueError`，进入本地错误处理。
        except ValueError as exc:
            # 调用 `self.event` 处理本步数据。
            self.event("mark_candidate_ready", "failed", error=str(exc))
            # 计算 `f'Not authorized: {exc}'`，将结果交回调用方。
            return f"Not authorized: {exc}"

    # 未主动提交、但已经授权的快照才可能在结束时自动交接。
    def handoff(self):
        # 检查 `self.submitted is None and self.authorized is not None`，满足该条件才走这个分支。
        if self.submitted is None and self.authorized is not None:
            # 把可能失败的操作放入显式异常处理范围。
            try:
                # 调用 `self.eligible` 处理本步数据，保存为交给宿主正式评估的版本。
                self.submitted = self.eligible(self.authorized)
                # 调用 `self.event` 处理本步数据。
                self.event("authorized_handoff", "ok", version=self.submitted.version)
            # 捕获 `ValueError`，进入本地错误处理。
            except ValueError as exc:
                # 调用 `self.event` 处理本步数据。
                self.event("authorized_handoff", "failed", error=str(exc))

    # 恢复草稿不隐式改动当前自动移交授权。
    def restore(self, version):
        # 把可能失败的操作放入显式异常处理范围。
        try:
            # 调用 `self.guard` 处理本步数据。
            self.guard()
            # 从 `self.snapshots` 提取 `version` 对应的数据，保存为尚未获准的候选。
            self.candidate = self.snapshots[version]
            # 调用 `self.event` 处理本步数据。
            self.event("restore_candidate", "ok", version=version)
            # 计算 `f'Restored {version}'`，将结果交回调用方。
            return f"Restored {version}"
        # 捕获 `(KeyError, ValueError)`，进入本地错误处理。
        except (KeyError, ValueError):
            # 设为初始值 `'Unknown snapshot or generation closed'`，将结果交回调用方。
            return "Unknown snapshot or generation closed"

    # 封装 `tools` 对应的职责。
    def tools(self):
        # 按记录的标识重建索引，保存为`base`。
        base = {tool.name: tool for tool in super().tools()}
        # 从 `base` 提取 `'inspect_tool'` 对应的数据，保存为`original_tool`。
        original_tool = base["inspect_tool"]
        # 从 `base` 提取 `'inspect_trace'` 对应的数据，保存为`original_trace`。
        original_trace = base["inspect_trace"]

        # 检查`harness`。
        def inspect_harness() -> str:
            # 保留原文档字符串；它也可能被工具接口用作模型可见说明。
            """List candidate state, component names, and development case IDs."""
            # 序列化并限制模型看到的正文长度，将结果交回调用方。
            return limited_json({
                # 填充 `version`，让后续环节可以按名读取。
                "version": self.current.version, "scope": self.group,
                # 填充 `skills`，让后续环节可以按名读取。
                "skills": [{"name": name, "summary": " ".join(text.splitlines()[:2])[:100]}
                           # 对多行推导式中的输入继续遍历或筛选。
                           for name, text in self.current.skills],
                # 填充 `tools`，让后续环节可以按名读取。
                "tools": [{"name": "query", "summary": "read-only SQL"}] + [
                    # 在当前多行表达式中加入 `{"name": name, "summary": text[:100]} for name, text, _ in self.current.tools`。
                    {"name": name, "summary": text[:100]} for name, text, _ in self.current.tools
                # 结束当前多行结构，随后继续同一表达式。
                ],
                # 填充 `development_ids`，让后续环节可以按名读取。
                "development_ids": list(self.cases),
                # 填充 `workspace`，让后续环节可以按名读取。
                "workspace": self.budget_view(),
            # 结束当前多行结构。
            })

        # 检查供模型选择的工具；输入为 `name`、`include_source`。
        def inspect_tool(name: str, include_source: bool = False) -> str:
            # 保留原文档字符串；它也可能被工具接口用作模型可见说明。
            """Read a selected interface; request source only when needed."""
            # 检查 `name in {'query', 'read_skill'} or include_source`，满足该条件才走这个分支。
            if name in {"query", "read_skill"} or include_source:
                # 向下游发起当前调用，将结果交回调用方。
                return original_tool.invoke({"name": name})
            # 调用 `next` 处理本步数据，保存为本轮待归档的记录。
            entry = next((item for item in self.current.tools if item[0] == name), None)
            # 序列化并限制模型看到的正文长度，将结果交回调用方。
            return limited_json({"name": name, "description": entry[1] if entry else None,
                                 # 填充 `signature`，让后续环节可以按名读取。
                                 "signature": "run(payload: dict) returns a JSON value"})

        # 检查`trace`；输入为 `case_id`、`summary_only`。
        def inspect_trace(case_id: str, summary_only: bool = True) -> str:
            # 保留原文档字符串；它也可能被工具接口用作模型可见说明。
            """Read a development case summary or its last relevant SQL results."""
            # 按键读取数据，缺失时采用默认值，保存为`row`。
            row = self.traces.get(case_id)
            # 检查 `row is None`，满足该条件才走这个分支。
            if row is None:
                # 设为初始值 `'Unknown development case'`，将结果交回调用方。
                return "Unknown development case"
            # 检查 `not summary_only`，满足该条件才走这个分支。
            if not summary_only:
                # 向下游发起当前调用，将结果交回调用方。
                return original_trace.invoke({"case_id": case_id})
            # 序列化并限制模型看到的正文长度，将结果交回调用方。
            return limited_json({key: row.get(key) for key in ("id", "question", "correct", "answer")})

        # 按 ID 和字符偏移读取已有归档，避免反复展开整个历史。
        def inspect_record(reference: str, offset: int = 0) -> str:
            # 保留原文档字符串；它也可能被工具接口用作模型可见说明。
            """Read a window from an archived call, tool response, or complete development trace by ID."""
            # 按键读取数据，缺失时采用默认值，保存为`item`。
            item = self.records.get(reference, self.traces.get(reference))
            # 检查 `item is None or offset < 0`，满足该条件才走这个分支。
            if item is None or offset < 0:
                # 设为初始值 `'Unknown record or invalid offset'`，将结果交回调用方。
                return "Unknown record or invalid offset"
            # 保存为定长组合，保存为当前读取或执行的有限窗口。
            window = (reference, offset)
            # 检查 `window in self.read_windows`，满足该条件才走这个分支。
            if window in self.read_windows:
                # 同一个窗口已经读过时不再次返回完整内容。
                return "This exact window was already read. Request another offset only if needed."
            # 调用 `self.read_windows.add` 处理本步数据。
            self.read_windows.add(window)
            # 将对象序列化为 JSON 文本，保存为供输出、解析或归档的文本。
            text = json.dumps(item, ensure_ascii=False)
            # 序列化并限制模型看到的正文长度，将结果交回调用方。
            return limited_json({"reference": reference, "content": text[offset:offset + 1200],
                                 # 填充 `next`，让后续环节可以按名读取。
                                 "next": offset + 1200 if len(text) > offset + 1200 else None})

        # 保存尚未获准的候选。
        def save_candidate() -> str:
            # 保留原文档字符串；它也可能被工具接口用作模型可见说明。
            """Save the current draft and return its immutable version ID."""
            # 把可能失败的操作放入显式异常处理范围。
            try:
                # 调用 `self.guard` 处理本步数据。
                self.guard()
            # 捕获 `ValueError`，进入本地错误处理。
            except ValueError as exc:
                # 调用 `str` 处理本步数据，将结果交回调用方。
                return str(exc)
            # 检查 `self.candidate is None`，满足该条件才走这个分支。
            if self.candidate is None:
                # 设为初始值 `'No draft'`，将结果交回调用方。
                return "No draft"
            # 引用现有的 尚未获准的候选，保存为`snapshots[self.candidate.version]`。
            self.snapshots[self.candidate.version] = self.candidate
            # 调用 `self.event` 处理本步数据。
            self.event("save_candidate", "ok", version=self.candidate.version)
            # 引用现有的 `candidate.version`，将结果交回调用方。
            return self.candidate.version

        # 封装 `restore_candidate` 对应的职责；输入为 当前 Harness 版本。
        def restore_candidate(version: str) -> str:
            # 保留原文档字符串；它也可能被工具接口用作模型可见说明。
            """Restore a previously saved draft without changing its authorization."""
            # 调用 `self.restore` 处理本步数据，将结果交回调用方。
            return self.restore(version)

        # 放弃当前草稿，并撤销之前允许自动交接的授权。
        def discard_candidate() -> str:
            # 保留原文档字符串；它也可能被工具接口用作模型可见说明。
            """Abandon the current draft and revoke any pending handoff authorization."""
            # 把可能失败的操作放入显式异常处理范围。
            try:
                # 调用 `self.guard` 处理本步数据。
                self.guard()
            # 捕获 `ValueError`，进入本地错误处理。
            except ValueError as exc:
                # 调用 `str` 处理本步数据，将结果交回调用方。
                return str(exc)
            # 初始化为未设置，保存为授权自动移交的确切版本、尚未获准的候选。
            self.authorized = self.candidate = None
            # 调用 `self.event` 处理本步数据。
            self.event("discard_candidate", "ok")
            # 设为初始值 `'Draft and pending authorization discarded'`，将结果交回调用方。
            return "Draft and pending authorization discarded"

        # 检查`diff`。
        def inspect_diff() -> str:
            # 保留原文档字符串；它也可能被工具接口用作模型可见说明。
            """See which components changed, plus Prompt lengths and available snapshots."""
            # 封装 `delta` 对应的职责；输入为 父版本对应的验证记录、候选版本对应的验证记录。
            def delta(before, after):
                # 组织 `added`、`removed`、`changed` 字段，将结果交回调用方。
                return {"added": sorted(after.keys() - before.keys()),
                        # 填充 `removed`，让后续环节可以按名读取。
                        "removed": sorted(before.keys() - after.keys()),
                        # 填充 `changed`，让后续环节可以按名读取。
                        "changed": sorted(k for k in before.keys() & after.keys() if before[k] != after[k])}
            # 序列化并限制模型看到的正文长度，将结果交回调用方。
            return limited_json({
                # 填充 `prompt`，让后续环节可以按名读取。
                "prompt": {"changed": self.current.prompt != self.parent.prompt,
                           # 填充 `before`，让后续环节可以按名读取。
                           "before": len(self.parent.prompt), "after": len(self.current.prompt)},
                # 填充 `skills`，让后续环节可以按名读取。
                "skills": delta(dict(self.parent.skills), dict(self.current.skills)),
                # 填充 `tools`，让后续环节可以按名读取。
                "tools": delta({item[0]: item[1:] for item in self.parent.tools},
                               # 在当前多行表达式中加入 `{item[0]: item[1:] for item in self.current.tools})`。
                               {item[0]: item[1:] for item in self.current.tools}),
                # 填充 `snapshots`，让后续环节可以按名读取。
                "snapshots": list(self.snapshots),
            # 结束当前多行结构。
            })

        # 检查`budget`。
        def inspect_budget() -> str:
            # 保留原文档字符串；它也可能被工具接口用作模型可见说明。
            """Check remaining budget, current version, tool tests and handoff authorization."""
            # 序列化并限制模型看到的正文长度，将结果交回调用方。
            return limited_json(self.budget_view())

        # 封装 `mark_candidate_ready` 对应的职责。
        def mark_candidate_ready() -> str:
            # 保留原文档字符串；它也可能被工具接口用作模型可见说明。
            """Authorize the current tested version for independent evaluation at the end of this generation."""
            # 调用 `self.mark_ready` 处理本步数据，将结果交回调用方。
            return self.mark_ready()

        # 逐项遍历`(inspect_harness, inspect_tool, inspect_trace, inspect_record, save_candidate, restore_candidate, discard_candidate, inspect_diff, inspect_budget, mark_candidate_ready)`，当前项绑定到 `function`。
        for function in (inspect_harness, inspect_tool, inspect_trace, inspect_record, save_candidate,
                         # 在当前多行表达式中加入 `restore_candidate, discard_candidate, inspect_diff, inspect_budget`。
                         restore_candidate, discard_candidate, inspect_diff, inspect_budget,
                         # 在当前多行表达式中加入 `mark_candidate_ready):`。
                         mark_candidate_ready):
            # 调用 `StructuredTool.from_function` 处理本步数据，保存为`base[function.__name__]`。
            base[function.__name__] = StructuredTool.from_function(function)
        # 调用 `list` 处理本步数据，将结果交回调用方。
        return list(base.values())


# 使用预先定义的阈值，严格比较同一组验证尝试。
def promotion_decision(parent, child, policy):
    # 保留原文档字符串；它也可能被工具接口用作模型可见说明。
    """Apply preregistered engineering thresholds to identical validation attempts."""
    # 检查 `[row['id'] for row in parent] != [row['id'] for row in child] or not parent`，满足该条件才走这个分支。
    if [row["id"] for row in parent] != [row["id"] for row in child] or not parent:
        # 抛出 `ValueError('Identical, nonempty matched attempts required')`，阻止无效输入继续进入后续流程。
        raise ValueError("Identical, nonempty matched attempts required")
    # 统计集合或文本大小，保存为`n`。
    n = len(parent)
    # 按 `sum((row['correct'] for row in child)) - sum((row['correct'] for row in parent))` 计算，保存为`change`。
    change = sum(row["correct"] for row in child) - sum(row["correct"] for row in parent)
    # 至少净增五个百分点时走准确率路径。
    if change * 100 >= 5 * n:
        # 设为初始值 `'accuracy'`，将结果交回调用方。
        return "accuracy"

    # 封装 `token_count` 对应的职责；输入为 本次查询或评估返回的记录。
    def token_count(rows):
        # 累加各条记录的可加数值，将结果交回调用方。
        return sum((msg.get("usage_metadata") or {}).get("total_tokens", 0)
                   # 对多行推导式中的输入继续遍历或筛选。
                   for row in rows for msg in row["messages"])

    # 至少节省 15% 才计作有效效率收益。
    def savings(before, after):
        # 按 `before > 0 and after <= 0.85 * before` 计算，将结果交回调用方。
        return before > 0 and after <= 0.85 * before

    # 多目标策略仅允许至多两个百分点退化，同时要求用量或耗时降低。
    if policy == "multi" and change * 100 >= -2 * n and (
        # 在当前多行表达式中加入 `savings(token_count(parent), token_count(child))`。
        savings(token_count(parent), token_count(child))
        # 将 `savings(sum(row["seconds"] for row in parent), sum(row["seconds"] for row in child))` 纳入同一个判断。
        or savings(sum(row["seconds"] for row in parent), sum(row["seconds"] for row in child))
    # 结束当前多行结构。
    ):
        # 设为初始值 `'efficiency'`，将结果交回调用方。
        return "efficiency"
    # 初始化为未设置，将结果交回调用方。
    return None
