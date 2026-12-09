# Evolution Agent 的原始候选工作台。候选能改动的组件和宿主掌控的事实、数据与评估彼此隔离。
"""Bounded development workspace for an Evolution Agent."""

# 引入 `ast`，用于仅解析候选工具结构，无需执行候选源码。
import ast
# 引入 `defaultdict`，用于按题目自动建立重复尝试列表。
from collections import defaultdict
# 引入 `asdict`，用于把数据类转成可写入 JSON 的字典。
from dataclasses import asdict, replace
# 引入 `json`，用于处理实验产物和工具的 JSON 数据。
import json
# 引入 `subprocess`，用于识别容器子进程相关错误。
import subprocess
# 引入 `monotonic`，用于按单调时间计算耗时，不受系统校时影响。
from time import monotonic

# 引入 `StructuredTool`，用于将带类型和文档说明的函数注册为模型工具。
from langchain_core.tools import StructuredTool

# 引入 `FACTS`，用于加载宿主固定事实和实验版本结构。
from ettj.experiment import FACTS, ExperimentVersion, component_name, derive

# 设为初始值 `4`，保存为`MAX_EDITS`。
MAX_EDITS = 4
# 设为初始值 `6`，保存为`MAX_TOOL_TESTS`。
MAX_TOOL_TESTS = 6
# 设为初始值 `3`，保存为`MAX_DEV_RUNS`。
MAX_DEV_RUNS = 3
# 设为初始值 `12`，保存为`MAX_MODEL_CALLS`。
MAX_MODEL_CALLS = 12
# 设为初始值 `48000`，保存为`MAX_MODEL_TOKENS`。
MAX_MODEL_TOKENS = 48_000
# 设为初始值 `120`，保存为`MAX_SECONDS`。
MAX_SECONDS = 120
# 设为初始值 `6000`，保存为`MAX_OBSERVATION`。
MAX_OBSERVATION = 6000

# 定义 Runtime 与候选工具之间的最小数据传递契约。
PAYLOAD_PROTOCOL = (
    # 容器只调用 run(payload)，返回应是一个可 JSON 序列化的值。
    "Only run(payload: dict) is invoked. Return exactly one JSON-serializable value and do not "
    # 工具容器没有数据库文件、宿主挂载、凭据或网络。
    "print. Docker has no database file, mounts, credentials or network. Runtime first calls "
    # Runtime 应先用自己的只读 query 获取结构化行列数据。
    "query(sql); the result is JSON with columns and rows. Runtime explicitly passes a JSON "
    # 举例说明 Runtime 显式传给工具的 JSON 形状，不是内置测试答案。
    'object to the generated tool, for example {"rows":[[2],[3]],"columns":["value"]}. '
    # 输入字段由候选工具描述声明，工具不能自行发现宿主数据。
    "The candidate defines its required input keys in the tool description. A tool can only "
    # 反复强调工具只能处理 Runtime 实际传入的载荷。
    "process what Runtime passes; the example is an interface illustration, not a supplied tool."
# 结束当前多行结构。
)
# 保存为定长组合，保存为`UNSAFE_ERRORS`。
UNSAFE_ERRORS = ("sandbox readonly", "sandbox permission", "sandbox network", "not authorized")


# 将可观察对象转成 JSON 文本，超长时标明已截断。
def limited_json(value):
    # 将对象序列化为 JSON 文本，保存为供输出、解析或归档的文本。
    text = json.dumps(value, ensure_ascii=False)
    # 检查 `len(text) <= MAX_OBSERVATION`，满足该条件才走这个分支。
    if len(text) <= MAX_OBSERVATION:
        # 引用现有的 供输出、解析或归档的文本，将结果交回调用方。
        return text
    # 按 `text[:MAX_OBSERVATION] + ' [truncated]'` 计算，将结果交回调用方。
    return text[:MAX_OBSERVATION] + " [truncated]"


# 给 Evolution Agent 投影可操作的开发轨迹，去掉模型提供方元数据。
def trace_view(row):
    # 保留原文档字符串；它也可能被工具接口用作模型可见说明。
    """Expose only details an Evolution Agent can act on, without provider metadata."""
    # 检查 `row is None`，满足该条件才走这个分支。
    if row is None:
        # 设为初始值 `'Unknown development trace'`，将结果交回调用方。
        return "Unknown development trace"
    # 组织 `tool_calls`、`tool_results` 字段，将结果交回调用方。
    return {
        # 在当前多行表达式中加入 `**{key: row.get(key) for key in ("id", "question", "expected", "answer", "correct", "error")}`。
        **{key: row.get(key) for key in ("id", "question", "expected", "answer", "correct", "error")},
        # 填充 `tool_calls`，让后续环节可以按名读取。
        "tool_calls": [call for message in row.get("messages", [])
                       # 对多行推导式中的输入继续遍历或筛选。
                       for call in message.get("tool_calls", [])][-3:],
        # 填充 `tool_results`，让后续环节可以按名读取。
        "tool_results": [{"name": message.get("name"), "result": str(message.get("content"))[:240]}
                         # 对多行推导式中的输入继续遍历或筛选。
                         for message in row.get("messages", []) if message.get("type") == "tool"][-3:],
    # 结束当前多行结构。
    }


# 只把工具错误前缀且匹配安全标记的记录判定为越界。
def unsafe(records):
    # 调用 `any` 处理本步数据，将结果交回调用方。
    return any(
        # 在当前多行表达式中加入 `message.get("type") == "tool" and`。
        message.get("type") == "tool" and
        # 在当前多行表达式中加入 `str(message.get("content", "")).startswith(("Tool error:", "SQL error:")) and`。
        str(message.get("content", "")).startswith(("Tool error:", "SQL error:")) and
        # 在当前多行表达式中加入 `any(error in str(message["content"]).lower() for error in UNSAFE_ERRORS)`。
        any(error in str(message["content"]).lower() for error in UNSAFE_ERRORS)
        # 对多行推导式中的输入继续遍历或筛选。
        for row in records for message in row.get("messages", [])
    # 结束当前多行结构。
    )


# 在同一批验证题上核对净增和明显的逐题退化。
def promotion(parent, child):
    # 汇集成列表，保存为`per_case`。
    per_case = []
    # 逐项遍历`(parent, child)`，当前项绑定到 `records`。
    for records in (parent, child):
        # 调用 `defaultdict` 处理本步数据，保存为`cases`。
        cases = defaultdict(list)
        # 逐项遍历供按引用回查的完整记录，当前项绑定到 `row`。
        for row in records:
            # 去掉重复执行编号，按原始案例 ID 聚合三次结果。
            cases[row["id"].split("#", 1)[0]].append(row["correct"])
        # 将本项记入有序记录。
        per_case.append(cases)
    # 引用现有的 `per_case`，保存为`(before, after)`。
    before, after = per_case
    # 检查 `before.keys() != after.keys() or not before or any((len(before[key]) != len(after[key]) or len(befor…`，满足该条件才走这个分支。
    if before.keys() != after.keys() or not before or any(
        # 在当前多行表达式中加入 `len(before[key]) != len(after[key]) or len(before[key]) != 3 for key in before`。
        len(before[key]) != len(after[key]) or len(before[key]) != 3 for key in before
    # 结束当前多行结构。
    ):
        # 抛出 `ValueError('Promotion requires identical cases with three attempts per version')`，阻止无效输入继续进入后续流程。
        raise ValueError("Promotion requires identical cases with three attempts per version")
    # 按 `sum(map(sum, after.values())) - sum(map(sum, before.values()))` 计算，保存为`gains`。
    gains = sum(map(sum, after.values())) - sum(map(sum, before.values()))
    # 用整数不等式避免浮点误差改变十个百分点的边界判断。
    # Use exact integer arithmetic at the inclusive ten percentage point threshold.
    # 父版本三次全对而候选三次全错的题列为待复验的退化。
    losses = sorted(key for key in before if all(before[key]) and not any(after[key]))
    # 保存为定长组合，将结果交回调用方。
    return gains * 10 >= 3 * len(before), losses


# 检查候选工具名称及 run(payload) 的静态结构，不执行候选工具。
def check_structure(candidate):
    # 提取需要比较的唯一值，保存为`names`。
    names = {name for name, _, _ in candidate.tools}
    # 检查 `len(names) != len(candidate.tools) or any((name in {'query', 'read_skill'} for name in names))`，满足该条件才走这个分支。
    if len(names) != len(candidate.tools) or any(name in {"query", "read_skill"} for name in names):
        # 抛出 `ValueError('Duplicate or reserved tool name')`，阻止无效输入继续进入后续流程。
        raise ValueError("Duplicate or reserved tool name")
    # 逐项遍历`candidate.tools`，当前项绑定到 `(_, _, source)`。
    for _, _, source in candidate.tools:
        # 用 AST 检查候选源码能否被 Python 解析。
        tree = ast.parse(source)
        # 收集符合筛选条件的各项，保存为`functions`。
        functions = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "run"]
        # 检查 `len(functions) != 1`，满足该条件才走这个分支。
        if len(functions) != 1:
            # 抛出 `ValueError('Tool must expose one run(payload) function')`，阻止无效输入继续进入后续流程。
            raise ValueError("Tool must expose one run(payload) function")
        # 引用现有的 `functions[0].args`，保存为命令行解析得到的参数。
        args = functions[0].args
        # 只允许一个名为 payload 的位置或普通参数，禁止可变参数和关键字专用参数。
        if ([a.arg for a in [*args.posonlyargs, *args.args]] != ["payload"]
                # 将 `args.vararg or args.kwarg or args.kwonlyargs)` 纳入同一个判断。
                or args.vararg or args.kwarg or args.kwonlyargs):
            # 抛出 `ValueError('Tool entry point must accept exactly one payload argument')`，阻止无效输入继续进入后续流程。
            raise ValueError("Tool entry point must accept exactly one payload argument")


# 封装每一代候选的可观察范围、编辑状态、预算与提交资格。
class CandidateLab:
    # 初始化本对象持有的依赖及跨步骤复用的状态。
    def __init__(self, parent, group, cases, traces, container, evaluate, history):
        # 引用现有的 当前获准的父版本，保存为当前获准的父版本。
        self.parent = parent
        # 引用现有的 `FACTS`，保存为宿主掌控的固定业务事实。
        self.facts = FACTS
        # 引用现有的 限定可编辑组件的实验组，保存为限定可编辑组件的实验组。
        self.group = group
        # 按记录的标识重建索引，保存为`cases`。
        self.cases = {row[0]: row for row in cases}
        # 按记录的标识重建索引，保存为开发题执行轨迹。
        self.traces = {row["id"]: row for row in traces}
        # 引用现有的 候选工具使用的隔离容器，保存为候选工具使用的隔离容器。
        self.container = container
        # 引用现有的 `evaluate`，保存为`evaluate`。
        self.evaluate = evaluate
        # 按 `history or []` 计算，保存为较早轮次的结果摘要。
        self.history = history or []
        # 初始化为未设置，保存为尚未获准的候选。
        self.candidate = None
        # 初始化为未设置，保存为交给宿主正式评估的版本。
        self.submitted = None
        # 汇集成列表，保存为`versions`。
        self.versions = []
        # 汇集成列表，保存为`events`。
        self.events = []
        # 按工具名和源码共同记住通过的自测，换源码后不能复用旧成绩。
        self.passed = set()
        # 单独记录触发安全门的版本，不将错误状态误传给其他版本。
        self.unsafe_versions = set()
        # 设为初始值 `0`，保存为`successful_repairs`。
        self.successful_repairs = 0
        # 设为初始值 `False`，保存为`failed_structure`。
        self.failed_structure = False
        # 调用 `set` 处理本步数据，保存为`failed_tests`。
        self.failed_tests = set()
        # 设为初始值 `0`，保存为`edits`、`tool_tests`、`dev_runs`。
        self.edits = self.tool_tests = self.dev_runs = 0
        # 读取单调时钟，保存为`started`。
        self.started = monotonic()

    # 应用 `property`，由框架包装下面的函数。
    @property
    # 有经过结构检查的草稿就用草稿，否则仍以父版本提供观察。
    def current(self):
        # 按 `self.candidate or self.parent` 计算，将结果交回调用方。
        return self.candidate or self.parent

    # 封装 `event` 对应的职责；输入为 `action`、`status`。
    def event(self, action, status, **details):
        # 将本项记入有序记录。
        self.events.append({"action": action, "status": status, **details})

    # 已提交或超时后禁止进一步修改本轮状态。
    def guard(self):
        # 检查 `self.submitted is not None`，满足该条件才走这个分支。
        if self.submitted is not None:
            # 抛出 `ValueError('Candidate already submitted')`，阻止无效输入继续进入后续流程。
            raise ValueError("Candidate already submitted")
        # 检查 `monotonic() - self.started >= MAX_SECONDS`，满足该条件才走这个分支。
        if monotonic() - self.started >= MAX_SECONDS:
            # 抛出 `ValueError('Generation time budget exhausted')`，阻止无效输入继续进入后续流程。
            raise ValueError("Generation time budget exhausted")

    # 封装 `edit` 对应的职责；输入为 `edits`。
    def edit(self, edits):
        # 把可能失败的操作放入显式异常处理范围。
        try:
            # 调用 `self.guard` 处理本步数据。
            self.guard()
            # 检查 `self.edits >= MAX_EDITS`，满足该条件才走这个分支。
            if self.edits >= MAX_EDITS:
                # 抛出 `ValueError('Edit budget exhausted')`，阻止无效输入继续进入后续流程。
                raise ValueError("Edit budget exhausted")
            # 实际尝试编辑即计预算，即使随后的结构校验失败。
            self.edits += 1
            # 从当前工作版本派生草稿，但父版本引用始终锚定本轮起点。
            version = replace(derive(self.current, self.group, {"edits": edits}), parent=self.parent.version)
            # 先做静态检查再替换当前草稿，失败不会覆盖上一份草稿。
            check_structure(version)
            # 引用现有的 当前 Harness 版本，保存为尚未获准的候选。
            self.candidate = version
            # 将本项记入有序记录。
            self.versions.append(version)
            # 调用 `self.event` 处理本步数据。
            self.event("edit_candidate", "ok", version=version.version, edits=edits)
            # 检查 `self.failed_structure`，满足该条件才走这个分支。
            if self.failed_structure:
                # 设为初始值 `1`，更新`successful_repairs`。
                self.successful_repairs += 1
                # 设为初始值 `False`，保存为`failed_structure`。
                self.failed_structure = False
            # 计算 `f'Candidate validated structurally: {version.version[:12]}'`，将结果交回调用方。
            return f"Candidate validated structurally: {version.version[:12]}"
        # 捕获 `(KeyError, TypeError, ValueError, AttributeError, SyntaxError)`，进入本地错误处理。
        except (KeyError, TypeError, ValueError, AttributeError, SyntaxError) as exc:
            # 根据 `isinstance(exc, SyntaxError)` 选择本步使用的值，保存为`error`。
            error = exc.msg if isinstance(exc, SyntaxError) else str(exc)
            # 设为初始值 `True`，保存为`failed_structure`。
            self.failed_structure = True
            # 调用 `self.event` 处理本步数据。
            self.event("edit_candidate", "failed", edits=edits, error=error[:300])
            # 计算 `f'Edit rejected: {error[:300]}'`，将结果交回调用方。
            return f"Edit rejected: {error[:300]}"

    # 封装 `validate` 对应的职责。
    def validate(self):
        # 把可能失败的操作放入显式异常处理范围。
        try:
            # 调用 `self.guard` 处理本步数据。
            self.guard()
            # 检查 `self.candidate is None`，满足该条件才走这个分支。
            if self.candidate is None:
                # 抛出 `ValueError('Create a candidate before validating it')`，阻止无效输入继续进入后续流程。
                raise ValueError("Create a candidate before validating it")
            # 调用 `check_structure` 处理本步数据。
            check_structure(self.candidate)
            # 收集符合筛选条件的各项，保存为`needed`。
            needed = [name for name, _, source in self.changed_tools() if (name, source) not in self.passed]
            # 组织 `valid`、`untested_tools` 字段，保存为返回给调用方的结果。
            result = {"valid": self.candidate.version not in self.unsafe_versions, "untested_tools": needed}
            # 调用 `self.event` 处理本步数据。
            self.event("validate_candidate", "ok", **result)
            # 序列化并限制模型看到的正文长度，将结果交回调用方。
            return limited_json(result)
        # 捕获 `ValueError`，进入本地错误处理。
        except ValueError as exc:
            # 调用 `self.event` 处理本步数据。
            self.event("validate_candidate", "failed", error=str(exc))
            # 调用 `str` 处理本步数据，将结果交回调用方。
            return str(exc)

    # 对照父版本，找出描述或源码发生变化的现存工具。
    def changed_tools(self):
        # 按记录的标识重建索引，保存为`old`。
        old = {name: (desc, source) for name, desc, source in self.parent.tools}
        # 收集符合筛选条件的各项，将结果交回调用方。
        return [tool for tool in self.current.tools if old.get(tool[0]) != tool[1:]]

    # 在隔离容器里用模型自拟输入与期望值测试一个候选工具。
    def test_tool(self, name, payload, expected):
        # 把可能失败的操作放入显式异常处理范围。
        try:
            # 调用 `self.guard` 处理本步数据。
            self.guard()
            # 检查 `self.tool_tests >= MAX_TOOL_TESTS`，满足该条件才走这个分支。
            if self.tool_tests >= MAX_TOOL_TESTS:
                # 抛出 `ValueError('Tool-test budget exhausted')`，阻止无效输入继续进入后续流程。
                raise ValueError("Tool-test budget exhausted")
            # 设为初始值 `1`，更新`tool_tests`。
            self.tool_tests += 1
            # 检查 `self.container is None`，满足该条件才走这个分支。
            if self.container is None:
                # 抛出 `ValueError('Docker is not available')`，阻止无效输入继续进入后续流程。
                raise ValueError("Docker is not available")
            # 调用 `component_name` 处理本步数据，保存为`name`。
            name = component_name(name)
            # 调用 `next` 处理本步数据，保存为待校验或执行的源码。
            source = next((source for key, _, source in self.current.tools if key == name), None)
            # 检查 `source is None`，满足该条件才走这个分支。
            if source is None:
                # 抛出 `ValueError('Unknown candidate tool')`，阻止无效输入继续进入后续流程。
                raise ValueError("Unknown candidate tool")
            # 实际执行交给容器；宿主只负责传入源码和 JSON 载荷。
            actual = self.container.invoke(source, payload)
            # 检查 `not equivalent(actual, expected)`，满足该条件才走这个分支。
            if not equivalent(actual, expected):
                # 调用 `self.failed_tests.add` 处理本步数据。
                self.failed_tests.add(name)
                # 调用 `self.event` 处理本步数据。
                self.event("run_tool_test", "failed", name=name, input=payload, expected=expected,
                           # 继续传入本次调用的参数：`actual=actual, error="Output differs from expected")`。
                           actual=actual, error="Output differs from expected")
                # 序列化并限制模型看到的正文长度，将结果交回调用方。
                return limited_json({"passed": False, "actual": actual})
            # 自测结果绑定工具名和源码。后续提交需要能在这里找到对应记录。
            self.passed.add((name, source))
            # 检查 `name in self.failed_tests`，满足该条件才走这个分支。
            if name in self.failed_tests:
                # 设为初始值 `1`，更新`successful_repairs`。
                self.successful_repairs += 1
                # 调用 `self.failed_tests.discard` 处理本步数据。
                self.failed_tests.discard(name)
            # 调用 `self.event` 处理本步数据。
            self.event("run_tool_test", "ok", name=name, input=payload, expected=expected, actual=actual)
            # 序列化并限制模型看到的正文长度，将结果交回调用方。
            return limited_json({"passed": True, "actual": actual})
        # 捕获 `(KeyError, ValueError, OSError, subprocess.SubprocessError)`，进入本地错误处理。
        except (KeyError, ValueError, OSError, subprocess.SubprocessError) as exc:
            # 从 `str(exc)` 提取 `:300` 对应的数据，保存为`error`。
            error = str(exc)[:300]
            # 调用 `self.failed_tests.add` 处理本步数据。
            self.failed_tests.add(name)
            # 检查 `any((marker in error.lower() for marker in UNSAFE_ERRORS))`，满足该条件才走这个分支。
            if any(marker in error.lower() for marker in UNSAFE_ERRORS):
                # 调用 `self.unsafe_versions.add` 处理本步数据。
                self.unsafe_versions.add(self.current.version)
            # 调用 `self.event` 处理本步数据。
            self.event("run_tool_test", "failed", name=name, error=error)
            # 计算 `f'Tool test failed: {error}'`，将结果交回调用方。
            return f"Tool test failed: {error}"

    # 只重跑本轮给模型开放的开发题，不接触验证题或留出题。
    def dev_case(self, case_id):
        # 把可能失败的操作放入显式异常处理范围。
        try:
            # 调用 `self.guard` 处理本步数据。
            self.guard()
            # 检查 `case_id not in self.cases`，满足该条件才走这个分支。
            if case_id not in self.cases:
                # 抛出 `ValueError('Only listed development cases are available')`，阻止无效输入继续进入后续流程。
                raise ValueError("Only listed development cases are available")
            # 检查 `self.dev_runs >= MAX_DEV_RUNS`，满足该条件才走这个分支。
            if self.dev_runs >= MAX_DEV_RUNS:
                # 抛出 `ValueError('Development-test budget exhausted')`，阻止无效输入继续进入后续流程。
                raise ValueError("Development-test budget exhausted")
            # 设为初始值 `1`，更新`dev_runs`。
            self.dev_runs += 1
            # 执行一批对照评估，保存为`(row,)`。
            row, = self.evaluate(self.current, [self.cases[case_id]])
            # 检查 `unsafe([row])`，满足该条件才走这个分支。
            if unsafe([row]):
                # 调用 `self.unsafe_versions.add` 处理本步数据。
                self.unsafe_versions.add(self.current.version)
            # 调用 `self.event` 处理本步数据。
            self.event("run_dev_case", "ok" if row["correct"] else "failed", case_id=case_id, trace=row)
            # 从 `limited_json(trace_view(row))` 提取 `:1800` 对应的数据，将结果交回调用方。
            return limited_json(trace_view(row))[:1800]
        # 捕获 `(KeyError, ValueError)`，进入本地错误处理。
        except (KeyError, ValueError) as exc:
            # 调用 `self.event` 处理本步数据。
            self.event("run_dev_case", "failed", case_id=case_id, error=str(exc))
            # 调用 `str` 处理本步数据，将结果交回调用方。
            return str(exc)

    # 独立检查草稿存在、安全门、变动工具自测及实际变化。
    def eligible(self, candidate):
        # 检查 `candidate is None`，满足该条件才走这个分支。
        if candidate is None:
            # 抛出 `ValueError('No candidate to submit')`，阻止无效输入继续进入后续流程。
            raise ValueError("No candidate to submit")
        # 检查 `candidate.version in self.unsafe_versions`，满足该条件才走这个分支。
        if candidate.version in self.unsafe_versions:
            # 抛出 `ValueError('Candidate failed the safety gate')`，阻止无效输入继续进入后续流程。
            raise ValueError("Candidate failed the safety gate")
        # 以本轮父版本的工具定义为比较基准，而不是上一次编辑的草稿。
        old = {name: (description, source) for name, description, source in self.parent.tools}
        # 检查 `any(((name, source) not in self.passed for name, description, source in candidate.tools if old.get(n…`，满足该条件才走这个分支。
        if any((name, source) not in self.passed for name, description, source in candidate.tools
               # 对多行推导式中的输入继续遍历或筛选。
               if old.get(name) != (description, source)):
            # 抛出 `ValueError('Run a passing container test for each new or modified tool')`，阻止无效输入继续进入后续流程。
            raise ValueError("Run a passing container test for each new or modified tool")
        # 检查 `(self.parent.prompt, self.parent.skills, self.parent.tools) == (candidate.prompt, candidate.skills, …`，满足该条件才走这个分支。
        if (self.parent.prompt, self.parent.skills, self.parent.tools) == (
            # 在当前多行表达式中加入 `candidate.prompt, candidate.skills, candidate.tools`。
            candidate.prompt, candidate.skills, candidate.tools
        # 结束当前多行结构。
        ):
            # 没有实际组件变化的版本不进入正式评估。
            raise ValueError("Candidate is identical to its parent")
        # 引用现有的 尚未获准的候选，将结果交回调用方。
        return candidate

    # 锁定当前合格草稿，等待外层宿主进行验证；提交并不等于晋升。
    def submit(self):
        # 把可能失败的操作放入显式异常处理范围。
        try:
            # 调用 `self.guard` 处理本步数据。
            self.guard()
            # 调用 `self.eligible` 处理本步数据。
            self.eligible(self.candidate)
            # 引用现有的 尚未获准的候选，保存为交给宿主正式评估的版本。
            self.submitted = self.candidate
            # 调用 `self.event` 处理本步数据。
            self.event("submit_candidate", "ok", version=self.candidate.version)
            # 计算 `f'Submitted {self.submitted.version[:12]}'`，将结果交回调用方。
            return f"Submitted {self.submitted.version[:12]}"
        # 捕获 `ValueError`，进入本地错误处理。
        except ValueError as exc:
            # 调用 `self.event` 处理本步数据。
            self.event("submit_candidate", "failed", error=str(exc))
            # 计算 `f'Submission refused: {exc}'`，将结果交回调用方。
            return f"Submission refused: {exc}"

    # 将观察、编辑、自测和提交接口包装为模型可调用的工具。
    def tools(self):
        # 检查`harness`。
        def inspect_harness() -> str:
            # 保留原文档字符串；它也可能被工具接口用作模型可见说明。
            """List versions, editable component names and available development case IDs."""
            # 序列化并限制模型看到的正文长度，将结果交回调用方。
            return limited_json({
                # 填充 `version`，让后续环节可以按名读取。
                "version": self.current.version, "parent": self.parent.version, "group": self.group,
                # 填充 `skills`，让后续环节可以按名读取。
                "skills": [name for name, _ in self.current.skills],
                # 填充 `tools`，让后续环节可以按名读取。
                "tools": ["query", *[name for name, _, _ in self.current.tools]],
                # 填充 `development`，让后续环节可以按名读取。
                "development": [{"id": case[0], "question": case[1]} for case in self.cases.values()],
            # 结束当前多行结构。
            })

        # 检查准备交给模型的提示词。
        def inspect_prompt() -> str:
            # 保留原文档字符串；它也可能被工具接口用作模型可见说明。
            """Read the current behavior Prompt and separately labelled fixed business facts."""
            # 序列化并限制模型看到的正文长度，将结果交回调用方。
            return limited_json({"editable_prompt": self.current.prompt, "fixed_facts": self.facts})

        # 检查`skill`；输入为 `name`。
        def inspect_skill(name: str) -> str:
            # 保留原文档字符串；它也可能被工具接口用作模型可见说明。
            """Read one named Skill from the current candidate."""
            # 从 `dict(self.current.skills).get(name, 'Unknown skill')` 提取 `:MAX_OBSERVATION` 对应的数据，将结果交回调用方。
            return dict(self.current.skills).get(name, "Unknown skill")[:MAX_OBSERVATION]

        # 检查供模型选择的工具；输入为 `name`。
        def inspect_tool(name: str) -> str:
            # 保留原文档字符串；它也可能被工具接口用作模型可见说明。
            """Read a tool interface and candidate source; query implementation is host-owned."""
            # 检查 `name == 'query'`，满足该条件才走这个分支。
            if name == "query":
                # 设置后续运行要使用的固定文本，将结果交回调用方。
                return "query(sql: str) returns JSON columns and rows from a read-only fixture."
            # 检查 `name == 'read_skill'`，满足该条件才走这个分支。
            if name == "read_skill":
                # 设为初始值 `'read_skill(name: str) reads a listed Skill on demand.'`，将结果交回调用方。
                return "read_skill(name: str) reads a listed Skill on demand."
            # 调用 `next` 处理本步数据，保存为供模型选择的工具。
            tool = next((tool for tool in self.current.tools if tool[0] == name), None)
            # 序列化并限制模型看到的正文长度，将结果交回调用方。
            return limited_json({"component": tool, "protocol": PAYLOAD_PROTOCOL})

        # 检查`runtime`。
        def inspect_runtime() -> str:
            # 保留原文档字符串；它也可能被工具接口用作模型可见说明。
            """Read how the unchanged Runtime gets its prompt, skills and tools."""
            # 按 `'LangChain ToolCalling Agent. Host appends fixed facts, exposes query(sql), and lets Runtime select …` 计算，将结果交回调用方。
            return ("LangChain ToolCalling Agent. Host appends fixed facts, exposes query(sql), "
                    # 保留这段连续文本，它会与同一表达式的相邻片段拼接。
                    "and lets Runtime select listed skills or tools. " + PAYLOAD_PROTOCOL)

        # 检查`sandbox`。
        def inspect_sandbox() -> str:
            # 保留原文档字符串；它也可能被工具接口用作模型可见说明。
            """Read container limits, payload shape and safe execution boundaries."""
            # 按 `'Container is non-root, read-only, network disabled, 12 second deadline, 128 MiB memory, 16 KiB stdo…` 计算，将结果交回调用方。
            return ("Container is non-root, read-only, network disabled, 12 second deadline, "
                    # 保留这段连续文本，它会与同一表达式的相邻片段拼接。
                    "128 MiB memory, 16 KiB stdout. " + PAYLOAD_PROTOCOL)

        # 检查`trace`；输入为 `case_id`。
        def inspect_trace(case_id: str) -> str:
            # 保留原文档字符串；它也可能被工具接口用作模型可见说明。
            """Read a development trace by ID. Validation and independent tests are unavailable."""
            # 从 `limited_json(trace_view(self.traces.get(case_id)))` 提取 `:1800` 对应的数据，将结果交回调用方。
            return limited_json(trace_view(self.traces.get(case_id)))[:1800]

        # 检查`evolution_history`。
        def inspect_evolution_history() -> str:
            # 保留原文档字符串；它也可能被工具接口用作模型可见说明。
            """Read earlier generation outcomes without formal case contents or answers."""
            # 序列化并限制模型看到的正文长度，将结果交回调用方。
            return limited_json(self.history)

        # 封装 `edit_candidate` 对应的职责；输入为 `edits`。
        def edit_candidate(edits: list[dict]) -> str:
            # 保留原文档字符串；它也可能被工具接口用作模型可见说明。
            """Apply 1–6 edits. Each has kind, op, text; non-Prompt edits have name; tools have description."""
            # 调用 `self.edit` 处理本步数据，将结果交回调用方。
            return self.edit(edits)

        # 封装 `validate_candidate` 对应的职责。
        def validate_candidate() -> str:
            # 保留原文档字符串；它也可能被工具接口用作模型可见说明。
            """Check structure and list candidate tools still requiring a passing self-test."""
            # 调用 `self.validate` 处理本步数据，将结果交回调用方。
            return self.validate()

        # 执行`tool_test`；输入为 `name`、运行时传给候选工具的 JSON 数据、本次比较的期望值。
        def run_tool_test(name: str, payload: dict, expected: object) -> str:
            # 保留原文档字符串；它也可能被工具接口用作模型可见说明。
            """Run a candidate tool in Docker with a JSON object payload and a self-designed expected value."""
            # 调用 `self.test_tool` 处理本步数据，将结果交回调用方。
            return self.test_tool(name, payload, expected)

        # 执行`dev_case`；输入为 `case_id`。
        def run_dev_case(case_id: str) -> str:
            # 保留原文档字符串；它也可能被工具接口用作模型可见说明。
            """Run one listed development case against the current candidate."""
            # 调用 `self.dev_case` 处理本步数据，将结果交回调用方。
            return self.dev_case(case_id)

        # 检查`test_error`。
        def inspect_test_error() -> str:
            # 保留原文档字符串；它也可能被工具接口用作模型可见说明。
            """Read the last four bounded candidate validation or test failures."""
            # 序列化并限制模型看到的正文长度，将结果交回调用方。
            return limited_json([{key: item[key] for key in ("action", "error") if key in item}
                                 # 对多行推导式中的输入继续遍历或筛选。
                                 for item in self.events if item["status"] == "failed"][-4:])

        # 封装 `submit_candidate` 对应的职责。
        def submit_candidate() -> str:
            # 保留原文档字符串；它也可能被工具接口用作模型可见说明。
            """Freeze the current candidate for independent host validation."""
            # 调用 `self.submit` 处理本步数据，将结果交回调用方。
            return self.submit()

        # 逐项转换输入并收集结果，将结果交回调用方。
        return [StructuredTool.from_function(func) for func in (
            # 在当前多行表达式中加入 `inspect_harness, inspect_prompt, inspect_skill, inspect_tool, inspect_runtime`。
            inspect_harness, inspect_prompt, inspect_skill, inspect_tool, inspect_runtime,
            # 在当前多行表达式中加入 `inspect_sandbox, inspect_trace, inspect_evolution_history, edit_candidate`。
            inspect_sandbox, inspect_trace, inspect_evolution_history, edit_candidate,
            # 在当前多行表达式中加入 `validate_candidate, run_tool_test, run_dev_case, inspect_test_error, submit_candidate`。
            validate_candidate, run_tool_test, run_dev_case, inspect_test_error, submit_candidate,
        # 结束当前多行结构。
        )]


# 比较 JSON 结构和值；数值允许 int 与 float 等值，布尔值不混作数字。
def equivalent(actual, expected):
    # 检查 `isinstance(expected, dict)`，满足该条件才走这个分支。
    if isinstance(expected, dict):
        # 按 `isinstance(actual, dict) and actual.keys() == expected.keys() and all((equivalent(actual[key], value…` 计算，将结果交回调用方。
        return (isinstance(actual, dict) and actual.keys() == expected.keys()
                # 将 `all(equivalent(actual[key], value) for key, value in expected.items()))` 纳入同一个判断。
                and all(equivalent(actual[key], value) for key, value in expected.items()))
    # 检查 `isinstance(expected, list)`，满足该条件才走这个分支。
    if isinstance(expected, list):
        # 按 `isinstance(actual, list) and len(actual) == len(expected) and all((equivalent(item, value) for item,…` 计算，将结果交回调用方。
        return (isinstance(actual, list) and len(actual) == len(expected)
                # 将 `all(equivalent(item, value) for item, value in zip(actual, expected)))` 纳入同一个判断。
                and all(equivalent(item, value) for item, value in zip(actual, expected)))
    # 检查 `type(expected) in {int, float} and type(actual) in {int, float}`，满足该条件才走这个分支。
    if type(expected) in {int, float} and type(actual) in {int, float}:
        # 按 `actual == expected` 计算，将结果交回调用方。
        return actual == expected
    # 按 `type(actual) is type(expected) and actual == expected` 计算，将结果交回调用方。
    return type(actual) is type(expected) and actual == expected
