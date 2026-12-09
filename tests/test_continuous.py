# 验证压缩投影、版本授权和多目标晋升规则。
from langchain_core.messages import AIMessage, ToolMessage

from ettj.continuous import Workspace, compact_history, promotion_decision
from ettj.experiment import ExperimentVersion


# 独立复现 `ready_snapshot_survives_new_draft_but_requires_explicit_authorization` 对应的回归场景。
def test_ready_snapshot_survives_new_draft_but_requires_explicit_authorization():
    # 调用 `ExperimentVersion` 处理本步数据，保存为`seed`。
    seed = ExperimentVersion("P", (), ())
    # 调用 `Workspace` 处理本步数据，保存为本轮候选工作台。
    lab = Workspace(seed, "prompt", [], [], None, None, None)
    # 调用 `lab.edit` 处理本步数据。
    lab.edit([{"kind":"prompt","op":"append","text":"First"}])
    # 引用现有的 `lab.candidate`，保存为`first`。
    first = lab.candidate
    # 断言 `lab.authorized is None`，把这条预期固定为回归检查。
    assert lab.authorized is None
    # 调用 `lab.mark_ready` 处理本步数据。
    lab.mark_ready()
    # 调用 `lab.edit` 处理本步数据。
    lab.edit([{"kind":"prompt","op":"append","text":"Second"}])
    # 引用现有的 `lab.candidate`，保存为`second`。
    second = lab.candidate
    # 断言 `lab.authorized == first`，把这条预期固定为回归检查。
    assert lab.authorized == first
    # 调用 `lab.restore` 处理本步数据。
    lab.restore(first.version)
    # 断言 `lab.candidate == first`，把这条预期固定为回归检查。
    assert lab.candidate == first
    # 断言 `first != second`，把这条预期固定为回归检查。
    assert first != second
    # 调用 `lab.handoff` 处理本步数据。
    lab.handoff()
    # 断言 `lab.submitted == first`，把这条预期固定为回归检查。
    assert lab.submitted == first


# 独立复现 `compression_preserves_pairing_and_keeps_original` 对应的回归场景。
def test_compression_preserves_pairing_and_keeps_original():
    # 汇集成列表，保存为传给模型或从检查点读出的消息。
    messages = []
    # 逐项遍历`range(10)`，当前项绑定到 `i`。
    for i in range(10):
        # 汇集成列表，更新传给模型或从检查点读出的消息。
        messages += [
            AIMessage(content="", tool_calls=[{"name":"inspect_trace","args":{"case_id":"dev-1"},"id":str(i)}]),
            ToolMessage(content="x"*1000, name="inspect_trace", tool_call_id=str(i)),
        ]
    # 调用 `compact_history` 处理本步数据，保存为`(result, audit)`。
    result, audit = compact_history(messages)
    # 断言 `result[1].tool_call_id == messages[1].tool_call_id`，把这条预期固定为回归检查。
    assert result[1].tool_call_id == messages[1].tool_call_id
    # 断言 `result[1].content != messages[1].content`，把这条预期固定为回归检查。
    assert result[1].content != messages[1].content
    # 断言 `result[-1] is messages[-1]`，把这条预期固定为回归检查。
    assert result[-1] is messages[-1]
    # 断言 `len(messages[1].content) == 1000`，把这条预期固定为回归检查。
    assert len(messages[1].content) == 1000
    # 断言 `audit['removed_chars'] > 0`，把这条预期固定为回归检查。
    assert audit["removed_chars"] > 0


# 独立复现 `efficiency_and_accuracy_paths_have_separate_thresholds` 对应的回归场景。
def test_efficiency_and_accuracy_paths_have_separate_thresholds():
    # 封装 `records` 对应的职责；输入为 `n`、`tokens`。
    def records(n, tokens):
        # 逐项转换输入并收集结果，将结果交回调用方。
        return [{"id":f"task-{i//3}#{i%3}", "correct":i < n, "seconds":1,
                 "messages":[{"usage_metadata":{"total_tokens":tokens}}]} for i in range(60)]
    # 调用 `records` 处理本步数据，保存为当前获准的父版本。
    parent = records(45, 100)
    # 断言 `promotion_decision(parent, records(48, 100), 'multi') == 'accuracy'`，把这条预期固定为回归检查。
    assert promotion_decision(parent, records(48, 100), "multi") == "accuracy"
    # 断言 `promotion_decision(parent, records(44, 85), 'multi') == 'efficiency'`，把这条预期固定为回归检查。
    assert promotion_decision(parent, records(44, 85), "multi") == "efficiency"
    # 断言 `promotion_decision(parent, records(43, 85), 'multi') is None`，把这条预期固定为回归检查。
    assert promotion_decision(parent, records(43, 85), "multi") is None
    # 断言 `promotion_decision(parent, records(44, 85), 'accuracy') is None`，把这条预期固定为回归检查。
    assert promotion_decision(parent, records(44, 85), "accuracy") is None


# 独立复现 `transfer_splits_and_alternate_database_are_distinct` 对应的回归场景。
def test_transfer_splits_and_alternate_database_are_distinct(tmp_path):
    import sqlite3

    from ettj.experiment import benchmark
    from ettj.transfer_cases import fixture_rental
    from scripts.transfer_evolution import make_suites

    # 按 `tmp_path / 'transfer'` 计算，保存为`root`。
    root = tmp_path / "transfer"
    # 创建本轮所需目录。
    root.mkdir()
    # 调用 `make_suites` 处理本步数据，保存为`suites`。
    suites = make_suites(root)
    # 断言 `{name: len(cases) for name, cases in suites.items()} == {'level1': 20, 'level2': 10, 'level3': 20}`，把这条预期固定为回归检查。
    assert {name: len(cases) for name, cases in suites.items()} == {
        "level1": 20, "level2": 10, "level3": 20,
    }
    # 调用 `benchmark` 处理本步数据，保存为`former`。
    former = benchmark(tmp_path / "old.sqlite", stage_21=True)
    # 提取需要比较的唯一值，保存为`old_questions`。
    old_questions = {row[1].split("。")[0] for cases in former.values() for row in cases}
    # 断言 `not old_questions & {row[1].split('。')[0] for cases in suites.values() for row in cases}`，把这条预期固定为回归检查。
    assert not old_questions & {row[1].split("。")[0] for cases in suites.values() for row in cases}
    # 用上下文管理器管理 `sqlite3.connect(root / 'level3.sqlite')` 的生命周期。
    with sqlite3.connect(root / "level3.sqlite") as db:
        # 提取需要比较的唯一值，保存为`tables`。
        tables = {row[0] for row in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    # 断言 `tables == {'booking', 'agency', 'branch', 'rate'}`，把这条预期固定为回归检查。
    assert tables == {"booking", "agency", "branch", "rate"}
    # 调用 `fixture_rental` 处理本步数据，保存为`adaptation`。
    adaptation = fixture_rental(tmp_path / "adapt.sqlite", 173)
    # 断言 `not {row[1] for row in suites['level3']} & {row[1] for row in adaptation}`，把这条预期固定为回归检查。
    assert not {row[1] for row in suites["level3"]} & {row[1] for row in adaptation}


# 独立复现 `deeper_tool_and_trace_reads_reuse_original_tools_without_recursion` 对应的回归场景。
def test_deeper_tool_and_trace_reads_reuse_original_tools_without_recursion():
    # 调用 `ExperimentVersion` 处理本步数据，保存为`seed`。
    seed = ExperimentVersion("P", (), ())
    # 组织 `id`、`question`、`answer`、`expected`、`correct` 等字段，保存为`trace`。
    trace = {"id":"dev-1", "question":"Q", "answer":"A", "expected":"A", "correct":True,
             "messages":[{"type":"tool","name":"query","content":"R"}]}
    # 调用 `Workspace` 处理本步数据，保存为本轮候选工作台。
    lab = Workspace(seed, "tool", [], [trace], None, None, None)
    # 按记录的标识重建索引，保存为当前暴露给模型的工具集合。
    tools = {tool.name: tool for tool in lab.tools()}
    # 断言 `'read-only' in tools['inspect_tool'].invoke({'name': 'query'})`，把这条预期固定为回归检查。
    assert "read-only" in tools["inspect_tool"].invoke({"name":"query"})
    # 断言 `'tool_results' in tools['inspect_trace'].invoke({'case_id': 'dev-1', 'summary_only': False})`，把这条预期固定为回归检查。
    assert "tool_results" in tools["inspect_trace"].invoke({"case_id":"dev-1","summary_only":False})


# 独立复现 `archived_window_is_not_advertised_as_a_new_archive` 对应的回归场景。
def test_archived_window_is_not_advertised_as_a_new_archive():
    # 汇集成列表，保存为较早轮次的结果摘要。
    history = [ToolMessage(content="z"*500, name="inspect_record", tool_call_id="nested")]
    # 调用 `compact_history` 处理本步数据，保存为`(result, _)`。
    result, _ = compact_history(history, keep=0)
    # 断言 `'nested' not in result[0].content`，把这条预期固定为回归检查。
    assert "nested" not in result[0].content
    # 调用 `ExperimentVersion` 处理本步数据，保存为`seed`。
    seed = ExperimentVersion("P", (), ())
    # 调用 `Workspace` 处理本步数据，保存为本轮候选工作台。
    lab = Workspace(seed, "tool", [], [], None, None, None)
    # 组织 `content` 字段，保存为`lab.records['real']`。
    lab.records["real"] = {"content":"original"}
    # 调用 `next` 处理本步数据，保存为`record`。
    record = next(tool for tool in lab.tools() if tool.name == "inspect_record")
    # 断言 `'original' in record.invoke({'reference': 'real'})`，把这条预期固定为回归检查。
    assert "original" in record.invoke({"reference":"real"})
    # 断言 `'already read' in record.invoke({'reference': 'real'})`，把这条预期固定为回归检查。
    assert "already read" in record.invoke({"reference":"real"})
