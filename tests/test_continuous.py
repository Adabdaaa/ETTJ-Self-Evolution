from langchain_core.messages import AIMessage, ToolMessage

from ettj.continuous import Workspace, compact_history, promotion_decision
from ettj.experiment import ExperimentVersion


def test_ready_snapshot_survives_new_draft_but_requires_explicit_authorization():
    seed = ExperimentVersion("P", (), ())
    lab = Workspace(seed, "prompt", [], [], None, None, None)
    lab.edit([{"kind":"prompt","op":"append","text":"First"}])
    first = lab.candidate
    assert lab.authorized is None
    lab.mark_ready()
    lab.edit([{"kind":"prompt","op":"append","text":"Second"}])
    second = lab.candidate
    assert lab.authorized == first
    lab.restore(first.version)
    assert lab.candidate == first
    assert first != second
    lab.handoff()
    assert lab.submitted == first


def test_compression_preserves_pairing_and_keeps_original():
    messages = []
    for i in range(10):
        messages += [
            AIMessage(content="", tool_calls=[{"name":"inspect_trace","args":{"case_id":"dev-1"},"id":str(i)}]),
            ToolMessage(content="x"*1000, name="inspect_trace", tool_call_id=str(i)),
        ]
    result, audit = compact_history(messages)
    assert result[1].tool_call_id == messages[1].tool_call_id
    assert result[1].content != messages[1].content
    assert result[-1] is messages[-1]
    assert len(messages[1].content) == 1000
    assert audit["removed_chars"] > 0


def test_efficiency_and_accuracy_paths_have_separate_thresholds():
    def records(n, tokens):
        return [{"id":f"task-{i//3}#{i%3}", "correct":i < n, "seconds":1,
                 "messages":[{"usage_metadata":{"total_tokens":tokens}}]} for i in range(60)]
    parent = records(45, 100)
    assert promotion_decision(parent, records(48, 100), "multi") == "accuracy"
    assert promotion_decision(parent, records(44, 85), "multi") == "efficiency"
    assert promotion_decision(parent, records(43, 85), "multi") is None
    assert promotion_decision(parent, records(44, 85), "accuracy") is None


def test_transfer_splits_and_alternate_database_are_distinct(tmp_path):
    import sqlite3

    from ettj.experiment import benchmark
    from ettj.transfer_cases import fixture_rental
    from scripts.transfer_evolution import make_suites

    root = tmp_path / "transfer"
    root.mkdir()
    suites = make_suites(root)
    assert {name: len(cases) for name, cases in suites.items()} == {
        "level1": 20, "level2": 10, "level3": 20,
    }
    former = benchmark(tmp_path / "old.sqlite", stage_21=True)
    old_questions = {row[1].split("。")[0] for cases in former.values() for row in cases}
    assert not old_questions & {row[1].split("。")[0] for cases in suites.values() for row in cases}
    with sqlite3.connect(root / "level3.sqlite") as db:
        tables = {row[0] for row in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    assert tables == {"booking", "agency", "branch", "rate"}
    adaptation = fixture_rental(tmp_path / "adapt.sqlite", 173)
    assert not {row[1] for row in suites["level3"]} & {row[1] for row in adaptation}


def test_deeper_tool_and_trace_reads_reuse_original_tools_without_recursion():
    seed = ExperimentVersion("P", (), ())
    trace = {"id":"dev-1", "question":"Q", "answer":"A", "expected":"A", "correct":True,
             "messages":[{"type":"tool","name":"query","content":"R"}]}
    lab = Workspace(seed, "tool", [], [trace], None, None, None)
    tools = {tool.name: tool for tool in lab.tools()}
    assert "read-only" in tools["inspect_tool"].invoke({"name":"query"})
    assert "tool_results" in tools["inspect_trace"].invoke({"case_id":"dev-1","summary_only":False})


def test_archived_window_is_not_advertised_as_a_new_archive():
    history = [ToolMessage(content="z"*500, name="inspect_record", tool_call_id="nested")]
    result, _ = compact_history(history, keep=0)
    assert "nested" not in result[0].content
    seed = ExperimentVersion("P", (), ())
    lab = Workspace(seed, "tool", [], [], None, None, None)
    lab.records["real"] = {"content":"original"}
    record = next(tool for tool in lab.tools() if tool.name == "inspect_record")
    assert "original" in record.invoke({"reference":"real"})
    assert "already read" in record.invoke({"reference":"real"})
