# 验证候选工作台的编辑、自测、提交限制和晋升行为。
import pytest

from ettj.autonomous import CandidateLab, promotion
from ettj.experiment import ExperimentVersion, benchmark


# 独立复现 `stage21_keeps_existing_training_and_makes_new_cases` 对应的回归场景。
def test_stage21_keeps_existing_training_and_makes_new_cases(tmp_path):
    # 调用 `benchmark` 处理本步数据，保存为`previous`。
    previous = benchmark(tmp_path / "before.sqlite", stage_two=True)
    # 调用 `benchmark` 处理本步数据，保存为`current`。
    current = benchmark(tmp_path / "after.sqlite", stage_two=True, stage_21=True)
    # 断言 `current['development'] == previous['development']`，把这条预期固定为回归检查。
    assert current["development"] == previous["development"]
    # 断言 `current['validation'] == previous['validation']`，把这条预期固定为回归检查。
    assert current["validation"] == previous["validation"]
    # 断言 `current['historical'] == previous['test']`，把这条预期固定为回归检查。
    assert current["historical"] == previous["test"]
    # 断言 `len(current['test']) == 20`，把这条预期固定为回归检查。
    assert len(current["test"]) == 20
    # 断言 `not {row[1].split('。')[0] for row in current['test']} & {row[1].split('。')[0] for rows in previous.v…`，把这条预期固定为回归检查。
    assert not {row[1].split("。")[0] for row in current["test"]} & {
        row[1].split("。")[0] for rows in previous.values() for row in rows
    }


# 独立复现 `repair_can_follow_rejected_edit_without_changing_parent` 对应的回归场景。
def test_repair_can_follow_rejected_edit_without_changing_parent():
    # 调用 `ExperimentVersion` 处理本步数据，保存为当前获准的父版本。
    parent = ExperimentVersion("original", (), ())
    # 调用 `CandidateLab` 处理本步数据，保存为本轮候选工作台。
    lab = CandidateLab(parent, "skill", [], [], None, None, None)
    # 断言 `'Cannot edit prompt' in lab.edit([{'kind': 'prompt', 'op': 'rewrite', 'text': 'new'}])`，把这条预期固定为回归检查。
    assert "Cannot edit prompt" in lab.edit([{"kind":"prompt","op":"rewrite","text":"new"}])
    # 断言 `lab.candidate is None`，把这条预期固定为回归检查。
    assert lab.candidate is None
    # 断言 `'validated' in lab.edit([{'kind': 'skill', 'op': 'add', 'name': 'test_skill', 'text': 'Test'}])`，把这条预期固定为回归检查。
    assert "validated" in lab.edit([{"kind":"skill","op":"add","name":"test_skill","text":"Test"}])
    # 断言 `lab.candidate.parent == parent.version`，把这条预期固定为回归检查。
    assert lab.candidate.parent == parent.version
    # 断言 `lab.submit().startswith('Submitted')`，把这条预期固定为回归检查。
    assert lab.submit().startswith("Submitted")
    # 断言 `lab.submitted.skills == (('test_skill', 'Test'),)`，把这条预期固定为回归检查。
    assert lab.submitted.skills == (("test_skill", "Test"),)
    # 断言 `parent.skills == ()`，把这条预期固定为回归检查。
    assert parent.skills == ()
    # 断言 `lab.successful_repairs == 1`，把这条预期固定为回归检查。
    assert lab.successful_repairs == 1


# 独立复现 `promotion_confirms_stable_total_loss_and_uses_ten_point_margin` 对应的回归场景。
def test_promotion_confirms_stable_total_loss_and_uses_ten_point_margin():
    # 封装 `rows` 对应的职责；输入为 `first`、`second`。
    def rows(first, second):
        # 逐项转换输入并收集结果，将结果交回调用方。
        return [{"id":f"{case}#{i}","correct":correct}
                for case,flags in (("a",first),("b",second)) for i,correct in enumerate(flags)]
    # 调用 `rows` 处理本步数据，保存为当前获准的父版本。
    parent = rows([1,1,1],[0,0,0])
    # 断言 `promotion(parent, rows([1, 1, 0], [1, 1, 0])) == (True, [])`，把这条预期固定为回归检查。
    assert promotion(parent, rows([1,1,0],[1,1,0])) == (True, [])
    # 断言 `promotion(parent, rows([1, 1, 0], [0, 0, 0])) == (False, [])`，把这条预期固定为回归检查。
    assert promotion(parent, rows([1,1,0],[0,0,0])) == (False, [])
    # 断言 `promotion(parent, rows([0, 0, 0], [1, 1, 1])) == (False, ['a'])`，把这条预期固定为回归检查。
    assert promotion(parent, rows([0,0,0],[1,1,1])) == (False, ["a"])


# 独立复现 `development_database_physically_excludes_other_batches` 对应的回归场景。
def test_development_database_physically_excludes_other_batches(tmp_path):
    import sqlite3

    from scripts.stage21 import split_fixture

    # 按 `tmp_path / 'all.sqlite'` 计算，保存为待校验或执行的源码。
    source = tmp_path / "all.sqlite"
    # 调用 `benchmark` 处理本步数据，保存为`cases`。
    cases = benchmark(source, stage_21=True)
    # 按 `tmp_path / 'development.sqlite'` 计算，保存为`private`。
    private = tmp_path / "development.sqlite"
    # 调用 `split_fixture` 处理本步数据。
    split_fixture(source, private, cases["development"])
    # 用上下文管理器管理 `sqlite3.connect(private)` 的生命周期。
    with sqlite3.connect(private) as db:
        # 提取需要比较的唯一值，保存为`batches`。
        batches = {row[0] for row in db.execute("SELECT DISTINCT batch FROM inquiry")}
        # 断言 `batches == {case[1].split('。')[0].removeprefix('批次 ') for case in cases['development']}`，把这条预期固定为回归检查。
        assert batches == {case[1].split("。")[0].removeprefix("批次 ") for case in cases["development"]}
        # 断言 `db.execute('SELECT COUNT(*) FROM quotes q WHERE NOT EXISTS (SELECT 1 FROM inquiry i WHERE i.tenant=q…`，把这条预期固定为回归检查。
        assert db.execute("SELECT COUNT(*) FROM quotes q WHERE NOT EXISTS "
                          "(SELECT 1 FROM inquiry i WHERE i.tenant=q.tenant AND i.id=q.quote_id)").fetchone()[0] == 0


# 独立复现 `container_diagnostic_never_echoes_source_or_host_paths` 对应的回归场景。
def test_container_diagnostic_never_echoes_source_or_host_paths():
    from ettj.tool_container import container_diagnostic

    # 断言 `container_diagnostic(b'Traceback\nKeyError: C:/private/key\n') == 'KeyError'`，把这条预期固定为回归检查。
    assert container_diagnostic(b'Traceback\nKeyError: C:/private/key\n') == "KeyError"
    # 断言 `container_diagnostic(b'Traceback\nsqlite3.OperationalError: unable to open database file\n') == 'sql…`，把这条预期固定为回归检查。
    assert container_diagnostic(b'Traceback\nsqlite3.OperationalError: unable to open database file\n') == (
        "sqlite database unavailable; use payload rows"
    )
    # 断言 `container_diagnostic(b'File secret\nPermissionError: [Errno 13] Permission denied: secret') == 'sand…`，把这条预期固定为回归检查。
    assert container_diagnostic(b'File secret\nPermissionError: [Errno 13] Permission denied: secret') == (
        "sandbox permission denied"
    )


# 独立复现 `candidate_lab_refuses_unlisted_case_and_untested_tools` 对应的回归场景。
def test_candidate_lab_refuses_unlisted_case_and_untested_tools():
    # 调用 `ExperimentVersion` 处理本步数据，保存为当前获准的父版本。
    parent = ExperimentVersion("P", (), ())
    # 调用 `CandidateLab` 处理本步数据，保存为本轮候选工作台。
    lab = CandidateLab(parent, "tool", [], [], None, None, None)
    # 断言 `'Only listed' in lab.dev_case('test-secret')`，把这条预期固定为回归检查。
    assert "Only listed" in lab.dev_case("test-secret")
    # 断言 `'validated' in lab.edit([{'kind': 'tool', 'op': 'add', 'name': 'sample', 'description': 'Echo', 'tex…`，把这条预期固定为回归检查。
    assert "validated" in lab.edit([{"kind":"tool","op":"add","name":"sample","description":"Echo",
                                    "text":"def run(payload): return payload"}])
    # 断言 `'passing container test' in lab.submit()`，把这条预期固定为回归检查。
    assert "passing container test" in lab.submit()
    # 断言 `all((tool.name != 'query' for tool in lab.tools()))`，把这条预期固定为回归检查。
    assert all(tool.name != "query" for tool in lab.tools())


# 独立复现 `tool_failure_is_repaired_and_only_active_source_can_submit` 对应的回归场景。
def test_tool_failure_is_repaired_and_only_active_source_can_submit():
    # 封装 `FakeContainer` 对应的职责。
    class FakeContainer:
        # 封装 `invoke` 对应的职责；输入为 待校验或执行的源码、运行时传给候选工具的 JSON 数据。
        def invoke(self, source, payload):
            # 检查 `'broken' in source`，满足该条件才走这个分支。
            if "broken" in source:
                # 抛出 `ValueError('KeyError')`，阻止无效输入继续进入后续流程。
                raise ValueError("KeyError")
            # 从 `payload` 提取 `'value'` 对应的数据，将结果交回调用方。
            return payload["value"]

    # 调用 `ExperimentVersion` 处理本步数据，保存为当前获准的父版本。
    parent = ExperimentVersion("P", (), ())
    # 调用 `CandidateLab` 处理本步数据，保存为本轮候选工作台。
    lab = CandidateLab(parent, "tool", [], [], FakeContainer(), None, [])
    # 组织 `kind`、`name`、`description` 字段，保存为`validate`。
    validate = {"kind":"tool", "name":"sample", "description":"Read a value"}
    # 断言 `'validated' in lab.edit([{**validate, 'op': 'add', 'text': "def run(payload): return payload['broken…`，把这条预期固定为回归检查。
    assert "validated" in lab.edit([{**validate, "op":"add",
                                    "text":"def run(payload): return payload['broken']"}])
    # 断言 `'KeyError' in lab.test_tool('sample', {'value': 1}, 1)`，把这条预期固定为回归检查。
    assert "KeyError" in lab.test_tool("sample", {"value": 1}, 1)
    # 断言 `'validated' in lab.edit([{**validate, 'op': 'modify', 'text': "def run(payload): return payload['val…`，把这条预期固定为回归检查。
    assert "validated" in lab.edit([{**validate, "op":"modify",
                                    "text":"def run(payload): return payload['value']"}])
    # 断言 `'"passed": true' in lab.test_tool('sample', {'value': 1}, 1)`，把这条预期固定为回归检查。
    assert '"passed": true' in lab.test_tool("sample", {"value": 1}, 1)
    # 断言 `lab.successful_repairs == 1`，把这条预期固定为回归检查。
    assert lab.successful_repairs == 1
    # 断言 `lab.submit().startswith('Submitted')`，把这条预期固定为回归检查。
    assert lab.submit().startswith("Submitted")


# 独立复现 `rollback_only_uses_accepted_versions` 对应的回归场景。
def test_rollback_only_uses_accepted_versions(tmp_path):
    import json
    from dataclasses import asdict

    from scripts.stage21 import BASELINE, rollback

    # 引用现有的 `BASELINE`，保存为当前获准的父版本。
    parent = BASELINE
    # 调用 `ExperimentVersion` 处理本步数据，保存为等待验证的候选版本。
    child = ExperimentVersion("child", (), (), parent.version)
    # 按 `tmp_path / 'journal.json'` 计算，保存为完整轮次的可恢复日志。
    journal = tmp_path / "journal.json"
    # 按指定编码写出文本。
    journal.write_text(json.dumps({"active": child.version, "entries": [
        {"accepted": True, "candidate": asdict(child)}, {"accepted": False, "candidate": {}},
    ]}), encoding="utf-8")
    # 用上下文管理器管理 `pytest.raises(ValueError)` 的生命周期。
    with pytest.raises(ValueError):
        # 调用 `rollback` 处理本步数据。
        rollback(tmp_path, "unapproved")
    # 调用 `rollback` 处理本步数据。
    rollback(tmp_path, parent.version)
    # 断言 `json.loads(journal.read_text(encoding='utf-8'))['active'] == parent.version`，把这条预期固定为回归检查。
    assert json.loads(journal.read_text(encoding="utf-8"))["active"] == parent.version
    # 断言 `json.loads((tmp_path / 'active.json').read_text(encoding='utf-8'))['version'] == parent.version`，把这条预期固定为回归检查。
    assert json.loads((tmp_path / "active.json").read_text(encoding="utf-8"))["version"] == parent.version


# 独立复现 `step_exhaustion_is_wrong_attempt_not_transport_failure` 对应的回归场景。
def test_step_exhaustion_is_wrong_attempt_not_transport_failure():
    from scripts.stage21 import infrastructure_failure

    # 断言 `not infrastructure_failure([{'error': 'GraphRecursionError: step budget exhausted'}])`，把这条预期固定为回归检查。
    assert not infrastructure_failure([{"error": "GraphRecursionError: step budget exhausted"}])
    # 断言 `infrastructure_failure([{'error': 'APIConnectionError: unavailable'}])`，把这条预期固定为回归检查。
    assert infrastructure_failure([{"error": "APIConnectionError: unavailable"}])
