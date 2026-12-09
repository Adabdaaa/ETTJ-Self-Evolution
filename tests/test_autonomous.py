import pytest

from ettj.autonomous import CandidateLab, promotion
from ettj.experiment import ExperimentVersion, benchmark


def test_stage21_keeps_existing_training_and_makes_new_cases(tmp_path):
    previous = benchmark(tmp_path / "before.sqlite", stage_two=True)
    current = benchmark(tmp_path / "after.sqlite", stage_two=True, stage_21=True)
    assert current["development"] == previous["development"]
    assert current["validation"] == previous["validation"]
    assert current["historical"] == previous["test"]
    assert len(current["test"]) == 20
    assert not {row[1].split("。")[0] for row in current["test"]} & {
        row[1].split("。")[0] for rows in previous.values() for row in rows
    }


def test_repair_can_follow_rejected_edit_without_changing_parent():
    parent = ExperimentVersion("original", (), ())
    lab = CandidateLab(parent, "skill", [], [], None, None, None)
    assert "Cannot edit prompt" in lab.edit([{"kind":"prompt","op":"rewrite","text":"new"}])
    assert lab.candidate is None
    assert "validated" in lab.edit([{"kind":"skill","op":"add","name":"test_skill","text":"Test"}])
    assert lab.candidate.parent == parent.version
    assert lab.submit().startswith("Submitted")
    assert lab.submitted.skills == (("test_skill", "Test"),)
    assert parent.skills == ()
    assert lab.successful_repairs == 1


def test_promotion_confirms_stable_total_loss_and_uses_ten_point_margin():
    def rows(first, second):
        return [{"id":f"{case}#{i}","correct":correct}
                for case,flags in (("a",first),("b",second)) for i,correct in enumerate(flags)]
    parent = rows([1,1,1],[0,0,0])
    assert promotion(parent, rows([1,1,0],[1,1,0])) == (True, [])
    assert promotion(parent, rows([1,1,0],[0,0,0])) == (False, [])
    assert promotion(parent, rows([0,0,0],[1,1,1])) == (False, ["a"])


def test_development_database_physically_excludes_other_batches(tmp_path):
    import sqlite3

    from scripts.stage21 import split_fixture

    source = tmp_path / "all.sqlite"
    cases = benchmark(source, stage_21=True)
    private = tmp_path / "development.sqlite"
    split_fixture(source, private, cases["development"])
    with sqlite3.connect(private) as db:
        batches = {row[0] for row in db.execute("SELECT DISTINCT batch FROM inquiry")}
        assert batches == {case[1].split("。")[0].removeprefix("批次 ") for case in cases["development"]}
        assert db.execute("SELECT COUNT(*) FROM quotes q WHERE NOT EXISTS "
                          "(SELECT 1 FROM inquiry i WHERE i.tenant=q.tenant AND i.id=q.quote_id)").fetchone()[0] == 0


def test_container_diagnostic_never_echoes_source_or_host_paths():
    from ettj.tool_container import container_diagnostic

    assert container_diagnostic(b'Traceback\nKeyError: C:/private/key\n') == "KeyError"
    assert container_diagnostic(b'Traceback\nsqlite3.OperationalError: unable to open database file\n') == (
        "sqlite database unavailable; use payload rows"
    )
    assert container_diagnostic(b'File secret\nPermissionError: [Errno 13] Permission denied: secret') == (
        "sandbox permission denied"
    )


def test_candidate_lab_refuses_unlisted_case_and_untested_tools():
    parent = ExperimentVersion("P", (), ())
    lab = CandidateLab(parent, "tool", [], [], None, None, None)
    assert "Only listed" in lab.dev_case("test-secret")
    assert "validated" in lab.edit([{"kind":"tool","op":"add","name":"sample","description":"Echo",
                                    "text":"def run(payload): return payload"}])
    assert "passing container test" in lab.submit()
    assert all(tool.name != "query" for tool in lab.tools())


def test_tool_failure_is_repaired_and_only_active_source_can_submit():
    class FakeContainer:
        def invoke(self, source, payload):
            if "broken" in source:
                raise ValueError("KeyError")
            return payload["value"]

    parent = ExperimentVersion("P", (), ())
    lab = CandidateLab(parent, "tool", [], [], FakeContainer(), None, [])
    validate = {"kind":"tool", "name":"sample", "description":"Read a value"}
    assert "validated" in lab.edit([{**validate, "op":"add",
                                    "text":"def run(payload): return payload['broken']"}])
    assert "KeyError" in lab.test_tool("sample", {"value": 1}, 1)
    assert "validated" in lab.edit([{**validate, "op":"modify",
                                    "text":"def run(payload): return payload['value']"}])
    assert '"passed": true' in lab.test_tool("sample", {"value": 1}, 1)
    assert lab.successful_repairs == 1
    assert lab.submit().startswith("Submitted")


def test_rollback_only_uses_accepted_versions(tmp_path):
    import json
    from dataclasses import asdict

    from scripts.stage21 import BASELINE, rollback

    parent = BASELINE
    child = ExperimentVersion("child", (), (), parent.version)
    journal = tmp_path / "journal.json"
    journal.write_text(json.dumps({"active": child.version, "entries": [
        {"accepted": True, "candidate": asdict(child)}, {"accepted": False, "candidate": {}},
    ]}), encoding="utf-8")
    with pytest.raises(ValueError):
        rollback(tmp_path, "unapproved")
    rollback(tmp_path, parent.version)
    assert json.loads(journal.read_text(encoding="utf-8"))["active"] == parent.version
    assert json.loads((tmp_path / "active.json").read_text(encoding="utf-8"))["version"] == parent.version


def test_step_exhaustion_is_wrong_attempt_not_transport_failure():
    from scripts.stage21 import infrastructure_failure

    assert not infrastructure_failure([{"error": "GraphRecursionError: step budget exhausted"}])
    assert infrastructure_failure([{"error": "APIConnectionError: unavailable"}])
