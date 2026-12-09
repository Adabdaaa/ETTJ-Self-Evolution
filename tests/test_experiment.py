from ettj.experiment import decide, derive, ExperimentVersion, benchmark


def test_validation_accepts_gain_without_regressing_and_preserves_other_components():
    parent = ExperimentVersion("P", (("existing", "text"),), ())
    child = derive(parent, "skill", {"name": "new", "text": "Instructions"})
    assert child.parent == parent.version
    assert child.skills == (("existing", "text"), ("new", "Instructions"))
    assert decide({"a": True, "b": False}, {"a": True, "b": True})
    assert not decide({"a": True, "b": False}, {"a": False, "b": True})
    assert not decide({"a": False}, {"a": False})


def test_benchmark_has_disjoint_splits_and_repeatable_fixture(tmp_path):
    first = tmp_path / "first.sqlite"
    second = tmp_path / "second.sqlite"
    splits = benchmark(first)
    assert splits == benchmark(second)
    assert first.read_bytes() == second.read_bytes()
    assert {key: len(tasks) for key, tasks in splits.items()} == {
        "development": 10, "validation": 10, "test": 10,
    }
    assert len({task[0] for group in splits.values() for task in group}) == 30


def test_second_generation_uses_accepted_parent(tmp_path, monkeypatch):
    import json
    from types import SimpleNamespace

    from scripts import compare_evolution as experiment

    observed = []

    def evaluate(model, version, fixture, tasks, container, repeats=1):
        observed.append((tasks, version))
        has_new_prompt = version.parent is not None
        correct = tasks == ["validate"] and has_new_prompt
        return [{"id": "test", "correct": correct, "question": "question", "expected": 1,
                 "answer": "1" if correct else "0", "messages": [], "seconds": 0}]

    class Proposals:
        def invoke(self, _messages):
            return SimpleNamespace(usage_metadata=None, content='{"text":"Verify the returned value."}')

    monkeypatch.setattr(experiment, "evaluate", evaluate)
    final = experiment.evolve("prompt", tmp_path / "prompt", None, Proposals(), None,
                              {"development": ["develop"], "validation": ["validate"]}, 2, None)
    rounds = json.loads((tmp_path / "prompt" / "rounds.json").read_text(encoding="utf-8"))
    assert rounds[0]["accepted"]
    assert not rounds[1]["accepted"]
    assert rounds[1]["parent"] == rounds[0]["candidate"] == final.version
    assert [version.version for tasks, version in observed if tasks == ["develop"]] == [
        experiment.BASELINE.version, final.version,
    ]


def test_kebab_case_component_is_normalized_without_accepting_paths():
    import pytest

    from ettj.experiment import component_name

    assert component_name("latest-valid-quote") == "latest_valid_quote"
    with pytest.raises(ValueError):
        component_name("../query")
    with pytest.raises(ValueError):
        component_name("read-skill")


def test_stage_two_split_has_ten_task_types_and_disjoint_instances(tmp_path):
    splits = benchmark(tmp_path / "stage2.sqlite", stage_two=True)
    assert {name: len(rows) for name, rows in splits.items()} == {
        "development": 20, "validation": 10, "test": 20,
    }
    batches = [{question.split("。")[0] for _, question, _ in rows} for rows in splits.values()]
    assert not (batches[0] & batches[1] or batches[0] & batches[2] or batches[1] & batches[2])
    assert all({task[0].split("-")[-1] for task in rows} == {str(i) for i in range(1, 11)}
               for rows in splits.values())


def test_free_rewrites_merges_and_deletes_without_touching_parent():
    parent = ExperimentVersion("original", (("old", "first"), ("extra", "second")), ())
    proposal = {"edits": [
        {"kind": "prompt", "op": "rewrite", "text": "Revised behavior"},
        {"kind": "skill", "op": "merge", "name": "merged", "sources": ["old", "extra"],
         "text": "Combined text"},
        {"kind": "tool", "op": "add", "name": "generated", "text": "def run(payload): return payload",
         "description": "A tool"},
    ]}
    child = derive(parent, "free", proposal)
    assert child.prompt == "Revised behavior"
    assert child.skills == (("merged", "Combined text"),)
    assert child.tools[0][0] == "generated"
    assert len(parent.skills) == 2
    grandchild = derive(child, "free", {"edits": [
        {"kind": "tool", "op": "delete", "name": "generated"},
        {"kind": "skill", "op": "modify", "name": "merged", "text": "Replacement"},
    ]})
    assert grandchild.tools == ()
    assert grandchild.skills == (("merged", "Replacement"),)
    assert grandchild.parent == child.version


def test_free_cannot_edit_fixed_components_or_escape_group():
    import pytest

    parent = ExperimentVersion("P", (), ())
    with pytest.raises(ValueError, match="Cannot edit evaluator"):
        derive(parent, "free", {"edits": [{"kind": "evaluator", "op": "rewrite", "text": "P"}]})
    with pytest.raises(ValueError, match="Cannot edit tool"):
        derive(parent, "skill", {"edits": [{"kind": "tool", "op": "add", "text": "P"}]})
