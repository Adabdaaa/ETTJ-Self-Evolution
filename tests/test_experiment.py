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

    def evaluate(model, version, fixture, tasks, container):
        observed.append((tasks, version))
        has_new_prompt = version.parent is not None
        correct = tasks == ["validate"] and has_new_prompt
        return [{"id": "test", "correct": correct, "question": "question", "expected": 1,
                 "answer": "1" if correct else "0", "messages": []}]

    class Proposals:
        def invoke(self, _messages):
            return SimpleNamespace(content='{"text":"Verify the returned value."}')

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
