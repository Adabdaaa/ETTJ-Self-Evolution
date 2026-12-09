# 验证合成数据、组件编辑和对照实验约束。
from ettj.experiment import decide, derive, ExperimentVersion, benchmark


# 独立复现 `validation_accepts_gain_without_regressing_and_preserves_other_components` 对应的回归场景。
def test_validation_accepts_gain_without_regressing_and_preserves_other_components():
    # 调用 `ExperimentVersion` 处理本步数据，保存为当前获准的父版本。
    parent = ExperimentVersion("P", (("existing", "text"),), ())
    # 调用 `derive` 处理本步数据，保存为等待验证的候选版本。
    child = derive(parent, "skill", {"name": "new", "text": "Instructions"})
    # 断言 `child.parent == parent.version`，把这条预期固定为回归检查。
    assert child.parent == parent.version
    # 断言 `child.skills == (('existing', 'text'), ('new', 'Instructions'))`，把这条预期固定为回归检查。
    assert child.skills == (("existing", "text"), ("new", "Instructions"))
    # 断言 `decide({'a': True, 'b': False}, {'a': True, 'b': True})`，把这条预期固定为回归检查。
    assert decide({"a": True, "b": False}, {"a": True, "b": True})
    # 断言 `not decide({'a': True, 'b': False}, {'a': False, 'b': True})`，把这条预期固定为回归检查。
    assert not decide({"a": True, "b": False}, {"a": False, "b": True})
    # 断言 `not decide({'a': False}, {'a': False})`，把这条预期固定为回归检查。
    assert not decide({"a": False}, {"a": False})


# 独立复现 `benchmark_has_disjoint_splits_and_repeatable_fixture` 对应的回归场景。
def test_benchmark_has_disjoint_splits_and_repeatable_fixture(tmp_path):
    # 按 `tmp_path / 'first.sqlite'` 计算，保存为`first`。
    first = tmp_path / "first.sqlite"
    # 按 `tmp_path / 'second.sqlite'` 计算，保存为`second`。
    second = tmp_path / "second.sqlite"
    # 调用 `benchmark` 处理本步数据，保存为`splits`。
    splits = benchmark(first)
    # 断言 `splits == benchmark(second)`，把这条预期固定为回归检查。
    assert splits == benchmark(second)
    # 断言 `first.read_bytes() == second.read_bytes()`，把这条预期固定为回归检查。
    assert first.read_bytes() == second.read_bytes()
    # 断言 `{key: len(tasks) for key, tasks in splits.items()} == {'development': 10, 'validation': 10, 'test': 10}`，把这条预期固定为回归检查。
    assert {key: len(tasks) for key, tasks in splits.items()} == {
        "development": 10, "validation": 10, "test": 10,
    }
    # 断言 `len({task[0] for group in splits.values() for task in group}) == 30`，把这条预期固定为回归检查。
    assert len({task[0] for group in splits.values() for task in group}) == 30


# 独立复现 `second_generation_uses_accepted_parent` 对应的回归场景。
def test_second_generation_uses_accepted_parent(tmp_path, monkeypatch):
    import json
    from types import SimpleNamespace

    from scripts import compare_evolution as experiment

    # 汇集成列表，保存为`observed`。
    observed = []

    # 封装 `evaluate` 对应的职责；输入为 本轮使用的模型、当前 Harness 版本、本次评估使用的合成数据夹具、`tasks`。
    def evaluate(model, version, fixture, tasks, container, repeats=1):
        # 将本项记入有序记录。
        observed.append((tasks, version))
        # 按 `version.parent is not None` 计算，保存为`has_new_prompt`。
        has_new_prompt = version.parent is not None
        # 按 `tasks == ['validate'] and has_new_prompt` 计算，保存为`correct`。
        correct = tasks == ["validate"] and has_new_prompt
        # 汇集成列表，将结果交回调用方。
        return [{"id": "test", "correct": correct, "question": "question", "expected": 1,
                 "answer": "1" if correct else "0", "messages": [], "seconds": 0}]

    # 封装 `Proposals` 对应的职责。
    class Proposals:
        # 封装 `invoke` 对应的职责；输入为 `_messages`。
        def invoke(self, _messages):
            # 调用 `SimpleNamespace` 处理本步数据，将结果交回调用方。
            return SimpleNamespace(usage_metadata=None, content='{"text":"Verify the returned value."}')

    # 调用 `monkeypatch.setattr` 处理本步数据。
    monkeypatch.setattr(experiment, "evaluate", evaluate)
    # 调用 `experiment.evolve` 处理本步数据，保存为`final`。
    final = experiment.evolve("prompt", tmp_path / "prompt", None, Proposals(), None,
                              {"development": ["develop"], "validation": ["validate"]}, 2, None)
    # 将 JSON 文本解析成对象，保存为`rounds`。
    rounds = json.loads((tmp_path / "prompt" / "rounds.json").read_text(encoding="utf-8"))
    # 断言 `rounds[0]['accepted']`，把这条预期固定为回归检查。
    assert rounds[0]["accepted"]
    # 断言 `not rounds[1]['accepted']`，把这条预期固定为回归检查。
    assert not rounds[1]["accepted"]
    # 断言 `rounds[1]['parent'] == rounds[0]['candidate'] == final.version`，把这条预期固定为回归检查。
    assert rounds[1]["parent"] == rounds[0]["candidate"] == final.version
    # 断言 `[version.version for tasks, version in observed if tasks == ['develop']] == [experiment.BASELINE.ver…`，把这条预期固定为回归检查。
    assert [version.version for tasks, version in observed if tasks == ["develop"]] == [
        experiment.BASELINE.version, final.version,
    ]


# 独立复现 `kebab_case_component_is_normalized_without_accepting_paths` 对应的回归场景。
def test_kebab_case_component_is_normalized_without_accepting_paths():
    import pytest

    from ettj.experiment import component_name

    # 断言 `component_name('latest-valid-quote') == 'latest_valid_quote'`，把这条预期固定为回归检查。
    assert component_name("latest-valid-quote") == "latest_valid_quote"
    # 用上下文管理器管理 `pytest.raises(ValueError)` 的生命周期。
    with pytest.raises(ValueError):
        # 调用 `component_name` 处理本步数据。
        component_name("../query")
    # 用上下文管理器管理 `pytest.raises(ValueError)` 的生命周期。
    with pytest.raises(ValueError):
        # 调用 `component_name` 处理本步数据。
        component_name("read-skill")


# 独立复现 `stage_two_split_has_ten_task_types_and_disjoint_instances` 对应的回归场景。
def test_stage_two_split_has_ten_task_types_and_disjoint_instances(tmp_path):
    # 调用 `benchmark` 处理本步数据，保存为`splits`。
    splits = benchmark(tmp_path / "stage2.sqlite", stage_two=True)
    # 断言 `{name: len(rows) for name, rows in splits.items()} == {'development': 20, 'validation': 10, 'test': 20}`，把这条预期固定为回归检查。
    assert {name: len(rows) for name, rows in splits.items()} == {
        "development": 20, "validation": 10, "test": 20,
    }
    # 逐项转换输入并收集结果，保存为`batches`。
    batches = [{question.split("。")[0] for _, question, _ in rows} for rows in splits.values()]
    # 断言 `not (batches[0] & batches[1] or batches[0] & batches[2] or batches[1] & batches[2])`，把这条预期固定为回归检查。
    assert not (batches[0] & batches[1] or batches[0] & batches[2] or batches[1] & batches[2])
    # 断言 `all(({task[0].split('-')[-1] for task in rows} == {str(i) for i in range(1, 11)} for rows in splits.…`，把这条预期固定为回归检查。
    assert all({task[0].split("-")[-1] for task in rows} == {str(i) for i in range(1, 11)}
               for rows in splits.values())


# 独立复现 `free_rewrites_merges_and_deletes_without_touching_parent` 对应的回归场景。
def test_free_rewrites_merges_and_deletes_without_touching_parent():
    # 调用 `ExperimentVersion` 处理本步数据，保存为当前获准的父版本。
    parent = ExperimentVersion("original", (("old", "first"), ("extra", "second")), ())
    # 组织 `edits` 字段，保存为`proposal`。
    proposal = {"edits": [
        {"kind": "prompt", "op": "rewrite", "text": "Revised behavior"},
        {"kind": "skill", "op": "merge", "name": "merged", "sources": ["old", "extra"],
         "text": "Combined text"},
        {"kind": "tool", "op": "add", "name": "generated", "text": "def run(payload): return payload",
         "description": "A tool"},
    ]}
    # 调用 `derive` 处理本步数据，保存为等待验证的候选版本。
    child = derive(parent, "free", proposal)
    # 断言 `child.prompt == 'Revised behavior'`，把这条预期固定为回归检查。
    assert child.prompt == "Revised behavior"
    # 断言 `child.skills == (('merged', 'Combined text'),)`，把这条预期固定为回归检查。
    assert child.skills == (("merged", "Combined text"),)
    # 断言 `child.tools[0][0] == 'generated'`，把这条预期固定为回归检查。
    assert child.tools[0][0] == "generated"
    # 断言 `len(parent.skills) == 2`，把这条预期固定为回归检查。
    assert len(parent.skills) == 2
    # 调用 `derive` 处理本步数据，保存为`grandchild`。
    grandchild = derive(child, "free", {"edits": [
        {"kind": "tool", "op": "delete", "name": "generated"},
        {"kind": "skill", "op": "modify", "name": "merged", "text": "Replacement"},
    ]})
    # 断言 `grandchild.tools == ()`，把这条预期固定为回归检查。
    assert grandchild.tools == ()
    # 断言 `grandchild.skills == (('merged', 'Replacement'),)`，把这条预期固定为回归检查。
    assert grandchild.skills == (("merged", "Replacement"),)
    # 断言 `grandchild.parent == child.version`，把这条预期固定为回归检查。
    assert grandchild.parent == child.version


# 独立复现 `free_cannot_edit_fixed_components_or_escape_group` 对应的回归场景。
def test_free_cannot_edit_fixed_components_or_escape_group():
    import pytest

    # 调用 `ExperimentVersion` 处理本步数据，保存为当前获准的父版本。
    parent = ExperimentVersion("P", (), ())
    # 用上下文管理器管理 `pytest.raises(ValueError, match='Cannot edit evaluator')` 的生命周期。
    with pytest.raises(ValueError, match="Cannot edit evaluator"):
        # 调用 `derive` 处理本步数据。
        derive(parent, "free", {"edits": [{"kind": "evaluator", "op": "rewrite", "text": "P"}]})
    # 用上下文管理器管理 `pytest.raises(ValueError, match='Cannot edit tool')` 的生命周期。
    with pytest.raises(ValueError, match="Cannot edit tool"):
        # 调用 `derive` 处理本步数据。
        derive(parent, "skill", {"edits": [{"kind": "tool", "op": "add", "text": "P"}]})
