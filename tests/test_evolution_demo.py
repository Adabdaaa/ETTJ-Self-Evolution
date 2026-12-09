# 验证早期进化实验的基本候选及评分流程。
import pytest

# 调用 `pytest.importorskip` 处理本步数据。
pytest.importorskip("langchain_ollama")

from scripts.try_evolution import query_tool, score, seed


# 独立复现 `numeric_score_accepts_equivalent_numbers_but_not_wrappers_or_booleans` 对应的回归场景。
def test_numeric_score_accepts_equivalent_numbers_but_not_wrappers_or_booleans():
    # 断言 `score('290.0', 290)`，把这条预期固定为回归检查。
    assert score("290.0", 290)
    # 断言 `not score('{"result": 290}', 290)`，把这条预期固定为回归检查。
    assert not score('{"result": 290}', 290)
    # 断言 `not score('true', 1)`，把这条预期固定为回归检查。
    assert not score("true", 1)
    # 断言 `not score('1', True)`，把这条预期固定为回归检查。
    assert not score("1", True)


# 独立复现 `fixture_query_rejects_mutation` 对应的回归场景。
def test_fixture_query_rejects_mutation(tmp_path):
    # 按 `tmp_path / 'fixture.sqlite'` 计算，保存为本次评估使用的合成数据夹具。
    fixture = tmp_path / "fixture.sqlite"
    # 调用 `seed` 处理本步数据。
    seed(fixture)
    # 调用 `query_tool` 处理本步数据，保存为供模型选择的工具。
    tool = query_tool(fixture)
    # 向下游发起当前调用，保存为父版本对应的验证记录。
    before = tool.invoke({"sql": "SELECT COUNT(*) FROM quotes"})
    # 断言 `'"rows": [[39]]' in before`，把这条预期固定为回归检查。
    assert '"rows": [[39]]' in before
    # 断言 `tool.invoke({'sql': 'DELETE FROM quotes'}).startswith('SQL error:')`，把这条预期固定为回归检查。
    assert tool.invoke({"sql": "DELETE FROM quotes"}).startswith("SQL error:")
    # 断言 `tool.invoke({'sql': "ATTACH DATABASE ':memory:' AS extra"}).startswith('SQL error:')`，把这条预期固定为回归检查。
    assert tool.invoke({"sql": "ATTACH DATABASE ':memory:' AS extra"}).startswith("SQL error:")
    # 断言 `tool.invoke({'sql': 'SELECT COUNT(*) FROM quotes'}) == before`，把这条预期固定为回归检查。
    assert tool.invoke({"sql": "SELECT COUNT(*) FROM quotes"}) == before


# 独立复现 `fixture_id_pattern_matches_standalone_case_ids` 对应的回归场景。
def test_fixture_id_pattern_matches_standalone_case_ids():
    from scripts.try_evolution import CASE_ID

    # 断言 `CASE_ID.sub('<case>', "询价单 'A104'") == "询价单 '<case>'"`，把这条预期固定为回归检查。
    assert CASE_ID.sub("<case>", "询价单 'A104'") == "询价单 '<case>'"
    # 断言 `CASE_ID.search('a104') is not None`，把这条预期固定为回归检查。
    assert CASE_ID.search("a104") is not None
