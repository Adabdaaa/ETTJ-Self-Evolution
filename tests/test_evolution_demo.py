import pytest

pytest.importorskip("langchain_ollama")

from scripts.try_evolution import query_tool, score, seed


def test_numeric_score_accepts_equivalent_numbers_but_not_wrappers_or_booleans():
    assert score("290.0", 290)
    assert not score('{"result": 290}', 290)
    assert not score("true", 1)
    assert not score("1", True)


def test_fixture_query_rejects_mutation(tmp_path):
    fixture = tmp_path / "fixture.sqlite"
    seed(fixture)
    tool = query_tool(fixture)
    before = tool.invoke({"sql": "SELECT COUNT(*) FROM quotes"})
    assert '"rows": [[39]]' in before
    assert tool.invoke({"sql": "DELETE FROM quotes"}).startswith("SQL error:")
    assert tool.invoke({"sql": "ATTACH DATABASE ':memory:' AS extra"}).startswith("SQL error:")
    assert tool.invoke({"sql": "SELECT COUNT(*) FROM quotes"}) == before


def test_fixture_id_pattern_matches_standalone_case_ids():
    from scripts.try_evolution import CASE_ID

    assert CASE_ID.sub("<case>", "询价单 'A104'") == "询价单 '<case>'"
    assert CASE_ID.search("a104") is not None
