from ettj.harness import load_harness


def test_loaded_harness_pins_prompt_and_skill_content(tmp_path):
    prompt = tmp_path / "prompt.md"
    prompt.write_text("Original instructions", encoding="utf-8")
    skill = tmp_path / "skills" / "summaries" / "SKILL.md"
    skill.parent.mkdir(parents=True)
    skill.write_text("# Summaries\nSummarize findings.\nFull instructions.", encoding="utf-8")

    snapshot = load_harness(tmp_path)
    prompt.write_text("Changed instructions", encoding="utf-8")
    skill.write_text("# Changed", encoding="utf-8")

    assert snapshot.prompt == "Original instructions"
    assert snapshot.skills["summaries"].endswith("Full instructions.")
    assert load_harness(tmp_path).version != snapshot.version


def test_agent_loads_skill_on_demand(tmp_path, monkeypatch):
    from ettj.agents import sql_agent

    (tmp_path / "prompt.md").write_text("Candidate prompt", encoding="utf-8")
    skill = tmp_path / "skills" / "summaries" / "SKILL.md"
    skill.parent.mkdir(parents=True)
    skill.write_text("# Summaries\nSummarize findings.\nUse deterministic totals.", encoding="utf-8")
    snapshot = load_harness(tmp_path)
    monkeypatch.setattr(sql_agent, "create_agent", lambda model, **options: options)

    agent_options = sql_agent.build_sql_agent(model=object(), tools=[], harness=snapshot)
    assert "Candidate prompt" in agent_options["system_prompt"]
    assert "Summarize findings." in agent_options["system_prompt"]
    assert "Use deterministic totals." not in agent_options["system_prompt"]
    skill_tool, = agent_options["tools"]
    assert skill_tool.invoke({"name": "summaries"}) == snapshot.skills["summaries"]


def test_default_agent_keeps_original_prompt_and_tools(monkeypatch):
    from ettj.agents import sql_agent

    monkeypatch.setattr(sql_agent, "create_agent", lambda model, **options: options)
    agent_options = sql_agent.build_sql_agent(model=object())

    assert agent_options["system_prompt"] == sql_agent.load_system_prompt()
    assert agent_options["tools"] == list(sql_agent.SQL_TOOLS)
