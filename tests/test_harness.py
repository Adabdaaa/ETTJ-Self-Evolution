# 验证 Harness 加载和技能按需读取。
from ettj.harness import load_harness


# 独立复现 `loaded_harness_pins_prompt_and_skill_content` 对应的回归场景。
def test_loaded_harness_pins_prompt_and_skill_content(tmp_path):
    # 按 `tmp_path / 'prompt.md'` 计算，保存为准备交给模型的提示词。
    prompt = tmp_path / "prompt.md"
    # 按指定编码写出文本。
    prompt.write_text("Original instructions", encoding="utf-8")
    # 按 `tmp_path / 'skills' / 'summaries' / 'SKILL.md'` 计算，保存为`skill`。
    skill = tmp_path / "skills" / "summaries" / "SKILL.md"
    # 创建本轮所需目录。
    skill.parent.mkdir(parents=True)
    # 按指定编码写出文本。
    skill.write_text("# Summaries\nSummarize findings.\nFull instructions.", encoding="utf-8")

    # 调用 `load_harness` 处理本步数据，保存为`snapshot`。
    snapshot = load_harness(tmp_path)
    # 按指定编码写出文本。
    prompt.write_text("Changed instructions", encoding="utf-8")
    # 按指定编码写出文本。
    skill.write_text("# Changed", encoding="utf-8")

    # 断言 `snapshot.prompt == 'Original instructions'`，把这条预期固定为回归检查。
    assert snapshot.prompt == "Original instructions"
    # 断言 `snapshot.skills['summaries'].endswith('Full instructions.')`，把这条预期固定为回归检查。
    assert snapshot.skills["summaries"].endswith("Full instructions.")
    # 断言 `load_harness(tmp_path).version != snapshot.version`，把这条预期固定为回归检查。
    assert load_harness(tmp_path).version != snapshot.version


# 独立复现 `agent_loads_skill_on_demand` 对应的回归场景。
def test_agent_loads_skill_on_demand(tmp_path, monkeypatch):
    from ettj.agents import sql_agent

    # 按指定编码写出文本。
    (tmp_path / "prompt.md").write_text("Candidate prompt", encoding="utf-8")
    # 按 `tmp_path / 'skills' / 'summaries' / 'SKILL.md'` 计算，保存为`skill`。
    skill = tmp_path / "skills" / "summaries" / "SKILL.md"
    # 创建本轮所需目录。
    skill.parent.mkdir(parents=True)
    # 按指定编码写出文本。
    skill.write_text("# Summaries\nSummarize findings.\nUse deterministic totals.", encoding="utf-8")
    # 调用 `load_harness` 处理本步数据，保存为`snapshot`。
    snapshot = load_harness(tmp_path)
    # 调用 `monkeypatch.setattr` 处理本步数据。
    monkeypatch.setattr(sql_agent, "create_agent", lambda model, **options: options)

    # 调用 `sql_agent.build_sql_agent` 处理本步数据，保存为`agent_options`。
    agent_options = sql_agent.build_sql_agent(model=object(), tools=[], harness=snapshot)
    # 断言 `'Candidate prompt' in agent_options['system_prompt']`，把这条预期固定为回归检查。
    assert "Candidate prompt" in agent_options["system_prompt"]
    # 断言 `'Summarize findings.' in agent_options['system_prompt']`，把这条预期固定为回归检查。
    assert "Summarize findings." in agent_options["system_prompt"]
    # 断言 `'Use deterministic totals.' not in agent_options['system_prompt']`，把这条预期固定为回归检查。
    assert "Use deterministic totals." not in agent_options["system_prompt"]
    # 从 `agent_options` 提取 `'tools'` 对应的数据，保存为`(skill_tool,)`。
    skill_tool, = agent_options["tools"]
    # 断言 `skill_tool.invoke({'name': 'summaries'}) == snapshot.skills['summaries']`，把这条预期固定为回归检查。
    assert skill_tool.invoke({"name": "summaries"}) == snapshot.skills["summaries"]


# 独立复现 `default_agent_keeps_original_prompt_and_tools` 对应的回归场景。
def test_default_agent_keeps_original_prompt_and_tools(monkeypatch):
    from ettj.agents import sql_agent

    # 调用 `monkeypatch.setattr` 处理本步数据。
    monkeypatch.setattr(sql_agent, "create_agent", lambda model, **options: options)
    # 调用 `sql_agent.build_sql_agent` 处理本步数据，保存为`agent_options`。
    agent_options = sql_agent.build_sql_agent(model=object())

    # 断言 `agent_options['system_prompt'] == sql_agent.load_system_prompt()`，把这条预期固定为回归检查。
    assert agent_options["system_prompt"] == sql_agent.load_system_prompt()
    # 断言 `agent_options['tools'] == list(sql_agent.SQL_TOOLS)`，把这条预期固定为回归检查。
    assert agent_options["tools"] == list(sql_agent.SQL_TOOLS)
