# 验证虚拟文件路径、五工具接口与权限限制。
from ettj.experiment import ExperimentVersion
from ettj.minimal import MinimalWorkspace


# 独立复现 `minimal_tree_has_five_tools_and_no_host_write` 对应的回归场景。
def test_minimal_tree_has_five_tools_and_no_host_write():
    # 调用 `ExperimentVersion` 处理本步数据，保存为当前 Harness 版本。
    version = ExperimentVersion("Original", (), ())
    # 调用 `MinimalWorkspace` 处理本步数据，保存为本轮候选工作台。
    lab = MinimalWorkspace(version, "tool", [], [], None, None, [])
    # 断言 `[tool.name for tool in lab.tools()] == ['list_files', 'read_file', 'edit_file', 'test', 'submit']`，把这条预期固定为回归检查。
    assert [tool.name for tool in lab.tools()] == ["list_files", "read_file", "edit_file", "test", "submit"]
    # 断言 `'Only candidate' in lab.write('host/facts.md', 'change', 'write')`，把这条预期固定为回归检查。
    assert "Only candidate" in lab.write("host/facts.md", "change", "write")
    # 断言 `'Only candidate' in lab.write('../prompt.md', 'change', 'write')`，把这条预期固定为回归检查。
    assert "Only candidate" in lab.write("../prompt.md", "change", "write")
    # 断言 `'Cannot edit prompt' in lab.write('prompt.md', 'change', 'write')`，把这条预期固定为回归检查。
    assert "Cannot edit prompt" in lab.write("prompt.md", "change", "write")
    # 断言 `lab.candidate is None`，把这条预期固定为回归检查。
    assert lab.candidate is None


# 独立复现 `minimal_tool_requires_passing_test_before_submission` 对应的回归场景。
def test_minimal_tool_requires_passing_test_before_submission():
    # 封装 `Sandbox` 对应的职责。
    class Sandbox:
        # 封装 `invoke` 对应的职责；输入为 `_source`、运行时传给候选工具的 JSON 数据。
        def invoke(self, _source, payload):
            # 从 `payload` 提取 `'value'` 对应的数据，将结果交回调用方。
            return payload["value"]

    # 调用 `MinimalWorkspace` 处理本步数据，保存为本轮候选工作台。
    lab = MinimalWorkspace(ExperimentVersion("P", (), ()), "tool", [], [], Sandbox(), None, [])
    # 按记录的标识重建索引，保存为当前暴露给模型的工具集合。
    tools = {tool.name: tool for tool in lab.tools()}
    # 断言 `'validated' in tools['edit_file'].invoke({'path': 'tools/example.json', 'content': '{"description":"…`，把这条预期固定为回归检查。
    assert "validated" in tools["edit_file"].invoke({
        "path":"tools/example.json",
        "content":'{"description":"Read value","source":"def run(payload): return payload[\u0027value\u0027]"}',
    })
    # 断言 `'passing container test' in tools['submit'].invoke({})`，把这条预期固定为回归检查。
    assert "passing container test" in tools["submit"].invoke({})
    # 断言 `'"passed": true' in tools['test'].invoke({'target': 'tools/example.json', 'payload': {'value': 2}, '…`，把这条预期固定为回归检查。
    assert '"passed": true' in tools["test"].invoke({
        "target":"tools/example.json","payload":{"value":2},"expected":2,
    })
    # 断言 `tools['submit'].invoke({}).startswith('Submitted')`，把这条预期固定为回归检查。
    assert tools["submit"].invoke({}).startswith("Submitted")
