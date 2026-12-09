from ettj.experiment import ExperimentVersion
from ettj.minimal import MinimalWorkspace


def test_minimal_tree_has_five_tools_and_no_host_write():
    version = ExperimentVersion("Original", (), ())
    lab = MinimalWorkspace(version, "tool", [], [], None, None, [])
    assert [tool.name for tool in lab.tools()] == ["list_files", "read_file", "edit_file", "test", "submit"]
    assert "Only candidate" in lab.write("host/facts.md", "change", "write")
    assert "Only candidate" in lab.write("../prompt.md", "change", "write")
    assert "Cannot edit prompt" in lab.write("prompt.md", "change", "write")
    assert lab.candidate is None


def test_minimal_tool_requires_passing_test_before_submission():
    class Sandbox:
        def invoke(self, _source, payload):
            return payload["value"]

    lab = MinimalWorkspace(ExperimentVersion("P", (), ()), "tool", [], [], Sandbox(), None, [])
    tools = {tool.name: tool for tool in lab.tools()}
    assert "validated" in tools["edit_file"].invoke({
        "path":"tools/example.json",
        "content":'{"description":"Read value","source":"def run(payload): return payload[\u0027value\u0027]"}',
    })
    assert "passing container test" in tools["submit"].invoke({})
    assert '"passed": true' in tools["test"].invoke({
        "target":"tools/example.json","payload":{"value":2},"expected":2,
    })
    assert tools["submit"].invoke({}).startswith("Submitted")
