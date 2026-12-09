"""Read and write a bounded virtual candidate tree through five tools."""

import json
import re

from langchain_core.tools import StructuredTool

from ettj.autonomous import CandidateLab, PAYLOAD_PROTOCOL, limited_json


class MinimalWorkspace(CandidateLab):
    def tree(self):
        version = self.current
        files = {
            "prompt.md": version.prompt,
            "host/facts.md": self.facts,
            "host/runtime.md": PAYLOAD_PROTOCOL,
            "host/history.json": limited_json(self.history),
            "host/status.json": limited_json({
                "version": version.version, "group": self.group, "edits": self.edits,
                "tool_tests": self.tool_tests, "development_reruns": self.dev_runs,
            }),
        }
        files.update({f"skills/{name}.md": text for name, text in version.skills})
        files.update({f"tools/{name}.json": json.dumps({"description": description, "source": source},
                                                      ensure_ascii=False)
                      for name, description, source in version.tools})
        files.update({f"development/{key}.json": limited_json({
            "case": key, "question": task[1], "trace": self.traces.get(key, {}).get("answer"),
            "passed": self.traces.get(key, {}).get("correct"), "reference": task[2],
            "recent_calls": [call for msg in self.traces.get(key, {}).get("messages", [])
                             for call in msg.get("tool_calls", [])][-2:],
        }) for key, task in self.cases.items()})
        return files

    def write(self, path, content, operation):
        if path == "prompt.md" and operation in {"write", "append"}:
            return self.edit([{"kind": "prompt", "op": "rewrite" if operation == "write" else "append",
                               "text": content}])
        match = re.fullmatch(r"(skills)/([a-z][a-z0-9_]{0,63})\.md|(tools)/([a-z][a-z0-9_]{0,63})\.json", path)
        if not match or operation not in {"write", "delete"}:
            return "Only candidate prompt.md, skills/<name>.md and tools/<name>.json are editable"
        kind = "skill" if match[1] else "tool"
        name = match[2] or match[4]
        exists = path in self.tree()
        if operation == "delete":
            return self.edit([{"kind": kind, "name": name, "op": "delete"}])
        edit = {"kind": kind, "name": name, "op": "modify" if exists else "add", "text": content}
        if kind == "tool":
            try:
                data = json.loads(content)
                edit.update(text=data["source"], description=data["description"])
            except (ValueError, TypeError, KeyError):
                return "Tool file must be a JSON object with description and Python source strings"
        return self.edit([edit])

    def tools(self):
        def list_files(prefix: str = "") -> str:
            """List virtual paths; host and development paths are read only."""
            return limited_json([path for path in self.tree() if path.startswith(prefix)])

        def read_file(path: str, offset: int = 0) -> str:
            """Read a virtual file by its listed path, at a character offset."""
            text = self.tree().get(path)
            if text is None or offset < 0:
                return "Unknown file or offset"
            return limited_json({"text": text[offset:offset + 1600],
                                 "next": offset + 1600 if len(text) > offset + 1600 else None})

        def edit_file(path: str, content: str = "", operation: str = "write") -> str:
            """Write or delete a candidate file; append is available for prompt.md. Tool JSON has description and source."""
            return self.write(path, content, operation)

        def test(target: str, payload: dict | None = None, expected: object = None) -> str:
            """Run one development case by its virtual path, or a Docker self-test for a named tools/ file."""
            if target.startswith("development/") and target.endswith(".json"):
                return self.dev_case(target.removeprefix("development/").removesuffix(".json"))
            if target.startswith("tools/") and target.endswith(".json") and payload is not None:
                return self.test_tool(target.removeprefix("tools/").removesuffix(".json"), payload, expected)
            return "Supply a listed development path, or a candidate Tool path with payload and expected"

        def submit() -> str:
            """Submit the exact current candidate for independent validation."""
            return self.submit()

        return [StructuredTool.from_function(func) for func in
                (list_files, read_file, edit_file, test, submit)]
