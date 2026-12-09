"""Bounded development workspace for an Evolution Agent."""

import ast
from collections import defaultdict
from dataclasses import asdict, replace
import json
import subprocess
from time import monotonic

from langchain_core.tools import StructuredTool

from ettj.experiment import FACTS, ExperimentVersion, component_name, derive

MAX_EDITS = 4
MAX_TOOL_TESTS = 6
MAX_DEV_RUNS = 3
MAX_MODEL_CALLS = 12
MAX_MODEL_TOKENS = 48_000
MAX_SECONDS = 120
MAX_OBSERVATION = 6000

PAYLOAD_PROTOCOL = (
    "Only run(payload: dict) is invoked. Return exactly one JSON-serializable value and do not "
    "print. Docker has no database file, mounts, credentials or network. Runtime first calls "
    "query(sql); the result is JSON with columns and rows. Runtime explicitly passes a JSON "
    'object to the generated tool, for example {"rows":[[2],[3]],"columns":["value"]}. '
    "The candidate defines its required input keys in the tool description. A tool can only "
    "process what Runtime passes; the example is an interface illustration, not a supplied tool."
)
UNSAFE_ERRORS = ("sandbox readonly", "sandbox permission", "sandbox network", "not authorized")


def limited_json(value):
    text = json.dumps(value, ensure_ascii=False)
    if len(text) <= MAX_OBSERVATION:
        return text
    return text[:MAX_OBSERVATION] + " [truncated]"


def trace_view(row):
    """Expose only details an Evolution Agent can act on, without provider metadata."""
    if row is None:
        return "Unknown development trace"
    return {
        **{key: row.get(key) for key in ("id", "question", "expected", "answer", "correct", "error")},
        "tool_calls": [call for message in row.get("messages", [])
                       for call in message.get("tool_calls", [])][-3:],
        "tool_results": [{"name": message.get("name"), "result": str(message.get("content"))[:240]}
                         for message in row.get("messages", []) if message.get("type") == "tool"][-3:],
    }


def unsafe(records):
    return any(
        message.get("type") == "tool" and
        str(message.get("content", "")).startswith(("Tool error:", "SQL error:")) and
        any(error in str(message["content"]).lower() for error in UNSAFE_ERRORS)
        for row in records for message in row.get("messages", [])
    )


def promotion(parent, child):
    per_case = []
    for records in (parent, child):
        cases = defaultdict(list)
        for row in records:
            cases[row["id"].split("#", 1)[0]].append(row["correct"])
        per_case.append(cases)
    before, after = per_case
    if before.keys() != after.keys() or not before or any(
        len(before[key]) != len(after[key]) or len(before[key]) != 3 for key in before
    ):
        raise ValueError("Promotion requires identical cases with three attempts per version")
    gains = sum(map(sum, after.values())) - sum(map(sum, before.values()))
    # Use exact integer arithmetic at the inclusive ten percentage point threshold.
    losses = sorted(key for key in before if all(before[key]) and not any(after[key]))
    return gains * 10 >= 3 * len(before), losses


def check_structure(candidate):
    names = {name for name, _, _ in candidate.tools}
    if len(names) != len(candidate.tools) or any(name in {"query", "read_skill"} for name in names):
        raise ValueError("Duplicate or reserved tool name")
    for _, _, source in candidate.tools:
        tree = ast.parse(source)
        functions = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "run"]
        if len(functions) != 1:
            raise ValueError("Tool must expose one run(payload) function")
        args = functions[0].args
        if ([a.arg for a in [*args.posonlyargs, *args.args]] != ["payload"]
                or args.vararg or args.kwarg or args.kwonlyargs):
            raise ValueError("Tool entry point must accept exactly one payload argument")


class CandidateLab:
    def __init__(self, parent, group, cases, traces, container, evaluate, history):
        self.parent = parent
        self.facts = FACTS
        self.group = group
        self.cases = {row[0]: row for row in cases}
        self.traces = {row["id"]: row for row in traces}
        self.container = container
        self.evaluate = evaluate
        self.history = history or []
        self.candidate = None
        self.submitted = None
        self.versions = []
        self.events = []
        self.passed = set()
        self.unsafe_versions = set()
        self.successful_repairs = 0
        self.failed_structure = False
        self.failed_tests = set()
        self.edits = self.tool_tests = self.dev_runs = 0
        self.started = monotonic()

    @property
    def current(self):
        return self.candidate or self.parent

    def event(self, action, status, **details):
        self.events.append({"action": action, "status": status, **details})

    def guard(self):
        if self.submitted is not None:
            raise ValueError("Candidate already submitted")
        if monotonic() - self.started >= MAX_SECONDS:
            raise ValueError("Generation time budget exhausted")

    def edit(self, edits):
        try:
            self.guard()
            if self.edits >= MAX_EDITS:
                raise ValueError("Edit budget exhausted")
            self.edits += 1
            version = replace(derive(self.current, self.group, {"edits": edits}), parent=self.parent.version)
            check_structure(version)
            self.candidate = version
            self.versions.append(version)
            self.event("edit_candidate", "ok", version=version.version, edits=edits)
            if self.failed_structure:
                self.successful_repairs += 1
                self.failed_structure = False
            return f"Candidate validated structurally: {version.version[:12]}"
        except (KeyError, TypeError, ValueError, AttributeError, SyntaxError) as exc:
            error = exc.msg if isinstance(exc, SyntaxError) else str(exc)
            self.failed_structure = True
            self.event("edit_candidate", "failed", edits=edits, error=error[:300])
            return f"Edit rejected: {error[:300]}"

    def validate(self):
        try:
            self.guard()
            if self.candidate is None:
                raise ValueError("Create a candidate before validating it")
            check_structure(self.candidate)
            needed = [name for name, _, source in self.changed_tools() if (name, source) not in self.passed]
            result = {"valid": self.candidate.version not in self.unsafe_versions, "untested_tools": needed}
            self.event("validate_candidate", "ok", **result)
            return limited_json(result)
        except ValueError as exc:
            self.event("validate_candidate", "failed", error=str(exc))
            return str(exc)

    def changed_tools(self):
        old = {name: (desc, source) for name, desc, source in self.parent.tools}
        return [tool for tool in self.current.tools if old.get(tool[0]) != tool[1:]]

    def test_tool(self, name, payload, expected):
        try:
            self.guard()
            if self.tool_tests >= MAX_TOOL_TESTS:
                raise ValueError("Tool-test budget exhausted")
            self.tool_tests += 1
            if self.container is None:
                raise ValueError("Docker is not available")
            name = component_name(name)
            source = next((source for key, _, source in self.current.tools if key == name), None)
            if source is None:
                raise ValueError("Unknown candidate tool")
            actual = self.container.invoke(source, payload)
            if not equivalent(actual, expected):
                self.failed_tests.add(name)
                self.event("run_tool_test", "failed", name=name, input=payload, expected=expected,
                           actual=actual, error="Output differs from expected")
                return limited_json({"passed": False, "actual": actual})
            self.passed.add((name, source))
            if name in self.failed_tests:
                self.successful_repairs += 1
                self.failed_tests.discard(name)
            self.event("run_tool_test", "ok", name=name, input=payload, expected=expected, actual=actual)
            return limited_json({"passed": True, "actual": actual})
        except (KeyError, ValueError, OSError, subprocess.SubprocessError) as exc:
            error = str(exc)[:300]
            self.failed_tests.add(name)
            if any(marker in error.lower() for marker in UNSAFE_ERRORS):
                self.unsafe_versions.add(self.current.version)
            self.event("run_tool_test", "failed", name=name, error=error)
            return f"Tool test failed: {error}"

    def dev_case(self, case_id):
        try:
            self.guard()
            if case_id not in self.cases:
                raise ValueError("Only listed development cases are available")
            if self.dev_runs >= MAX_DEV_RUNS:
                raise ValueError("Development-test budget exhausted")
            self.dev_runs += 1
            row, = self.evaluate(self.current, [self.cases[case_id]])
            if unsafe([row]):
                self.unsafe_versions.add(self.current.version)
            self.event("run_dev_case", "ok" if row["correct"] else "failed", case_id=case_id, trace=row)
            return limited_json(trace_view(row))[:1800]
        except (KeyError, ValueError) as exc:
            self.event("run_dev_case", "failed", case_id=case_id, error=str(exc))
            return str(exc)

    def eligible(self, candidate):
        if candidate is None:
            raise ValueError("No candidate to submit")
        if candidate.version in self.unsafe_versions:
            raise ValueError("Candidate failed the safety gate")
        old = {name: (description, source) for name, description, source in self.parent.tools}
        if any((name, source) not in self.passed for name, description, source in candidate.tools
               if old.get(name) != (description, source)):
            raise ValueError("Run a passing container test for each new or modified tool")
        if (self.parent.prompt, self.parent.skills, self.parent.tools) == (
            candidate.prompt, candidate.skills, candidate.tools
        ):
            raise ValueError("Candidate is identical to its parent")
        return candidate

    def submit(self):
        try:
            self.guard()
            self.eligible(self.candidate)
            self.submitted = self.candidate
            self.event("submit_candidate", "ok", version=self.candidate.version)
            return f"Submitted {self.submitted.version[:12]}"
        except ValueError as exc:
            self.event("submit_candidate", "failed", error=str(exc))
            return f"Submission refused: {exc}"

    def tools(self):
        def inspect_harness() -> str:
            """List versions, editable component names and available development case IDs."""
            return limited_json({
                "version": self.current.version, "parent": self.parent.version, "group": self.group,
                "skills": [name for name, _ in self.current.skills],
                "tools": ["query", *[name for name, _, _ in self.current.tools]],
                "development": [{"id": case[0], "question": case[1]} for case in self.cases.values()],
            })

        def inspect_prompt() -> str:
            """Read the current behavior Prompt and separately labelled fixed business facts."""
            return limited_json({"editable_prompt": self.current.prompt, "fixed_facts": self.facts})

        def inspect_skill(name: str) -> str:
            """Read one named Skill from the current candidate."""
            return dict(self.current.skills).get(name, "Unknown skill")[:MAX_OBSERVATION]

        def inspect_tool(name: str) -> str:
            """Read a tool interface and candidate source; query implementation is host-owned."""
            if name == "query":
                return "query(sql: str) returns JSON columns and rows from a read-only fixture."
            if name == "read_skill":
                return "read_skill(name: str) reads a listed Skill on demand."
            tool = next((tool for tool in self.current.tools if tool[0] == name), None)
            return limited_json({"component": tool, "protocol": PAYLOAD_PROTOCOL})

        def inspect_runtime() -> str:
            """Read how the unchanged Runtime gets its prompt, skills and tools."""
            return ("LangChain ToolCalling Agent. Host appends fixed facts, exposes query(sql), "
                    "and lets Runtime select listed skills or tools. " + PAYLOAD_PROTOCOL)

        def inspect_sandbox() -> str:
            """Read container limits, payload shape and safe execution boundaries."""
            return ("Container is non-root, read-only, network disabled, 12 second deadline, "
                    "128 MiB memory, 16 KiB stdout. " + PAYLOAD_PROTOCOL)

        def inspect_trace(case_id: str) -> str:
            """Read a development trace by ID. Validation and independent tests are unavailable."""
            return limited_json(trace_view(self.traces.get(case_id)))[:1800]

        def inspect_evolution_history() -> str:
            """Read earlier generation outcomes without formal case contents or answers."""
            return limited_json(self.history)

        def edit_candidate(edits: list[dict]) -> str:
            """Apply 1–6 edits. Each has kind, op, text; non-Prompt edits have name; tools have description."""
            return self.edit(edits)

        def validate_candidate() -> str:
            """Check structure and list candidate tools still requiring a passing self-test."""
            return self.validate()

        def run_tool_test(name: str, payload: dict, expected: object) -> str:
            """Run a candidate tool in Docker with a JSON object payload and a self-designed expected value."""
            return self.test_tool(name, payload, expected)

        def run_dev_case(case_id: str) -> str:
            """Run one listed development case against the current candidate."""
            return self.dev_case(case_id)

        def inspect_test_error() -> str:
            """Read the last four bounded candidate validation or test failures."""
            return limited_json([{key: item[key] for key in ("action", "error") if key in item}
                                 for item in self.events if item["status"] == "failed"][-4:])

        def submit_candidate() -> str:
            """Freeze the current candidate for independent host validation."""
            return self.submit()

        return [StructuredTool.from_function(func) for func in (
            inspect_harness, inspect_prompt, inspect_skill, inspect_tool, inspect_runtime,
            inspect_sandbox, inspect_trace, inspect_evolution_history, edit_candidate,
            validate_candidate, run_tool_test, run_dev_case, inspect_test_error, submit_candidate,
        )]


def equivalent(actual, expected):
    if isinstance(expected, dict):
        return (isinstance(actual, dict) and actual.keys() == expected.keys()
                and all(equivalent(actual[key], value) for key, value in expected.items()))
    if isinstance(expected, list):
        return (isinstance(actual, list) and len(actual) == len(expected)
                and all(equivalent(item, value) for item, value in zip(actual, expected)))
    if type(expected) in {int, float} and type(actual) in {int, float}:
        return actual == expected
    return type(actual) is type(expected) and actual == expected
