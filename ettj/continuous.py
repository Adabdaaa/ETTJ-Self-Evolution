"""Compact Evolution context and keep candidate authorization bound to a version."""

import json
from time import monotonic

from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.tools import StructuredTool

from ettj.autonomous import (
    CandidateLab, MAX_DEV_RUNS, MAX_EDITS, MAX_MODEL_CALLS, MAX_MODEL_TOKENS,
    MAX_SECONDS, MAX_TOOL_TESTS, limited_json,
)

OBSERVATIONS = {
    "inspect_harness", "inspect_prompt", "inspect_skill", "inspect_tool", "inspect_runtime",
    "inspect_sandbox", "inspect_trace", "inspect_evolution_history", "inspect_record",
}
DECISIONS = {"submit_candidate", "mark_candidate_ready", "discard_candidate"}


def compact_history(messages, keep=5):
    """Return a model-only projection without changing tool pairing or the audit log."""
    boundary = len(messages) - keep
    projected, seen = [], set()
    removed, duplicates = 0, 0
    for i, message in enumerate(messages):
        replacement = message
        if isinstance(message, ToolMessage) and i < boundary:
            content = str(message.content)
            key = (message.name, content)
            duplicate = key in seen and message.name in OBSERVATIONS
            seen.add(key)
            if len(content) > 240 or duplicate:
                # A retrieved archive window is not a new archive. Pointing back to its
                # response ID encourages the model to open nested envelopes indefinitely.
                if message.name == "inspect_record":
                    stub = f"Previously read record window: {content[:125]}"
                else:
                    stub = f"Observed via {message.name}: {content[:125]} [ref {message.tool_call_id}]"
                if duplicate:
                    stub = f"Duplicate observation from {message.name}; no new information."
                    duplicates += 1
                removed += max(0, len(content) - len(stub))
                replacement = message.model_copy(update={"content": stub})
        elif isinstance(message, AIMessage) and i < boundary and message.tool_calls:
            calls = []
            for call in message.tool_calls:
                raw = json.dumps(call["args"], ensure_ascii=False)
                if len(raw) > 450:
                    args = {"archived_call": call["id"]}
                    removed += len(raw) - len(json.dumps(args))
                    call = {**call, "args": args}
                calls.append(call)
            extra = {key: value for key, value in message.additional_kwargs.items()
                     if key != "tool_calls"}
            replacement = message.model_copy(update={"tool_calls": calls, "additional_kwargs": extra})
        projected.append(replacement)
    return projected, {"removed_chars": removed, "duplicate_observations": duplicates}


class Workspace(CandidateLab):
    def __init__(self, *args):
        super().__init__(*args)
        self.snapshots = {}
        self.authorized = None
        self.records = {}
        self.read_windows = set()
        self.budget = {"model_calls": 0, "tokens": 0}

    def budget_view(self):
        elapsed = monotonic() - self.started
        return {
            "model_calls": max(0, MAX_MODEL_CALLS - self.budget["model_calls"]),
            "tokens": max(0, MAX_MODEL_TOKENS - self.budget["tokens"]),
            "edits": MAX_EDITS - self.edits, "tool_tests": MAX_TOOL_TESTS - self.tool_tests,
            "development_retests": MAX_DEV_RUNS - self.dev_runs,
            "elapsed_seconds": round(elapsed, 2), "seconds_remaining": round(max(0, MAX_SECONDS - elapsed), 2),
            "candidate": self.candidate.version if self.candidate else None,
            "authorized": self.authorized.version if self.authorized else None,
            "tested_tools": [
                name for name, _, source in self.changed_tools() if (name, source) in self.passed
            ],
        }

    def mark_ready(self):
        try:
            self.guard()
            self.authorized = self.eligible(self.candidate)
            self.snapshots[self.authorized.version] = self.authorized
            self.event("mark_candidate_ready", "ok", version=self.authorized.version)
            return f"Authorized exact version {self.authorized.version}"
        except ValueError as exc:
            self.event("mark_candidate_ready", "failed", error=str(exc))
            return f"Not authorized: {exc}"

    def handoff(self):
        if self.submitted is None and self.authorized is not None:
            try:
                self.submitted = self.eligible(self.authorized)
                self.event("authorized_handoff", "ok", version=self.submitted.version)
            except ValueError as exc:
                self.event("authorized_handoff", "failed", error=str(exc))

    def restore(self, version):
        try:
            self.guard()
            self.candidate = self.snapshots[version]
            self.event("restore_candidate", "ok", version=version)
            return f"Restored {version}"
        except (KeyError, ValueError):
            return "Unknown snapshot or generation closed"

    def tools(self):
        base = {tool.name: tool for tool in super().tools()}
        original_tool = base["inspect_tool"]
        original_trace = base["inspect_trace"]

        def inspect_harness() -> str:
            """List candidate state, component names, and development case IDs."""
            return limited_json({
                "version": self.current.version, "scope": self.group,
                "skills": [{"name": name, "summary": " ".join(text.splitlines()[:2])[:100]}
                           for name, text in self.current.skills],
                "tools": [{"name": "query", "summary": "read-only SQL"}] + [
                    {"name": name, "summary": text[:100]} for name, text, _ in self.current.tools
                ],
                "development_ids": list(self.cases),
                "workspace": self.budget_view(),
            })

        def inspect_tool(name: str, include_source: bool = False) -> str:
            """Read a selected interface; request source only when needed."""
            if name in {"query", "read_skill"} or include_source:
                return original_tool.invoke({"name": name})
            entry = next((item for item in self.current.tools if item[0] == name), None)
            return limited_json({"name": name, "description": entry[1] if entry else None,
                                 "signature": "run(payload: dict) returns a JSON value"})

        def inspect_trace(case_id: str, summary_only: bool = True) -> str:
            """Read a development case summary or its last relevant SQL results."""
            row = self.traces.get(case_id)
            if row is None:
                return "Unknown development case"
            if not summary_only:
                return original_trace.invoke({"case_id": case_id})
            return limited_json({key: row.get(key) for key in ("id", "question", "correct", "answer")})

        def inspect_record(reference: str, offset: int = 0) -> str:
            """Read a window from an archived call, tool response, or complete development trace by ID."""
            item = self.records.get(reference, self.traces.get(reference))
            if item is None or offset < 0:
                return "Unknown record or invalid offset"
            window = (reference, offset)
            if window in self.read_windows:
                return "This exact window was already read. Request another offset only if needed."
            self.read_windows.add(window)
            text = json.dumps(item, ensure_ascii=False)
            return limited_json({"reference": reference, "content": text[offset:offset + 1200],
                                 "next": offset + 1200 if len(text) > offset + 1200 else None})

        def save_candidate() -> str:
            """Save the current draft and return its immutable version ID."""
            try:
                self.guard()
            except ValueError as exc:
                return str(exc)
            if self.candidate is None:
                return "No draft"
            self.snapshots[self.candidate.version] = self.candidate
            self.event("save_candidate", "ok", version=self.candidate.version)
            return self.candidate.version

        def restore_candidate(version: str) -> str:
            """Restore a previously saved draft without changing its authorization."""
            return self.restore(version)

        def discard_candidate() -> str:
            """Abandon the current draft and revoke any pending handoff authorization."""
            try:
                self.guard()
            except ValueError as exc:
                return str(exc)
            self.authorized = self.candidate = None
            self.event("discard_candidate", "ok")
            return "Draft and pending authorization discarded"

        def inspect_diff() -> str:
            """See which components changed, plus Prompt lengths and available snapshots."""
            def delta(before, after):
                return {"added": sorted(after.keys() - before.keys()),
                        "removed": sorted(before.keys() - after.keys()),
                        "changed": sorted(k for k in before.keys() & after.keys() if before[k] != after[k])}
            return limited_json({
                "prompt": {"changed": self.current.prompt != self.parent.prompt,
                           "before": len(self.parent.prompt), "after": len(self.current.prompt)},
                "skills": delta(dict(self.parent.skills), dict(self.current.skills)),
                "tools": delta({item[0]: item[1:] for item in self.parent.tools},
                               {item[0]: item[1:] for item in self.current.tools}),
                "snapshots": list(self.snapshots),
            })

        def inspect_budget() -> str:
            """Check remaining budget, current version, tool tests and handoff authorization."""
            return limited_json(self.budget_view())

        def mark_candidate_ready() -> str:
            """Authorize the current tested version for independent evaluation at the end of this generation."""
            return self.mark_ready()

        for function in (inspect_harness, inspect_tool, inspect_trace, inspect_record, save_candidate,
                         restore_candidate, discard_candidate, inspect_diff, inspect_budget,
                         mark_candidate_ready):
            base[function.__name__] = StructuredTool.from_function(function)
        return list(base.values())


def promotion_decision(parent, child, policy):
    """Apply preregistered engineering thresholds to identical validation attempts."""
    if [row["id"] for row in parent] != [row["id"] for row in child] or not parent:
        raise ValueError("Identical, nonempty matched attempts required")
    n = len(parent)
    change = sum(row["correct"] for row in child) - sum(row["correct"] for row in parent)
    if change * 100 >= 5 * n:
        return "accuracy"

    def token_count(rows):
        return sum((msg.get("usage_metadata") or {}).get("total_tokens", 0)
                   for row in rows for msg in row["messages"])

    def savings(before, after):
        return before > 0 and after <= 0.85 * before

    if policy == "multi" and change * 100 >= -2 * n and (
        savings(token_count(parent), token_count(child))
        or savings(sum(row["seconds"] for row in parent), sum(row["seconds"] for row in child))
    ):
        return "efficiency"
    return None
