"""Summarize structured agent tool-call traces.

Pure standard library.  :func:`audit_tool_call_trace` reports, for one trace,
the call count, the error rate and the redundant read ratio, overall and per
tool.  :func:`render_markdown` turns that summary into a short report.  Nothing
is executed, read from disk or sent anywhere, and neither output ever contains
argument values or error messages from the trace.

A trace is a sequence of call records, a mapping holding that sequence under
``calls`` or ``tool_calls``, or JSON / JSON Lines text (``str`` or ``bytes``)
of either form.  Records are taken in the order the calls ran.  Each record is
a mapping with:

- the tool name under ``tool``, ``tool_name`` or ``name`` (required);
- the arguments under ``arguments``, ``args``, ``input`` or ``parameters``
  (optional; a string holding a JSON object is decoded);
- the outcome.  A call failed when ``error`` is set to anything other than
  ``None``, ``False`` or ``""``, when ``is_error`` is true, when ``ok`` or
  ``success`` is false, or when ``status`` is one of :data:`ERROR_STATUSES`.

Tool names are matched case-insensitively and reported in lower case.

A call to a read tool is *redundant* when an earlier successful call used the
same tool with the same arguments and nothing since could have changed the
answer.  Key order in the arguments does not matter.  A call to a write tool
forgets the earlier reads of the paths it names, of the directories containing
them and of anything beneath them, as well as every read that names no path.
A write that names no path (a shell command, for instance) forgets every read.
Failed writes count too, since they may have partly applied.  Tools that are
neither read nor write tools change nothing.

``error_rate`` is failed calls over all calls; ``redundant_read_ratio`` is
redundant reads over all read calls.  Both are ``0.0`` when the denominator is
zero.
"""

from __future__ import annotations

import json
import posixpath
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass

READ_TOOLS = frozenset(
    {
        "cat", "glob", "grep", "list_dir", "list_files", "ls", "read",
        "read_file", "search", "search_files", "view", "view_file",
    }
)
WRITE_TOOLS = frozenset(
    {
        "apply_patch", "bash", "create_file", "delete_file", "edit",
        "edit_file", "exec", "move_file", "rename_file", "run_command",
        "shell", "str_replace", "write", "write_file",
    }
)
ERROR_STATUSES = frozenset({"error", "failed", "failure", "timeout"})

VISIBILITY_LABELS = {"public": "public repo", "private": "private repo"}
SIGNATURE = "The Ormas team"

_CALL_LIST_KEYS = ("calls", "tool_calls")
_NAME_KEYS = ("tool", "tool_name", "name")
_ARGUMENT_KEYS = ("arguments", "args", "input", "parameters")
_PATH_KEYS = (
    "path", "paths", "file_path", "filepath", "file", "dir", "directory",
    "source", "destination",
)


@dataclass(frozen=True)
class ToolStats:
    """Counts for one tool."""

    tool: str
    calls: int
    errors: int
    reads: int
    redundant_reads: int

    @property
    def error_rate(self) -> float:
        return _ratio(self.errors, self.calls)

    @property
    def redundant_read_ratio(self) -> float:
        return _ratio(self.redundant_reads, self.reads)

    def to_dict(self) -> dict[str, object]:
        return {"tool": self.tool, **_counts(self)}


@dataclass(frozen=True)
class TraceSummary:
    """Outcome of :func:`audit_tool_call_trace`; ``tools`` is sorted by name."""

    tools: tuple[ToolStats, ...] = ()

    @property
    def calls(self) -> int:
        return sum(stats.calls for stats in self.tools)

    @property
    def errors(self) -> int:
        return sum(stats.errors for stats in self.tools)

    @property
    def reads(self) -> int:
        return sum(stats.reads for stats in self.tools)

    @property
    def redundant_reads(self) -> int:
        return sum(stats.redundant_reads for stats in self.tools)

    @property
    def error_rate(self) -> float:
        return _ratio(self.errors, self.calls)

    @property
    def redundant_read_ratio(self) -> float:
        return _ratio(self.redundant_reads, self.reads)

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-ready mapping with ratios rounded to six places."""
        return {**_counts(self), "tools": [stats.to_dict() for stats in self.tools]}


def audit_tool_call_trace(
    trace: object,
    *,
    read_tools: Iterable[str] = READ_TOOLS,
    write_tools: Iterable[str] = WRITE_TOOLS,
) -> TraceSummary:
    """Summarize a tool-call trace.

    ``read_tools`` and ``write_tools`` replace the default tool sets and must
    not overlap.  Raises ``TypeError`` for a trace, record or tool set of the
    wrong type and ``ValueError`` for unparseable text, a record without a tool
    name, arguments that cannot be written as JSON or overlapping tool sets.
    """
    readers = _tool_set(read_tools, "read_tools")
    writers = _tool_set(write_tools, "write_tools")
    if readers & writers:
        overlap = ", ".join(sorted(readers & writers))
        raise ValueError(f"tools cannot both read and write: {overlap}")

    # tool -> [calls, errors, reads, redundant_reads]
    totals: dict[str, list[int]] = {}
    # (tool, canonical arguments) of reads still valid -> the paths they named
    seen: dict[tuple[str, str], tuple[str, ...]] = {}
    for index, record in enumerate(_load_calls(trace)):
        tool, arguments, failed = _parse_call(record, index)
        counts = totals.setdefault(tool, [0, 0, 0, 0])
        counts[0] += 1
        counts[1] += failed
        if tool in readers:
            signature = (tool, _canonical(arguments, index))
            counts[2] += 1
            if signature in seen:
                counts[3] += 1
            elif not failed:
                seen[signature] = _paths(arguments)
        elif tool in writers:
            _forget(seen, _paths(arguments))

    return TraceSummary(tuple(ToolStats(tool, *totals[tool]) for tool in sorted(totals)))


def render_markdown(
    summary: TraceSummary,
    *,
    visibility: str | None = None,
    graded: bool | None = None,
) -> str:
    """Render a summary as Markdown signed by The Ormas team.

    ``visibility`` is ``"public"`` or ``"private"``; ``graded`` states whether
    the traced job was Graded.  Either line is left out when ``None``.
    """
    lines = ["# Tool-call trace summary", ""]
    if visibility is not None:
        if visibility not in VISIBILITY_LABELS:
            raise ValueError("visibility must be 'public' or 'private'")
        lines.append(f"- Repository: {VISIBILITY_LABELS[visibility]}")
    if graded is not None:
        lines.append(f"- Review: {'Graded' if graded else 'Not Graded'}")
    lines += [
        f"- Calls: {summary.calls}",
        f"- Error rate: {summary.error_rate:.1%} ({summary.errors}/{summary.calls})",
        f"- Redundant read ratio: {summary.redundant_read_ratio:.1%}"
        f" ({summary.redundant_reads}/{summary.reads})",
    ]
    if summary.tools:
        lines += [
            "",
            "| Tool | Calls | Errors | Error rate | Reads | Redundant reads |",
            "| --- | ---: | ---: | ---: | ---: | ---: |",
        ]
        for stats in summary.tools:
            name = " ".join(stats.tool.split()).replace("|", "\\|")
            lines.append(
                f"| {name} | {stats.calls} | {stats.errors} | {stats.error_rate:.1%}"
                f" | {stats.reads} | {stats.redundant_reads} |"
            )
    lines += ["", f"Prepared by {SIGNATURE}."]
    return "\n".join(lines) + "\n"


def _ratio(part: int, whole: int) -> float:
    return part / whole if whole else 0.0


def _counts(item: ToolStats | TraceSummary) -> dict[str, object]:
    return {
        "calls": item.calls,
        "errors": item.errors,
        "error_rate": round(item.error_rate, 6),
        "reads": item.reads,
        "redundant_reads": item.redundant_reads,
        "redundant_read_ratio": round(item.redundant_read_ratio, 6),
    }


def _tool_set(tools: Iterable[str], label: str) -> frozenset[str]:
    if isinstance(tools, str):
        raise TypeError(f"{label} must be a collection of names, not a string")
    return frozenset(tool.strip().lower() for tool in tools)


def _load_calls(trace: object) -> Sequence[object]:
    if isinstance(trace, (str, bytes)):
        trace = _decode(trace)
    if isinstance(trace, Mapping):
        for key in _CALL_LIST_KEYS:
            if key in trace:
                trace = trace[key]
                break
        else:
            # A one-line JSON Lines trace decodes to a single record.
            if any(key in trace for key in _NAME_KEYS):
                return [trace]
            raise ValueError("trace mapping needs a 'calls' or 'tool_calls' list")
    if isinstance(trace, (str, bytes)) or not isinstance(trace, Sequence):
        raise TypeError(f"trace calls must be a sequence, not {type(trace).__name__}")
    return trace


def _decode(text: str | bytes) -> object:
    try:
        if isinstance(text, bytes):
            text = text.decode("utf-8-sig")
        if not text.strip():
            return []
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            # JSON Lines: split on newlines only, as JSON strings may hold U+2028.
            return [json.loads(line) for line in text.split("\n") if line.strip()]
    except (UnicodeDecodeError, json.JSONDecodeError):
        # The parser's own error carries the trace text, so it is not chained.
        raise ValueError("trace is not valid UTF-8 JSON or JSON Lines") from None


def _parse_call(record: object, index: int) -> tuple[str, object, bool]:
    if not isinstance(record, Mapping):
        raise TypeError(f"call {index} must be a mapping, not {type(record).__name__}")
    name = next((record[key] for key in _NAME_KEYS if key in record), None)
    if not isinstance(name, str) or not name.strip():
        raise ValueError(f"call {index} has no tool name")
    arguments = next((record[key] for key in _ARGUMENT_KEYS if key in record), None)
    if isinstance(arguments, str):
        try:
            decoded = json.loads(arguments)
        except json.JSONDecodeError:
            decoded = None
        if isinstance(decoded, dict):
            arguments = decoded
    if arguments is None:
        arguments = {}
    return name.strip().lower(), arguments, _failed(record)


def _failed(record: Mapping[object, object]) -> bool:
    error = record.get("error")
    status = record.get("status")
    return (
        error not in (None, False, "")
        or record.get("is_error") is True
        or record.get("ok") is False
        or record.get("success") is False
        or (isinstance(status, str) and status.strip().lower() in ERROR_STATUSES)
    )


def _canonical(arguments: object, index: int) -> str:
    try:
        return json.dumps(arguments, sort_keys=True, separators=(",", ":"))
    except (TypeError, ValueError):
        raise ValueError(f"call {index} arguments cannot be written as JSON") from None


def _paths(arguments: object) -> tuple[str, ...]:
    if not isinstance(arguments, Mapping):
        return ()
    found: list[str] = []
    for key in _PATH_KEYS:
        value = arguments.get(key)
        for item in value if isinstance(value, (list, tuple)) else (value,):
            if isinstance(item, str) and item:
                found.append(posixpath.normpath(item))
    return tuple(found)


def _forget(seen: dict[tuple[str, str], tuple[str, ...]], written: tuple[str, ...]) -> None:
    stale = [
        signature
        for signature, read in seen.items()
        if not written
        or not read
        or any(_overlaps(left, right) for left in read for right in written)
    ]
    for signature in stale:
        del seen[signature]


def _overlaps(left: str, right: str) -> bool:
    """Whether two normalised paths are equal or one contains the other."""
    return _contains(left, right) or _contains(right, left)


def _contains(parent: str, child: str) -> bool:
    if parent == ".":
        return not child.startswith("/")
    return child == parent or child.startswith(parent.rstrip("/") + "/")
