"""Validate structured operational runbooks for required step sections.

A runbook is a YAML or JSON document shaped like::

    name: Mirror private repo release to public repo
    prechecks:
      - action: Confirm the private repo release tag exists
        command: git tag --list v1.2.0
    steps:
      - action: Push the tag to the public repo
    verification:
      - action: Check the public repo shows the tag
        expect: tag v1.2.0 is listed
    rollback:
      - action: Delete the tag from the public repo

Every runbook needs a non-empty ``name`` and non-empty ``prechecks``,
``steps``, ``verification`` and ``rollback`` sections.  Each step is either a
non-empty string or a mapping with a non-empty ``action`` and optional
``id``, ``command`` and ``expect`` strings.  Problems that make a runbook
unsafe to execute are ``error`` findings; style gaps are ``warning`` findings.

YAML is read with a small built-in parser for the block-style subset that
runbooks use (mappings, sequences, plain and quoted scalars, comments), so
only the Python standard library is needed.  Findings are reported in
document order, so identical inputs always yield identical reports.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

__all__ = [
    "ERROR",
    "REQUIRED_SECTIONS",
    "WARNING",
    "Finding",
    "RunbookParseError",
    "RunbookReport",
    "detect_format",
    "parse_runbook",
    "render_markdown",
    "validate_runbook",
    "validate_runbook_file",
    "validate_runbook_text",
]

ERROR = "error"
WARNING = "warning"
REQUIRED_SECTIONS: tuple[str, ...] = ("prechecks", "steps", "verification", "rollback")

_TOP_LEVEL_KEYS = frozenset({"name", "description", *REQUIRED_SECTIONS})
_NO_STEPS: tuple[tuple[str, int], ...] = tuple((section, 0) for section in REQUIRED_SECTIONS)
_STEP_KEYS = frozenset({"id", "action", "command", "expect"})
_FORMATS: dict[str, str] = {".json": "json", ".yaml": "yaml", ".yml": "yaml"}
_KEY_RE = re.compile(r"^([A-Za-z_][\w.-]*)\s*:(?:\s+(.*))?$")
_INT_RE = re.compile(r"^[-+]?\d+$")
_SIGNATURE = "The Ormas team"


class RunbookParseError(ValueError):
    """Raised when a runbook document cannot be parsed."""


@dataclass(frozen=True)
class Finding:
    """One validation problem, located by a dotted/indexed ``path``."""

    severity: str
    code: str
    path: str
    message: str

    def to_dict(self) -> dict[str, str]:
        return {"severity": self.severity, "code": self.code, "path": self.path, "message": self.message}


@dataclass(frozen=True)
class RunbookReport:
    """Validation outcome for one runbook source."""

    source: str
    findings: tuple[Finding, ...]
    step_counts: tuple[tuple[str, int], ...]

    @property
    def errors(self) -> tuple[Finding, ...]:
        return tuple(f for f in self.findings if f.severity == ERROR)

    @property
    def warnings(self) -> tuple[Finding, ...]:
        return tuple(f for f in self.findings if f.severity == WARNING)

    @property
    def ok(self) -> bool:
        """True when the runbook has no ``error`` findings."""
        return not self.errors

    def to_dict(self) -> dict[str, Any]:
        return {
            "source": self.source,
            "ok": self.ok,
            "step_counts": dict(self.step_counts),
            "findings": [f.to_dict() for f in self.findings],
        }


# --- parsing -----------------------------------------------------------------


def detect_format(filename: str | Path) -> str:
    """Return ``"json"`` or ``"yaml"`` from a file name's suffix."""
    suffix = Path(filename).suffix.lower()
    if suffix not in _FORMATS:
        raise ValueError(f"unsupported runbook file type {suffix or '(none)'!r}; expected .json, .yaml or .yml")
    return _FORMATS[suffix]


def parse_runbook(text: str, fmt: str) -> object:
    """Parse runbook ``text`` written in ``fmt`` (``"json"`` or ``"yaml"``)."""
    if not isinstance(text, str):
        raise TypeError("text must be a string")
    if fmt == "json":
        return _parse_json(text)
    if fmt == "yaml":
        return _parse_yaml(text)
    raise ValueError(f"fmt must be 'json' or 'yaml', got {fmt!r}")


def _reject_duplicates(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise RunbookParseError(f"duplicate key {key!r}")
        result[key] = value
    return result


def _reject_constant(name: str) -> None:
    raise RunbookParseError(f"non-finite number {name} is not allowed")


def _parse_json(text: str) -> object:
    try:
        return json.loads(text, object_pairs_hook=_reject_duplicates, parse_constant=_reject_constant)
    except json.JSONDecodeError as exc:
        raise RunbookParseError(f"invalid JSON at line {exc.lineno}: {exc.msg}") from exc


@dataclass(frozen=True)
class _Line:
    number: int
    indent: int
    content: str


def _strip_comment(raw: str) -> str:
    quote = ""
    for index, char in enumerate(raw):
        if quote:
            if char == quote:
                quote = ""
        elif char in "\"'" and (index == 0 or raw[index - 1] in " \t:-[{,"):
            quote = char
        elif char == "#" and (index == 0 or raw[index - 1] in " \t"):
            return raw[:index]
    return raw


def _yaml_lines(text: str) -> list[_Line]:
    lines: list[_Line] = []
    for number, raw in enumerate(text.splitlines(), start=1):
        body = _strip_comment(raw).rstrip()
        stripped = body.lstrip(" ")
        if not stripped:
            continue
        if stripped.startswith("\t"):
            raise RunbookParseError(f"line {number}: tabs are not allowed in indentation")
        if number == 1 and stripped == "---":
            continue
        indent = len(body) - len(stripped)
        item = stripped[1:].lstrip(" ")
        if _is_sequence_item(stripped) and _KEY_RE.match(item):
            # "- key: value" opens a mapping whose keys align with "key".
            lines.append(_Line(number, indent, "-"))
            lines.append(_Line(number, indent + len(stripped) - len(item), item))
        else:
            lines.append(_Line(number, indent, stripped))
    return lines


def _parse_yaml(text: str) -> object:
    lines = _yaml_lines(text)
    if not lines:
        return None
    value, index = _parse_block(lines, 0, lines[0].indent)
    if index < len(lines):
        raise RunbookParseError(f"line {lines[index].number}: unexpected indentation")
    return value


def _is_sequence_item(content: str) -> bool:
    return content == "-" or content.startswith("- ")


def _parse_block(lines: list[_Line], index: int, indent: int) -> tuple[object, int]:
    if _is_sequence_item(lines[index].content):
        return _parse_sequence(lines, index, indent)
    return _parse_mapping(lines, index, indent)


def _parse_nested(lines: list[_Line], index: int, indent: int) -> tuple[object, int]:
    """Parse the block after a ``key:`` or ``-`` line, or ``None`` if absent."""
    if index < len(lines) and lines[index].indent > indent:
        return _parse_block(lines, index, lines[index].indent)
    return None, index


def _parse_sequence(lines: list[_Line], index: int, indent: int) -> tuple[list[object], int]:
    items: list[object] = []
    while index < len(lines) and lines[index].indent == indent and _is_sequence_item(lines[index].content):
        line = lines[index]
        item = line.content[1:].lstrip(" ")
        if item:
            value, index = _parse_scalar(item, line.number), index + 1
        else:
            value, index = _parse_nested(lines, index + 1, indent)
        items.append(value)
    return items, index


def _parse_mapping(lines: list[_Line], index: int, indent: int) -> tuple[dict[str, object], int]:
    mapping: dict[str, object] = {}
    while index < len(lines) and lines[index].indent == indent:
        line = lines[index]
        match = _KEY_RE.match(line.content)
        if match is None:
            raise RunbookParseError(f"line {line.number}: expected 'key: value', got {line.content!r}")
        key, raw = match.group(1), match.group(2)
        if key in mapping:
            raise RunbookParseError(f"line {line.number}: duplicate key {key!r}")
        index += 1
        if raw:
            mapping[key] = _parse_scalar(raw, line.number)
        elif index < len(lines) and lines[index].indent == indent and _is_sequence_item(lines[index].content):
            mapping[key], index = _parse_sequence(lines, index, indent)
        else:
            mapping[key], index = _parse_nested(lines, index, indent)
    return mapping, index


def _parse_scalar(raw: str, number: int) -> object:
    if raw.startswith('"'):
        try:
            value = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise RunbookParseError(f"line {number}: invalid double-quoted string") from exc
        if not isinstance(value, str):
            raise RunbookParseError(f"line {number}: invalid double-quoted string")
        return value
    if raw.startswith("'"):
        if len(raw) < 2 or not raw.endswith("'") or "'" in raw[1:-1].replace("''", ""):
            raise RunbookParseError(f"line {number}: invalid single-quoted string")
        return raw[1:-1].replace("''", "'")
    if raw == "[]":
        return []
    if raw == "{}":
        return {}
    if raw[0] in "[{&*!|>":
        raise RunbookParseError(f"line {number}: unsupported YAML syntax {raw!r}")
    lowered = raw.lower()
    if lowered in ("true", "false"):
        return lowered == "true"
    if lowered in ("null", "~"):
        return None
    if _INT_RE.match(raw):
        return int(raw)
    return raw


# --- validation --------------------------------------------------------------


def _is_text(value: object) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _validate_step(step: object, path: str, section: str, seen_ids: dict[str, str]) -> list[Finding]:
    if isinstance(step, str):
        if not step.strip():
            return [Finding(ERROR, "empty-step", path, "step text must not be blank")]
        if section == "verification":
            return [Finding(WARNING, "missing-expect", path, "verification step should state an expected result")]
        return []
    if not isinstance(step, Mapping):
        return [Finding(ERROR, "invalid-step", path, f"step must be a string or mapping, got {type(step).__name__}")]

    findings: list[Finding] = []
    for key in sorted(set(step) - _STEP_KEYS, key=str):
        findings.append(Finding(WARNING, "unknown-step-key", f"{path}.{key}", f"unknown step key {key!r}"))
    if not _is_text(step.get("action")):
        findings.append(Finding(ERROR, "missing-action", f"{path}.action", "step needs a non-empty action"))
    for key in ("id", "command", "expect"):
        if key in step and not _is_text(step[key]):
            findings.append(Finding(ERROR, "invalid-step-field", f"{path}.{key}", f"{key} must be a non-empty string"))
    step_id = step.get("id")
    if _is_text(step_id):
        if step_id in seen_ids:
            message = f"step id {step_id!r} is already used at {seen_ids[step_id]}"
            findings.append(Finding(ERROR, "duplicate-step-id", f"{path}.id", message))
        else:
            seen_ids[step_id] = path
    if section == "verification" and "expect" not in step:
        findings.append(Finding(WARNING, "missing-expect", path, "verification step should state an expected result"))
    return findings


def validate_runbook(document: object, source: str = "<runbook>") -> RunbookReport:
    """Validate an already-parsed runbook ``document``."""
    if not isinstance(document, Mapping):
        finding = Finding(ERROR, "invalid-document", "$", "runbook must be a mapping at the top level")
        return RunbookReport(source, (finding,), _NO_STEPS)

    findings: list[Finding] = []
    if not _is_text(document.get("name")):
        findings.append(Finding(ERROR, "missing-name", "name", "runbook needs a non-empty name"))
    if "description" in document and not isinstance(document["description"], str):
        findings.append(Finding(ERROR, "invalid-description", "description", "description must be a string"))
    for key in sorted(set(document) - _TOP_LEVEL_KEYS, key=str):
        findings.append(Finding(WARNING, "unknown-key", str(key), f"unknown top-level key {key!r}"))

    counts: list[tuple[str, int]] = []
    seen_ids: dict[str, str] = {}
    for section in REQUIRED_SECTIONS:
        steps = document.get(section)
        if steps is None:
            findings.append(Finding(ERROR, "missing-section", section, f"runbook needs a {section} section"))
        elif not isinstance(steps, list):
            findings.append(Finding(ERROR, "invalid-section", section, f"{section} must be a list of steps"))
        elif not steps:
            findings.append(Finding(ERROR, "empty-section", section, f"{section} must contain at least one step"))
        else:
            for position, step in enumerate(steps):
                findings.extend(_validate_step(step, f"{section}[{position}]", section, seen_ids))
        counts.append((section, len(steps) if isinstance(steps, list) else 0))
    return RunbookReport(source, tuple(findings), tuple(counts))


def validate_runbook_text(text: str, source: str, fmt: str | None = None) -> RunbookReport:
    """Parse and validate runbook ``text``; ``fmt`` defaults to ``source``'s suffix.

    Parse failures are reported as a single ``parse-error`` finding.
    """
    fmt = detect_format(source) if fmt is None else fmt
    try:
        document = parse_runbook(text, fmt)
    except RunbookParseError as exc:
        finding = Finding(ERROR, "parse-error", "$", str(exc))
        return RunbookReport(source, (finding,), _NO_STEPS)
    return validate_runbook(document, source)


def validate_runbook_file(path: str | Path) -> RunbookReport:
    """Read and validate the runbook file at ``path`` (UTF-8)."""
    path = Path(path)
    fmt = detect_format(path)
    try:
        text = path.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        finding = Finding(ERROR, "parse-error", "$", "runbook file is not valid UTF-8")
        return RunbookReport(str(path), (finding,), _NO_STEPS)
    return validate_runbook_text(text, str(path), fmt)


def render_markdown(reports: Iterable[RunbookReport]) -> str:
    """Render reports as a Markdown summary signed by the Ormas team."""
    lines = ["# Runbook step validation", ""]
    for report in reports:
        verdict = "PASS" if report.ok else "FAIL"
        counts = ", ".join(f"{section}: {count}" for section, count in report.step_counts)
        lines.append(f"## {report.source} - {verdict}")
        lines.append("")
        lines.append(f"Steps - {counts}")
        lines.append("")
        for finding in report.findings:
            lines.append(f"- **{finding.severity}** `{finding.code}` at `{finding.path}`: {finding.message}")
        if report.findings:
            lines.append("")
    lines.append(f"-- {_SIGNATURE}")
    return "\n".join(lines) + "\n"
