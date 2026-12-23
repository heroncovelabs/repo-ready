"""Merge SARIF findings, apply baseline suppressions, and evaluate a CI gate.

``merge_findings`` deduplicates findings from several tools by content
fingerprint.  ``load_baseline`` reads suppressions of the form::

    {"suppressions": [{"fingerprint": "<sha256>", "reason": "...",
                       "expires": "YYYY-MM-DD"}]}

``evaluate_gate`` drops findings covered by a live suppression; a suppression
whose expiry date lies before ``today`` no longer applies, so its finding is
active again and counts against the severity caps.  ``render_markdown``
produces a deterministic summary of the result.
"""

from __future__ import annotations

import datetime as dt
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, replace
from typing import Any

from repo_ready.sarif_normalizer_l23_c07 import LEVEL_RANK, Finding

_FINGERPRINT_RE = re.compile(r"^[0-9a-f]{64}$")
_GATED_LEVELS = ("error", "warning", "note")


class BaselineError(ValueError):
    """Raised when a baseline document is malformed."""


@dataclass(frozen=True)
class Suppression:
    fingerprint: str
    reason: str
    expires: dt.date


@dataclass(frozen=True)
class GatePolicy:
    """Maximum allowed active findings per level; ``None`` means unlimited."""

    max_errors: int | None = 0
    max_warnings: int | None = None
    max_notes: int | None = None

    def __post_init__(self) -> None:
        for name in ("max_errors", "max_warnings", "max_notes"):
            cap = getattr(self, name)
            if cap is not None and (not isinstance(cap, int) or isinstance(cap, bool) or cap < 0):
                raise ValueError(f"{name} must be a non-negative integer or None")

    def cap(self, level: str) -> int | None:
        return {"error": self.max_errors, "warning": self.max_warnings, "note": self.max_notes}[level]


@dataclass(frozen=True)
class GateResult:
    passed: bool
    active: tuple[Finding, ...]
    suppressed: tuple[Finding, ...]
    expired: tuple[Finding, ...]
    counts: Mapping[str, int]
    violations: tuple[str, ...]


def merge_findings(*finding_lists: Iterable[Finding]) -> list[Finding]:
    """Deduplicate findings across tools by fingerprint.

    Duplicates collapse into one finding that keeps the highest severity, the
    lowest known start line, and the sorted union of reporting tools.
    """
    merged: dict[str, Finding] = {}
    for findings in finding_lists:
        for finding in findings:
            existing = merged.get(finding.fingerprint)
            merged[finding.fingerprint] = finding if existing is None else _combine(existing, finding)
    return sorted(merged.values(), key=_sort_key)


def load_baseline(document: Mapping[str, Any]) -> list[Suppression]:
    """Validate a baseline mapping and return its suppressions."""
    if not isinstance(document, Mapping):
        raise BaselineError("baseline must be an object")
    entries = document.get("suppressions")
    if not isinstance(entries, list):
        raise BaselineError("baseline 'suppressions' must be an array")

    suppressions: list[Suppression] = []
    seen: set[str] = set()
    for index, entry in enumerate(entries):
        where = f"suppressions[{index}]"
        if not isinstance(entry, Mapping):
            raise BaselineError(f"{where} must be an object")
        fingerprint = entry.get("fingerprint")
        if not isinstance(fingerprint, str) or not _FINGERPRINT_RE.match(fingerprint):
            raise BaselineError(f"{where}.fingerprint must be a lowercase SHA-256 hex digest")
        if fingerprint in seen:
            raise BaselineError(f"{where}.fingerprint is duplicated")
        seen.add(fingerprint)
        reason = entry.get("reason")
        if not isinstance(reason, str) or not reason.strip():
            raise BaselineError(f"{where}.reason must be a non-empty string")
        suppressions.append(Suppression(fingerprint, reason, _parse_date(entry.get("expires"), where)))
    return suppressions


def evaluate_gate(
    findings: Iterable[Finding],
    suppressions: Iterable[Suppression],
    policy: GatePolicy,
    today: dt.date,
) -> GateResult:
    """Apply suppressions valid on ``today`` and check active counts against ``policy``."""
    by_fingerprint = {suppression.fingerprint: suppression for suppression in suppressions}
    active: list[Finding] = []
    suppressed: list[Finding] = []
    expired: list[Finding] = []
    for finding in sorted(findings, key=_sort_key):
        suppression = by_fingerprint.get(finding.fingerprint)
        if suppression is None:
            active.append(finding)
        elif suppression.expires < today:
            expired.append(finding)
            active.append(finding)
        else:
            suppressed.append(finding)

    counts = {level: sum(1 for f in active if f.level == level) for level in _GATED_LEVELS}
    violations = tuple(
        f"{counts[level]} active {level} finding(s) exceed cap of {policy.cap(level)}"
        for level in _GATED_LEVELS
        if policy.cap(level) is not None and counts[level] > policy.cap(level)
    )
    return GateResult(
        passed=not violations,
        active=tuple(active),
        suppressed=tuple(suppressed),
        expired=tuple(expired),
        counts=counts,
        violations=violations,
    )


def render_markdown(result: GateResult) -> str:
    """Render a deterministic Markdown summary of ``result``."""
    lines = [
        "# SARIF gate: " + ("PASS" if result.passed else "FAIL"),
        "",
        "| Level | Active |",
        "| --- | --- |",
    ]
    lines.extend(f"| {level} | {result.counts.get(level, 0)} |" for level in _GATED_LEVELS)
    lines.extend(
        [
            "",
            f"Suppressed: {len(result.suppressed)}; expired suppressions: {len(result.expired)}",
        ]
    )
    if result.violations:
        lines.extend(["", "## Violations", ""])
        lines.extend(f"- {violation}" for violation in result.violations)
    if result.active:
        expired = {finding.fingerprint for finding in result.expired}
        lines.extend(["", "## Active findings", ""])
        lines.append("| Level | Rule | Location | Tools | Message |")
        lines.append("| --- | --- | --- | --- | --- |")
        for finding in result.active:
            note = " (suppression expired)" if finding.fingerprint in expired else ""
            lines.append(
                f"| {finding.level} | {_cell(finding.rule_id)} | {_cell(_location(finding))} "
                f"| {_cell(', '.join(finding.tools))} | {_cell(finding.message)}{note} |"
            )
    return "\n".join(lines) + "\n"


def _combine(first: Finding, second: Finding) -> Finding:
    level = first.level if LEVEL_RANK[first.level] >= LEVEL_RANK[second.level] else second.level
    lines = [line for line in (first.start_line, second.start_line) if line is not None]
    return replace(
        first,
        level=level,
        start_line=min(lines) if lines else None,
        tools=tuple(sorted(set(first.tools) | set(second.tools))),
    )


def _sort_key(finding: Finding) -> tuple[Any, ...]:
    return (
        -LEVEL_RANK[finding.level],
        finding.path,
        finding.start_line or 0,
        finding.rule_id,
        finding.fingerprint,
    )


def _parse_date(value: object, where: str) -> dt.date:
    if not isinstance(value, str):
        raise BaselineError(f"{where}.expires must be an ISO date string")
    try:
        return dt.date.fromisoformat(value)
    except ValueError as exc:
        raise BaselineError(f"{where}.expires must be an ISO date (YYYY-MM-DD)") from exc


def _location(finding: Finding) -> str:
    if not finding.path:
        return "-"
    return f"{finding.path}:{finding.start_line}" if finding.start_line else finding.path


def _cell(text: str) -> str:
    return text.replace("|", "\\|")
