"""Merge SARIF findings, apply a suppression baseline, and evaluate a CI gate.

Findings from several tools are deduplicated by content fingerprint (see
:mod:`repo_ready.sarif_normalizer_l23_d07`); a merged finding keeps the most
severe level reported and lists every tool that reported it.

A baseline has the shape::

    {"suppressions": [{"fingerprint": "<sha256>", "reason": "...",
                       "expires": "YYYY-MM-DD"}]}

Every suppression must expire.  A suppression is honoured up to and including
its ``expires`` date; afterwards the finding is reported as ``expired`` and
counts against the gate exactly like an active finding.  Malformed baselines
raise :class:`BaselineError` so the gate fails closed.

Results are sorted deterministically, so equal inputs always render the same
Markdown summary.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import date
from typing import Any

from repo_ready.sarif_normalizer_l23_d07 import LEVELS, Finding

ACTIVE = "active"
EXPIRED = "expired"
SUPPRESSED = "suppressed"

GATED_LEVELS = ("error", "warning", "note")

_FINGERPRINT_RE = re.compile(r"^[0-9a-f]{64}$")
_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


class BaselineError(ValueError):
    """Raised when a suppression baseline is malformed."""


@dataclass(frozen=True)
class MergedFinding:
    """A finding after cross-tool deduplication."""

    fingerprint: str
    rule_id: str
    level: str
    message: str
    uri: str
    start_line: int | None
    tools: tuple[str, ...]


@dataclass(frozen=True)
class Suppression:
    fingerprint: str
    reason: str
    expires: date


@dataclass(frozen=True)
class GateConfig:
    """Maximum number of unsuppressed findings allowed per level; ``None`` is unlimited."""

    max_error: int | None = 0
    max_warning: int | None = None
    max_note: int | None = None

    def __post_init__(self) -> None:
        for level in GATED_LEVELS:
            cap = self.cap(level)
            if cap is not None and (not isinstance(cap, int) or isinstance(cap, bool) or cap < 0):
                raise ValueError(f"max_{level} must be a non-negative integer or None")

    def cap(self, level: str) -> int | None:
        return getattr(self, f"max_{level}")


@dataclass(frozen=True)
class TriagedFinding:
    finding: MergedFinding
    status: str
    suppression: Suppression | None = None


@dataclass(frozen=True)
class GateResult:
    passed: bool
    counts: dict[str, int]
    violations: tuple[str, ...]
    findings: tuple[TriagedFinding, ...]


def deduplicate(findings: Iterable[Finding]) -> list[MergedFinding]:
    """Collapse findings sharing a fingerprint, keeping the most severe level."""
    groups: dict[str, list[Finding]] = {}
    for finding in findings:
        groups.setdefault(finding.fingerprint, []).append(finding)

    merged = []
    for fingerprint, group in groups.items():
        primary = min(group, key=lambda item: (_severity_rank(item.level), item.tool))
        merged.append(
            MergedFinding(
                fingerprint=fingerprint,
                rule_id=primary.rule_id,
                level=primary.level,
                message=primary.message,
                uri=primary.uri,
                start_line=primary.start_line,
                tools=tuple(sorted({item.tool for item in group})),
            )
        )
    return sorted(merged, key=_sort_key)


def parse_baseline(data: Mapping[str, Any]) -> dict[str, Suppression]:
    """Return the baseline's suppressions keyed by fingerprint."""
    if not isinstance(data, Mapping):
        raise BaselineError("baseline must be an object")
    entries = data.get("suppressions")
    if not isinstance(entries, list):
        raise BaselineError("baseline.suppressions must be an array")

    suppressions: dict[str, Suppression] = {}
    for index, entry in enumerate(entries):
        where = f"suppressions[{index}]"
        if not isinstance(entry, Mapping):
            raise BaselineError(f"{where} must be an object")
        fingerprint = entry.get("fingerprint")
        if not isinstance(fingerprint, str) or not _FINGERPRINT_RE.match(fingerprint):
            raise BaselineError(f"{where}.fingerprint must be a lowercase SHA-256 hex digest")
        if fingerprint in suppressions:
            raise BaselineError(f"{where}.fingerprint is duplicated")
        reason = entry.get("reason")
        if not isinstance(reason, str) or not reason.strip():
            raise BaselineError(f"{where}.reason must be a non-empty string")
        suppressions[fingerprint] = Suppression(
            fingerprint=fingerprint,
            reason=reason,
            expires=_parse_date(entry.get("expires"), f"{where}.expires"),
        )
    return suppressions


def evaluate_gate(
    findings: Iterable[Finding],
    baseline: Mapping[str, Any],
    config: GateConfig,
    today: date,
) -> GateResult:
    """Deduplicate ``findings``, apply ``baseline`` as of ``today`` and check ``config`` caps."""
    suppressions = parse_baseline(baseline)
    triaged = []
    for finding in deduplicate(findings):
        suppression = suppressions.get(finding.fingerprint)
        if suppression is None:
            status = ACTIVE
        elif suppression.expires < today:
            status = EXPIRED
        else:
            status = SUPPRESSED
        triaged.append(TriagedFinding(finding, status, suppression))

    counts = {level: 0 for level in GATED_LEVELS}
    for item in triaged:
        if item.status != SUPPRESSED and item.finding.level in counts:
            counts[item.finding.level] += 1

    violations = []
    for level in GATED_LEVELS:
        cap = config.cap(level)
        if cap is not None and counts[level] > cap:
            violations.append(f"{counts[level]} {level} finding(s) exceed the cap of {cap}")

    return GateResult(
        passed=not violations,
        counts=counts,
        violations=tuple(violations),
        findings=tuple(triaged),
    )


def render_markdown(result: GateResult) -> str:
    """Return a deterministic Markdown summary of ``result``."""
    lines = [
        "# SARIF gate: " + ("PASS" if result.passed else "FAIL"),
        "",
        "| Level | Unsuppressed |",
        "| --- | --- |",
    ]
    lines.extend(f"| {level} | {result.counts[level]} |" for level in GATED_LEVELS)
    if result.violations:
        lines.extend(["", "## Violations", ""])
        lines.extend(f"- {violation}" for violation in result.violations)

    lines.extend(["", "## Findings", ""])
    if not result.findings:
        lines.append("No findings.")
    else:
        lines.extend(
            [
                "| Status | Level | Rule | Location | Tools | Message |",
                "| --- | --- | --- | --- | --- | --- |",
            ]
        )
        for item in result.findings:
            finding = item.finding
            location = finding.uri or "-"
            if finding.start_line is not None:
                location += f":{finding.start_line}"
            cells = [
                item.status,
                finding.level,
                finding.rule_id,
                location,
                ", ".join(finding.tools),
                finding.message,
            ]
            lines.append("| " + " | ".join(_escape_cell(cell) for cell in cells) + " |")
    return "\n".join(lines) + "\n"


def _parse_date(value: object, where: str) -> date:
    if not isinstance(value, str) or not _DATE_RE.match(value):
        raise BaselineError(f"{where} must be a YYYY-MM-DD date")
    try:
        return date.fromisoformat(value)
    except ValueError as exc:
        raise BaselineError(f"{where} is not a valid calendar date") from exc


def _severity_rank(level: str) -> int:
    return LEVELS.index(level)


def _sort_key(finding: MergedFinding) -> tuple[Any, ...]:
    return (
        _severity_rank(finding.level),
        finding.uri,
        finding.start_line or 0,
        finding.rule_id,
        finding.fingerprint,
    )


def _escape_cell(text: str) -> str:
    return " ".join(text.split()).replace("|", "\\|")
