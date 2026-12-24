"""Merge SARIF findings, apply a suppression baseline, and evaluate a CI gate.

Typical use::

    findings = [f for doc in documents for f in parse_sarif(doc)]
    triage = apply_baseline(merge_findings(findings), load_baseline(raw), today)
    result = evaluate_gate(triage, GateThresholds(error=0, warning=10))
    print(render_markdown(result))

Findings reported by several tools (same content fingerprint) are merged into
one, keeping the most severe level.  A baseline suppression silences a finding
through its ``expires`` date inclusive; afterwards the finding is active again
and the expired suppression fails the gate on its own.  Every output is sorted
so identical inputs always render identical summaries.
"""

from __future__ import annotations

import datetime as _dt
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any

from repo_ready.sarif_normalizer_l23_d07 import LEVELS, Finding, SarifError

BASELINE_VERSION = 1
GATED_LEVELS = ("error", "warning", "note")

_FINGERPRINT_RE = re.compile(r"^[0-9a-f]{64}$")
_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_SEVERITY_RANK = {level: rank for rank, level in enumerate(LEVELS)}


@dataclass(frozen=True)
class MergedFinding:
    """A finding after multi-tool deduplication."""

    fingerprint: str
    rule_id: str
    level: str
    message: str
    path: str
    start_line: int | None
    tools: tuple[str, ...]
    occurrences: int


@dataclass(frozen=True)
class Suppression:
    """A baseline entry silencing one fingerprint until ``expires``."""

    fingerprint: str
    reason: str
    expires: _dt.date


@dataclass(frozen=True)
class TriageResult:
    """Findings partitioned by baseline status.

    ``active`` includes findings whose suppression has expired; those are
    also listed in ``expired``.
    """

    active: tuple[MergedFinding, ...]
    suppressed: tuple[MergedFinding, ...]
    expired: tuple[MergedFinding, ...]


@dataclass(frozen=True)
class GateThresholds:
    """Maximum allowed active findings per level; ``None`` means unlimited."""

    error: int | None = 0
    warning: int | None = None
    note: int | None = None

    def __post_init__(self) -> None:
        for level in GATED_LEVELS:
            cap = getattr(self, level)
            if cap is not None and (not isinstance(cap, int) or isinstance(cap, bool) or cap < 0):
                raise ValueError(f"{level} cap must be a non-negative integer or None")


@dataclass(frozen=True)
class GateResult:
    """Outcome of evaluating a gate against triaged findings."""

    passed: bool
    counts: Mapping[str, int]
    thresholds: GateThresholds
    violations: tuple[str, ...]
    triage: TriageResult = field(repr=False)


def merge_findings(findings: Iterable[Finding]) -> list[MergedFinding]:
    """Deduplicate findings by fingerprint, keeping the most severe level."""
    groups: dict[str, list[Finding]] = {}
    for finding in findings:
        groups.setdefault(finding.fingerprint, []).append(finding)

    merged = []
    for fp, group in groups.items():
        primary = min(group, key=lambda f: (_SEVERITY_RANK[f.level], _line_key(f.start_line), f.tool))
        merged.append(
            MergedFinding(
                fingerprint=fp,
                rule_id=primary.rule_id,
                level=primary.level,
                message=primary.message,
                path=primary.path,
                start_line=primary.start_line,
                tools=tuple(sorted({f.tool for f in group})),
                occurrences=len(group),
            )
        )
    return sorted(merged, key=_finding_order)


def load_baseline(data: Mapping[str, Any]) -> list[Suppression]:
    """Validate a decoded baseline document and return its suppressions.

    Expected shape: ``{"version": 1, "suppressions": [{"fingerprint": <sha256
    hex>, "reason": <text>, "expires": "YYYY-MM-DD"}, ...]}``.  Any deviation,
    including duplicate fingerprints, raises :class:`SarifError`.
    """
    if not isinstance(data, Mapping):
        raise SarifError("baseline must be an object")
    if data.get("version") != BASELINE_VERSION:
        raise SarifError(f"unsupported baseline version; expected {BASELINE_VERSION}")
    entries = data.get("suppressions")
    if not isinstance(entries, list):
        raise SarifError("baseline.suppressions must be an array")

    suppressions = []
    seen: set[str] = set()
    for index, entry in enumerate(entries):
        where = f"baseline.suppressions[{index}]"
        if not isinstance(entry, Mapping):
            raise SarifError(f"{where} must be an object")
        fp = entry.get("fingerprint")
        if not isinstance(fp, str) or not _FINGERPRINT_RE.match(fp):
            raise SarifError(f"{where}.fingerprint must be a lowercase SHA-256 hex digest")
        if fp in seen:
            raise SarifError(f"{where}.fingerprint is duplicated")
        seen.add(fp)
        reason = entry.get("reason")
        if not isinstance(reason, str) or not reason.strip():
            raise SarifError(f"{where}.reason must be a non-empty string")
        suppressions.append(
            Suppression(fingerprint=fp, reason=reason.strip(), expires=_parse_date(entry.get("expires"), where))
        )
    return suppressions


def apply_baseline(
    findings: Iterable[MergedFinding],
    suppressions: Iterable[Suppression],
    today: _dt.date,
) -> TriageResult:
    """Split findings into active, suppressed, and expired-suppression sets."""
    by_fingerprint = {s.fingerprint: s for s in suppressions}
    active, suppressed, expired = [], [], []
    for finding in sorted(findings, key=_finding_order):
        suppression = by_fingerprint.get(finding.fingerprint)
        if suppression is None:
            active.append(finding)
        elif suppression.expires < today:
            active.append(finding)
            expired.append(finding)
        else:
            suppressed.append(finding)
    return TriageResult(active=tuple(active), suppressed=tuple(suppressed), expired=tuple(expired))


def evaluate_gate(triage: TriageResult, thresholds: GateThresholds) -> GateResult:
    """Check active findings against per-level caps; expired suppressions always fail."""
    counts = {level: 0 for level in GATED_LEVELS}
    for finding in triage.active:
        if finding.level in counts:
            counts[finding.level] += 1

    violations = []
    for level in GATED_LEVELS:
        cap = getattr(thresholds, level)
        if cap is not None and counts[level] > cap:
            violations.append(f"{counts[level]} active {level} finding(s) exceed cap of {cap}")
    if triage.expired:
        violations.append(f"{len(triage.expired)} suppression(s) expired")
    return GateResult(
        passed=not violations,
        counts=counts,
        thresholds=thresholds,
        violations=tuple(violations),
        triage=triage,
    )


def render_markdown(result: GateResult) -> str:
    """Render a deterministic Markdown summary of a gate result."""
    triage = result.triage
    expired = {f.fingerprint for f in triage.expired}
    lines = [
        "# SARIF Gate Summary",
        "",
        f"**Status:** {'PASS' if result.passed else 'FAIL'}",
        "",
        "| Level | Active | Cap |",
        "| --- | ---: | ---: |",
    ]
    for level in GATED_LEVELS:
        cap = getattr(result.thresholds, level)
        lines.append(f"| {level} | {result.counts[level]} | {'unlimited' if cap is None else cap} |")
    lines += [
        "",
        f"Suppressed: {len(triage.suppressed)}, Expired suppressions: {len(triage.expired)}",
    ]
    if result.violations:
        lines += ["", "## Violations", ""]
        lines += [f"- {violation}" for violation in result.violations]
    if triage.active:
        lines += [
            "",
            "## Active Findings",
            "",
            "| Level | Rule | Location | Tools | Message | Note |",
            "| --- | --- | --- | --- | --- | --- |",
        ]
        for finding in triage.active:
            location = finding.path or "-"
            if finding.path and finding.start_line is not None:
                location = f"{finding.path}:{finding.start_line}"
            note = "suppression expired" if finding.fingerprint in expired else ""
            lines.append(
                f"| {finding.level} | {_cell(finding.rule_id)} | {_cell(location)} | "
                f"{_cell(', '.join(finding.tools))} | {_cell(finding.message)} | {note} |"
            )
    return "\n".join(lines) + "\n"


def _parse_date(value: object, where: str) -> _dt.date:
    if not isinstance(value, str) or not _DATE_RE.match(value):
        raise SarifError(f"{where}.expires must be an ISO date string (YYYY-MM-DD)")
    try:
        return _dt.date.fromisoformat(value)
    except ValueError:
        raise SarifError(f"{where}.expires must be an ISO date string (YYYY-MM-DD)") from None


def _line_key(line: int | None) -> int:
    return 0 if line is None else line


def _finding_order(finding: MergedFinding) -> tuple[int, str, int, str, str]:
    return (
        _SEVERITY_RANK[finding.level],
        finding.path,
        _line_key(finding.start_line),
        finding.rule_id,
        finding.fingerprint,
    )


def _cell(text: str) -> str:
    return text.replace("|", "\\|").replace("\n", " ")
