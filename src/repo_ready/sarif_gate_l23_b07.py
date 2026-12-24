"""Merge SARIF findings, apply a baseline of suppressions and gate CI on them.

Findings from :mod:`repo_ready.sarif_normalizer_l23_b07` are merged by content
fingerprint (``dedupe``), matched against baseline suppressions
(``apply_baseline``) and counted per level against configurable caps
(``evaluate_gate``).  A suppression whose ``expires`` date lies before the
evaluation date no longer hides its finding: the finding is reported as active
and counts against the gate.  ``run_gate`` chains all steps and
``render_markdown`` produces a byte-for-byte reproducible summary.

The evaluation date is always passed in explicitly so results never depend on
the wall clock.  Malformed baselines raise :class:`BaselineError`.
"""

from __future__ import annotations

import datetime as dt
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any

from .sarif_normalizer_l23_b07 import LEVELS, Finding, parse_sarif

GATED_LEVELS = ("error", "warning", "note")
_FINGERPRINT_RE = re.compile(r"^[0-9a-f]{64}$")


class BaselineError(ValueError):
    """Raised when a baseline document is malformed."""


@dataclass(frozen=True)
class Suppression:
    fingerprint: str
    reason: str
    expires: dt.date | None = None

    def is_expired(self, today: dt.date) -> bool:
        return self.expires is not None and self.expires < today


@dataclass(frozen=True)
class Thresholds:
    """Maximum number of active findings allowed per level; ``None`` means unlimited."""

    error: int | None = 0
    warning: int | None = None
    note: int | None = None

    def __post_init__(self) -> None:
        for level in GATED_LEVELS:
            cap = getattr(self, level)
            if cap is not None and (isinstance(cap, bool) or not isinstance(cap, int) or cap < 0):
                raise ValueError(f"{level} cap must be a non-negative integer or None")


@dataclass(frozen=True)
class TriageResult:
    active: tuple[Finding, ...]
    suppressed: tuple[Finding, ...]
    # Fingerprints of active findings whose suppression has expired.
    expired: tuple[str, ...]


@dataclass(frozen=True)
class GateResult:
    passed: bool
    counts: Mapping[str, int]
    thresholds: Thresholds
    triage: TriageResult
    violations: tuple[str, ...] = field(default=())


def dedupe(findings: Iterable[Finding]) -> list[Finding]:
    """Merge findings sharing a fingerprint, keeping the most severe level and all tools."""
    merged: dict[str, Finding] = {}
    for finding in findings:
        existing = merged.get(finding.fingerprint)
        if existing is None:
            merged[finding.fingerprint] = finding
            continue
        level = min(existing.level, finding.level, key=LEVELS.index)
        tools = tuple(sorted(set(existing.tools) | set(finding.tools)))
        merged[finding.fingerprint] = replace(existing, level=level, tools=tools)
    return sorted(merged.values())


def parse_baseline(document: Mapping[str, Any]) -> list[Suppression]:
    """Validate ``{"suppressions": [{"fingerprint", "reason", "expires"?}]}``."""
    if not isinstance(document, Mapping):
        raise BaselineError("baseline must be an object")
    entries = document.get("suppressions")
    if not isinstance(entries, list):
        raise BaselineError("baseline.suppressions must be a list")
    suppressions: list[Suppression] = []
    seen: set[str] = set()
    for index, entry in enumerate(entries):
        where = f"baseline.suppressions[{index}]"
        if not isinstance(entry, Mapping):
            raise BaselineError(f"{where} must be an object")
        fp = entry.get("fingerprint")
        if not isinstance(fp, str) or not _FINGERPRINT_RE.match(fp):
            raise BaselineError(f"{where}.fingerprint must be a 64-character lowercase hex digest")
        if fp in seen:
            raise BaselineError(f"{where}.fingerprint is duplicated")
        seen.add(fp)
        reason = entry.get("reason")
        if not isinstance(reason, str) or not reason.strip():
            raise BaselineError(f"{where}.reason is required and must be a non-empty string")
        suppressions.append(Suppression(fp, reason, _parse_date(entry.get("expires"), where)))
    return suppressions


def _parse_date(value: object, where: str) -> dt.date | None:
    if value is None:
        return None
    if not isinstance(value, str):
        raise BaselineError(f"{where}.expires must be an ISO date string (YYYY-MM-DD)")
    try:
        return dt.date.fromisoformat(value)
    except ValueError as exc:
        raise BaselineError(f"{where}.expires must be an ISO date string (YYYY-MM-DD)") from exc


def apply_baseline(
    findings: Iterable[Finding], suppressions: Iterable[Suppression], today: dt.date
) -> TriageResult:
    """Split findings into active and suppressed; expired suppressions do not apply."""
    by_fingerprint = {s.fingerprint: s for s in suppressions}
    active: list[Finding] = []
    suppressed: list[Finding] = []
    expired: list[str] = []
    for finding in sorted(findings):
        suppression = by_fingerprint.get(finding.fingerprint)
        if suppression is None:
            active.append(finding)
        elif suppression.is_expired(today):
            active.append(finding)
            expired.append(finding.fingerprint)
        else:
            suppressed.append(finding)
    return TriageResult(tuple(active), tuple(suppressed), tuple(expired))


def evaluate_gate(triage: TriageResult, thresholds: Thresholds) -> GateResult:
    """Count active findings per gated level and compare them against the caps."""
    counts = {level: 0 for level in GATED_LEVELS}
    for finding in triage.active:
        if finding.level in counts:
            counts[finding.level] += 1
    violations = tuple(
        f"{level}: {counts[level]} active finding(s) exceed cap {cap}"
        for level in GATED_LEVELS
        if (cap := getattr(thresholds, level)) is not None and counts[level] > cap
    )
    return GateResult(not violations, counts, thresholds, triage, violations)


def run_gate(
    documents: Sequence[str | bytes | Mapping[str, Any]],
    baseline: Mapping[str, Any] | None,
    thresholds: Thresholds,
    today: dt.date,
) -> GateResult:
    """Parse and merge SARIF documents, apply the baseline and evaluate the gate."""
    findings = dedupe(f for document in documents for f in parse_sarif(document))
    suppressions = parse_baseline(baseline) if baseline is not None else []
    return evaluate_gate(apply_baseline(findings, suppressions, today), thresholds)


def render_markdown(result: GateResult) -> str:
    """Render a deterministic Markdown summary of ``result``."""
    triage = result.triage
    expired = set(triage.expired)
    lines = [
        f"# SARIF gate: {'PASS' if result.passed else 'FAIL'}",
        "",
        "| Level | Active | Cap |",
        "| --- | ---: | ---: |",
    ]
    for level in GATED_LEVELS:
        cap = getattr(result.thresholds, level)
        lines.append(f"| {level} | {result.counts[level]} | {'unlimited' if cap is None else cap} |")
    lines += [
        "",
        f"Suppressed findings: {len(triage.suppressed)}",
        f"Expired suppressions: {len(triage.expired)}",
    ]
    if result.violations:
        lines += ["", "## Violations", ""]
        lines += [f"- {violation}" for violation in result.violations]
    if triage.active:
        lines += [
            "",
            "## Active findings",
            "",
            "| Level | Rule | Location | Tools | Message | Fingerprint |",
            "| --- | --- | --- | --- | --- | --- |",
        ]
        ordered = sorted(
            triage.active,
            key=lambda f: (LEVELS.index(f.level), f.path, f.start_line, f.rule_id, f.fingerprint),
        )
        for f in ordered:
            location = f"{f.path}:{f.start_line}" if f.path else "-"
            note = " (suppression expired)" if f.fingerprint in expired else ""
            lines.append(
                f"| {f.level} | {_cell(f.rule_id)} | {_cell(location)} | {_cell(', '.join(f.tools))} "
                f"| {_cell(f.message)}{note} | `{f.fingerprint[:12]}` |"
            )
    return "\n".join(lines) + "\n"


def _cell(text: str) -> str:
    return " ".join(text.split()).replace("|", "\\|")
