"""Merge SARIF findings, apply baseline suppressions and evaluate a CI gate.

``merge_findings`` deduplicates findings from several tools by content
fingerprint.  ``parse_baseline`` reads suppressions of the form::

    {"suppressions": [{"fingerprint": "<sha256>", "reason": "...", "expires": "2027-01-31"}]}

A suppression hides matching findings through its ``expires`` date
(inclusive); once expired, the findings count as active again and the
suppression is reported as expired.  ``evaluate_gate`` compares active
finding counts per level against :class:`GateThresholds` caps and
``render_markdown`` produces a deterministic summary of the outcome.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, replace
from datetime import date
from typing import Any

from .sarif_normalizer_l23_c07 import LEVELS, Finding, SarifError, normalize_sarif, sort_key

GATED_LEVELS = ("error", "warning", "note")
_FINGERPRINT_RE = re.compile(r"^[0-9a-f]{64}$")


@dataclass(frozen=True)
class Suppression:
    """A baseline entry hiding findings with ``fingerprint`` until ``expires``."""

    fingerprint: str
    reason: str
    expires: date

    def is_active(self, today: date) -> bool:
        return today <= self.expires


@dataclass(frozen=True)
class GateThresholds:
    """Maximum allowed active findings per level; ``None`` means unlimited."""

    error: int | None = 0
    warning: int | None = None
    note: int | None = None

    def __post_init__(self) -> None:
        for level in GATED_LEVELS:
            cap = getattr(self, level)
            if cap is not None and (isinstance(cap, bool) or not isinstance(cap, int) or cap < 0):
                raise ValueError(f"{level} cap must be a non-negative integer or None")


@dataclass(frozen=True)
class GateResult:
    """Outcome of :func:`evaluate_gate`; all tuples are deterministically sorted."""

    passed: bool
    counts: Mapping[str, int]
    thresholds: GateThresholds
    active: tuple[Finding, ...]
    suppressed: tuple[Finding, ...]
    expired: tuple[Suppression, ...]
    violations: tuple[str, ...]


def merge_findings(findings: Iterable[Finding]) -> list[Finding]:
    """Collapse findings sharing a fingerprint into one, sorted by ``sort_key``.

    The merged finding keeps the most severe level, the lowest line number
    and the union of reporting tools.
    """
    merged: dict[str, Finding] = {}
    for finding in findings:
        existing = merged.get(finding.fingerprint)
        if existing is None:
            merged[finding.fingerprint] = finding
            continue
        lines = [line for line in (existing.line, finding.line) if line is not None]
        merged[finding.fingerprint] = replace(
            existing,
            level=min(existing.level, finding.level, key=LEVELS.index),
            line=min(lines) if lines else None,
            tools=tuple(sorted(set(existing.tools) | set(finding.tools))),
        )
    return sorted(merged.values(), key=sort_key)


def merge_logs(logs: Iterable[Any]) -> list[Finding]:
    """Normalize every decoded SARIF log in ``logs`` and merge their findings."""
    return merge_findings(finding for log in logs for finding in normalize_sarif(log))


def parse_baseline(data: Any) -> list[Suppression]:
    """Return the suppressions of a decoded baseline, failing closed on bad entries."""
    if not isinstance(data, Mapping) or not isinstance(data.get("suppressions"), list):
        raise SarifError("baseline must be an object with a 'suppressions' array")
    suppressions: dict[str, Suppression] = {}
    for index, entry in enumerate(data["suppressions"]):
        where = f"suppressions[{index}]"
        if not isinstance(entry, Mapping):
            raise SarifError(f"{where} must be an object")
        fingerprint = entry.get("fingerprint")
        if not isinstance(fingerprint, str) or not _FINGERPRINT_RE.match(fingerprint):
            raise SarifError(f"{where}.fingerprint must be a lowercase SHA-256 hex digest")
        if fingerprint in suppressions:
            raise SarifError(f"{where}.fingerprint duplicates an earlier suppression")
        reason = entry.get("reason")
        if not isinstance(reason, str) or not reason.strip():
            raise SarifError(f"{where}.reason must be a non-empty string")
        suppressions[fingerprint] = Suppression(
            fingerprint, reason.strip(), _expiry(entry.get("expires"), f"{where}.expires")
        )
    return sorted(suppressions.values(), key=lambda s: s.fingerprint)


def evaluate_gate(
    findings: Iterable[Finding],
    suppressions: Iterable[Suppression],
    thresholds: GateThresholds,
    *,
    today: date,
) -> GateResult:
    """Apply ``suppressions`` as of ``today`` and check active counts against ``thresholds``."""
    by_fingerprint = {suppression.fingerprint: suppression for suppression in suppressions}
    active: list[Finding] = []
    suppressed: list[Finding] = []
    expired: dict[str, Suppression] = {}
    for finding in merge_findings(findings):
        suppression = by_fingerprint.get(finding.fingerprint)
        if suppression is not None and suppression.is_active(today):
            suppressed.append(finding)
            continue
        if suppression is not None:
            expired[suppression.fingerprint] = suppression
        active.append(finding)

    counts = {level: sum(1 for f in active if f.level == level) for level in GATED_LEVELS}
    violations = tuple(
        f"{level}: {counts[level]} active finding(s) exceed cap of {cap}"
        for level in GATED_LEVELS
        if (cap := getattr(thresholds, level)) is not None and counts[level] > cap
    )
    return GateResult(
        passed=not violations,
        counts=counts,
        thresholds=thresholds,
        active=tuple(active),
        suppressed=tuple(suppressed),
        expired=tuple(sorted(expired.values(), key=lambda s: s.fingerprint)),
        violations=violations,
    )


def render_markdown(result: GateResult) -> str:
    """Render ``result`` as a deterministic Markdown summary."""
    lines = [
        f"## SARIF gate: {'PASS' if result.passed else 'FAIL'}",
        "",
        "| Level | Active | Cap |",
        "| --- | ---: | ---: |",
    ]
    for level in GATED_LEVELS:
        cap = getattr(result.thresholds, level)
        lines.append(f"| {level} | {result.counts[level]} | {'unlimited' if cap is None else cap} |")
    lines.extend(["", f"Suppressed: {len(result.suppressed)}", ""])
    if result.violations:
        lines.extend(["### Violations", ""])
        lines.extend(f"- {violation}" for violation in result.violations)
        lines.append("")
    if result.expired:
        lines.extend(["### Expired suppressions", ""])
        lines.extend(
            f"- `{s.fingerprint[:12]}` expired {s.expires.isoformat()}: {_cell(s.reason)}"
            for s in result.expired
        )
        lines.append("")
    if result.active:
        lines.extend(
            [
                "### Active findings",
                "",
                "| Level | Rule | Location | Tools | Message |",
                "| --- | --- | --- | --- | --- |",
            ]
        )
        lines.extend(
            f"| {f.level} | {_cell(f.rule_id)} | {_cell(_location(f))} | "
            f"{_cell(', '.join(f.tools))} | {_cell(f.message)} |"
            for f in result.active
        )
        lines.append("")
    return "\n".join(lines)


def _expiry(value: Any, where: str) -> date:
    if not isinstance(value, str):
        raise SarifError(f"{where} must be an ISO date (YYYY-MM-DD)")
    try:
        return date.fromisoformat(value)
    except ValueError as exc:
        raise SarifError(f"{where} must be an ISO date (YYYY-MM-DD)") from exc


def _location(finding: Finding) -> str:
    if not finding.path:
        return "-"
    return finding.path if finding.line is None else f"{finding.path}:{finding.line}"


def _cell(text: str) -> str:
    """Escape ``text`` for use inside a Markdown table cell."""
    return text.replace("\\", "\\\\").replace("|", "\\|").replace("\n", " ")
