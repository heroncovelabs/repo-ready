"""Merge SARIF findings, apply baseline suppressions and evaluate a CI gate.

Pure standard library.  Pipeline:

1. :func:`merge_findings` de-duplicates findings across tools by fingerprint,
   keeping the most severe copy (ties broken by tool name) and returning them
   in a deterministic order.
2. :func:`apply_baseline` splits findings using :class:`Suppression` records.
   A finding matched by a suppression whose ``expires`` date is on or after
   ``today`` is suppressed.  A finding matched only by an expired suppression
   stays active and the expired record is reported.
3. :func:`evaluate_gate` counts active findings per level and fails when a
   count exceeds its cap in ``caps`` (``None`` means no cap).
4. :func:`render_markdown` renders the result as a deterministic summary.

Invalid inputs raise :class:`SarifError` (or ``TypeError`` for wrong types).
"""

from __future__ import annotations

import datetime as _dt
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any

from .sarif_normalizer_l23_a07 import LEVELS, Finding, SarifError

__all__ = [
    "GateResult",
    "Suppression",
    "SuppressionResult",
    "apply_baseline",
    "evaluate_gate",
    "load_suppressions",
    "merge_findings",
    "render_markdown",
]

_LEVEL_RANK = {level: index for index, level in enumerate(LEVELS)}


@dataclass(frozen=True)
class Suppression:
    """A baseline entry accepting one fingerprint until ``expires``."""

    fingerprint: str
    expires: _dt.date
    reason: str

    def to_dict(self) -> dict[str, str]:
        return {
            "fingerprint": self.fingerprint,
            "expires": self.expires.isoformat(),
            "reason": self.reason,
        }


@dataclass(frozen=True)
class SuppressionResult:
    """Outcome of :func:`apply_baseline`."""

    active: tuple[Finding, ...]
    suppressed: tuple[Finding, ...]
    expired: tuple[Suppression, ...]


@dataclass(frozen=True)
class GateResult:
    """Outcome of :func:`evaluate_gate`."""

    passed: bool
    counts: Mapping[str, int]
    caps: Mapping[str, int | None]
    violations: tuple[str, ...] = field(default=())


def _parse_date(value: Any, where: str) -> _dt.date:
    if not isinstance(value, str):
        raise SarifError(f"{where}: must be a YYYY-MM-DD string")
    try:
        return _dt.date.fromisoformat(value)
    except ValueError as exc:
        raise SarifError(f"{where}: invalid date {value!r}") from exc


def load_suppressions(entries: Iterable[Mapping[str, Any]]) -> tuple[Suppression, ...]:
    """Validate baseline records of the form ``{fingerprint, expires, reason}``.

    ``fingerprint`` and ``reason`` must be non-empty strings and ``expires`` a
    ISO date string.  Raises :class:`SarifError` naming the bad record.
    """
    result: list[Suppression] = []
    for index, entry in enumerate(entries):
        where = f"suppressions[{index}]"
        if not isinstance(entry, Mapping):
            raise SarifError(f"{where}: must be an object")
        for key in ("fingerprint", "reason"):
            value = entry.get(key)
            if not isinstance(value, str) or not value.strip():
                raise SarifError(f"{where}.{key}: must be a non-empty string")
        expires = _parse_date(entry.get("expires"), f"{where}.expires")
        result.append(
            Suppression(
                fingerprint=entry["fingerprint"].strip(),
                expires=expires,
                reason=entry["reason"].strip(),
            )
        )
    return tuple(result)


def _sort_key(finding: Finding) -> tuple[int, str, str, str, int, str]:
    return (
        _LEVEL_RANK.get(finding.level, len(LEVELS)),
        finding.tool,
        finding.path,
        finding.rule_id,
        finding.line,
        finding.fingerprint,
    )


def merge_findings(findings: Iterable[Finding]) -> tuple[Finding, ...]:
    """Drop duplicate fingerprints, keeping the most severe copy per fingerprint.

    The result is sorted by severity, tool, path, rule, line and fingerprint.
    Raises ``TypeError`` if an item is not a :class:`Finding`.
    """
    best: dict[str, Finding] = {}
    for finding in findings:
        if not isinstance(finding, Finding):
            raise TypeError("findings must contain Finding instances")
        current = best.get(finding.fingerprint)
        if current is None or _sort_key(finding) < _sort_key(current):
            best[finding.fingerprint] = finding
    return tuple(sorted(best.values(), key=_sort_key))


def apply_baseline(
    findings: Iterable[Finding],
    suppressions: Iterable[Suppression],
    today: _dt.date,
) -> SuppressionResult:
    """Split ``findings`` into active and suppressed using ``suppressions``.

    A suppression is live when ``expires >= today``.  Findings matched by a live
    suppression are suppressed; all others are active.  Suppressions that match
    no live finding and are past their date are reported as ``expired``.
    Raises ``TypeError`` when ``today`` is not a ``date``.
    """
    if not isinstance(today, _dt.date):
        raise TypeError("today must be a datetime.date")
    live: dict[str, Suppression] = {}
    expired_map: dict[str, Suppression] = {}
    for suppression in suppressions:
        if suppression.expires >= today:
            live[suppression.fingerprint] = suppression
        else:
            expired_map[suppression.fingerprint] = suppression
    active: list[Finding] = []
    suppressed: list[Finding] = []
    expired_hits: dict[str, Suppression] = {}
    for finding in merge_findings(findings):
        if finding.fingerprint in live:
            suppressed.append(finding)
        else:
            active.append(finding)
            if finding.fingerprint in expired_map:
                expired_hits[finding.fingerprint] = expired_map[finding.fingerprint]
    expired = tuple(sorted(expired_hits.values(), key=lambda s: (s.expires, s.fingerprint)))
    return SuppressionResult(tuple(active), tuple(suppressed), expired)


def evaluate_gate(
    findings: Iterable[Finding],
    caps: Mapping[str, int | None],
) -> GateResult:
    """Fail when active findings of a level exceed that level's cap.

    ``caps`` maps level names (``error``, ``warning``, ``note``, ``none``) to a
    non-negative int or ``None`` (uncapped).  Levels missing from ``caps`` are
    uncapped.  Raises ``ValueError`` for unknown levels or negative caps.
    """
    for level, cap in caps.items():
        if level not in LEVELS:
            raise ValueError(f"unknown level in caps: {level!r}")
        if cap is not None and (isinstance(cap, bool) or not isinstance(cap, int) or cap < 0):
            raise ValueError(f"cap for {level!r} must be a non-negative int or None")
    counts = {level: 0 for level in LEVELS}
    for finding in findings:
        counts[finding.level] = counts.get(finding.level, 0) + 1
    violations = tuple(
        f"{level}: {counts[level]} exceeds cap {caps[level]}"
        for level in LEVELS
        if caps.get(level) is not None and counts[level] > caps[level]
    )
    return GateResult(
        passed=not violations,
        counts=dict(counts),
        caps={level: caps.get(level) for level in LEVELS},
        violations=violations,
    )


def render_markdown(result: SuppressionResult, gate: GateResult) -> str:
    """Render a deterministic Markdown summary of the gate outcome."""
    lines = [
        "# SARIF gate summary",
        "",
        f"Status: {'PASS' if gate.passed else 'FAIL'}",
        "",
        "| Level | Active | Cap |",
        "| --- | ---: | ---: |",
    ]
    for level in LEVELS:
        cap = gate.caps.get(level)
        lines.append(f"| {level} | {gate.counts.get(level, 0)} | {'-' if cap is None else cap} |")
    lines.append("")
    lines.append(f"Suppressed: {len(result.suppressed)}")
    lines.append(f"Expired suppressions: {len(result.expired)}")
    if gate.violations:
        lines.extend(["", "## Violations", ""])
        lines.extend(f"- {violation}" for violation in gate.violations)
    if result.active:
        lines.extend(["", "## Active findings", ""])
        for finding in result.active:
            location = f"{finding.path}:{finding.line}" if finding.path else "-"
            lines.append(
                f"- [{finding.level}] {finding.tool} {finding.rule_id} {location} "
                f"({finding.fingerprint[:12]}): {finding.message}"
            )
    if result.expired:
        lines.extend(["", "## Expired suppressions", ""])
        for suppression in result.expired:
            lines.append(
                f"- {suppression.fingerprint[:12]} expired {suppression.expires.isoformat()}: "
                f"{suppression.reason}"
            )
    return "\n".join(lines) + "\n"
