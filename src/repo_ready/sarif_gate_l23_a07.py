"""Merge SARIF findings from several tools, apply a baseline and gate CI.

The pipeline is deterministic and takes no implicit inputs (the current date
is always passed in):

1. :func:`deduplicate` collapses findings sharing a content fingerprint into
   one :class:`MergedFinding`, keeping the most severe level, the first
   location and the sorted set of reporting tools.
2. :func:`parse_baseline` validates a suppression baseline of the shape
   ``{"version": 1, "suppressions": [{"fingerprint", "reason", "expires"}]}``
   where ``expires`` is an ISO ``YYYY-MM-DD`` date.  Malformed baselines raise
   :class:`BaselineError`.
3. :func:`evaluate_gate` splits findings into suppressed and active ones.  A
   suppression is honoured through its ``expires`` date inclusive; once
   expired, the finding is reported as active again and counts towards the
   severity caps.
4. :func:`render_markdown` renders a :class:`GateResult` as a stable Markdown
   summary.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import date
from typing import Any

from .sarif_normalizer_l23_a07 import LEVEL_ORDER, NormalizedFinding

BASELINE_VERSION = 1
GATED_LEVELS = ("error", "warning", "note")

_FINGERPRINT_RE = re.compile(r"^[0-9a-f]{64}$")
_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


class BaselineError(ValueError):
    """Raised when a suppression baseline is malformed."""


@dataclass(frozen=True)
class MergedFinding:
    fingerprint: str
    rule_id: str
    level: str
    message: str
    path: str
    start_line: int | None
    tools: tuple[str, ...]


@dataclass(frozen=True)
class Suppression:
    fingerprint: str
    reason: str
    expires: date

    def is_active(self, today: date) -> bool:
        return today <= self.expires


@dataclass(frozen=True)
class GateThresholds:
    """Maximum number of active findings allowed per level; ``None`` is unlimited."""

    max_error: int | None = 0
    max_warning: int | None = None
    max_note: int | None = None

    def __post_init__(self) -> None:
        for level in GATED_LEVELS:
            cap = self.cap(level)
            if cap is not None and (isinstance(cap, bool) or not isinstance(cap, int) or cap < 0):
                raise ValueError(f"max_{level} must be a non-negative integer or None")

    def cap(self, level: str) -> int | None:
        return getattr(self, f"max_{level}")


@dataclass(frozen=True)
class GateResult:
    passed: bool
    active: tuple[MergedFinding, ...]
    suppressed: tuple[MergedFinding, ...]
    expired: tuple[MergedFinding, ...]
    counts: dict[str, int]
    thresholds: GateThresholds
    violations: tuple[str, ...]


def deduplicate(findings: Iterable[NormalizedFinding]) -> list[MergedFinding]:
    """Collapse findings with equal fingerprints across tools and runs.

    The merged finding keeps the most severe level and the location that
    sorts first; its ``tools`` are the sorted distinct reporting tools.  The
    result is sorted by severity (most severe first), path, line and rule.
    """
    groups: dict[str, list[NormalizedFinding]] = {}
    for finding in findings:
        groups.setdefault(finding.fingerprint, []).append(finding)

    merged = []
    for fingerprint, group in groups.items():
        first = min(group, key=lambda item: (item.path, item.start_line or 0, item.tool))
        merged.append(
            MergedFinding(
                fingerprint=fingerprint,
                rule_id=first.rule_id,
                level=min((item.level for item in group), key=LEVEL_ORDER.index),
                message=first.message,
                path=first.path,
                start_line=first.start_line,
                tools=tuple(sorted({item.tool for item in group})),
            )
        )
    return sorted(merged, key=_finding_order)


def parse_baseline(baseline: Mapping[str, Any]) -> dict[str, Suppression]:
    """Validate ``baseline`` and return its suppressions keyed by fingerprint."""
    if not isinstance(baseline, Mapping):
        raise BaselineError("baseline must be an object")
    if baseline.get("version") != BASELINE_VERSION:
        raise BaselineError(f"unsupported baseline version; expected {BASELINE_VERSION}")
    entries = baseline.get("suppressions")
    if not isinstance(entries, list):
        raise BaselineError("baseline 'suppressions' must be an array")

    suppressions: dict[str, Suppression] = {}
    for index, entry in enumerate(entries):
        where = f"suppressions[{index}]"
        if not isinstance(entry, Mapping):
            raise BaselineError(f"{where} must be an object")
        fingerprint = entry.get("fingerprint")
        if not isinstance(fingerprint, str) or not _FINGERPRINT_RE.match(fingerprint):
            raise BaselineError(f"{where} has an invalid 'fingerprint'")
        if fingerprint in suppressions:
            raise BaselineError(f"{where} duplicates an earlier fingerprint")
        reason = entry.get("reason")
        if not isinstance(reason, str) or not reason.strip():
            raise BaselineError(f"{where} is missing a 'reason'")
        suppressions[fingerprint] = Suppression(
            fingerprint=fingerprint,
            reason=reason.strip(),
            expires=_parse_date(entry.get("expires"), where),
        )
    return suppressions


def evaluate_gate(
    findings: Iterable[NormalizedFinding],
    baseline: Mapping[str, Any] | None,
    thresholds: GateThresholds,
    today: date,
) -> GateResult:
    """Deduplicate ``findings``, apply ``baseline`` as of ``today`` and gate them.

    Findings whose suppression has expired are both listed in ``expired`` and
    counted as ``active``.  The gate fails when any level's active count
    exceeds its cap in ``thresholds``.
    """
    suppressions = parse_baseline(baseline) if baseline is not None else {}
    active: list[MergedFinding] = []
    suppressed: list[MergedFinding] = []
    expired: list[MergedFinding] = []
    for finding in deduplicate(findings):
        suppression = suppressions.get(finding.fingerprint)
        if suppression is None:
            active.append(finding)
        elif suppression.is_active(today):
            suppressed.append(finding)
        else:
            expired.append(finding)
            active.append(finding)

    counts = {level: sum(1 for item in active if item.level == level) for level in LEVEL_ORDER}
    violations = []
    for level in GATED_LEVELS:
        cap = thresholds.cap(level)
        if cap is not None and counts[level] > cap:
            violations.append(f"{counts[level]} active {level} finding(s) exceed the cap of {cap}")
    return GateResult(
        passed=not violations,
        active=tuple(active),
        suppressed=tuple(suppressed),
        expired=tuple(expired),
        counts=counts,
        thresholds=thresholds,
        violations=tuple(violations),
    )


def render_markdown(result: GateResult) -> str:
    """Render ``result`` as a deterministic Markdown summary."""
    lines = [
        "# SARIF gate: " + ("PASSED" if result.passed else "FAILED"),
        "",
        "| Level | Active | Cap |",
        "| --- | --- | --- |",
    ]
    for level in GATED_LEVELS:
        cap = result.thresholds.cap(level)
        lines.append(f"| {level} | {result.counts[level]} | {'unlimited' if cap is None else cap} |")
    lines.append("")
    lines.append(
        f"Suppressed: {len(result.suppressed)}. Expired suppressions: {len(result.expired)}."
    )
    if result.violations:
        lines += ["", "## Violations", ""]
        lines += [f"- {violation}" for violation in result.violations]
    if result.active:
        lines += ["", "## Active findings", ""]
        expired = {item.fingerprint for item in result.expired}
        for finding in result.active:
            note = " (suppression expired)" if finding.fingerprint in expired else ""
            lines.append(f"- {_describe(finding)}{note}")
    return "\n".join(lines) + "\n"


def _describe(finding: MergedFinding) -> str:
    location = finding.path or "<no location>"
    if finding.start_line is not None:
        location += f":{finding.start_line}"
    return (
        f"**{finding.level}** `{finding.rule_id}` {location} - {finding.message} "
        f"[{', '.join(finding.tools)}]"
    )


def _parse_date(value: object, where: str) -> date:
    if not isinstance(value, str) or not _DATE_RE.match(value):
        raise BaselineError(f"{where} 'expires' must be a YYYY-MM-DD date")
    try:
        return date.fromisoformat(value)
    except ValueError:
        raise BaselineError(f"{where} 'expires' is not a valid date") from None


def _finding_order(finding: MergedFinding) -> tuple[Any, ...]:
    return (
        LEVEL_ORDER.index(finding.level),
        finding.path,
        finding.start_line or 0,
        finding.rule_id,
        finding.fingerprint,
    )
