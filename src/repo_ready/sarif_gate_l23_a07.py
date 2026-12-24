"""Merge SARIF findings from several tools, apply a baseline and gate CI.

``merge_findings`` deduplicates findings by content fingerprint across tools
and runs, keeping the most severe level and recording every reporting tool.
``parse_baseline`` reads suppressions of the form::

    {"suppressions": [
        {"fingerprint": "<sha256>", "reason": "...", "expires": "2027-01-31"}
    ]}

``evaluate_gate`` splits findings into suppressed and active ones.  A
suppression is active through its ``expires`` date inclusive; once expired
its finding counts as active again (and is listed as such) so stale
baselines cannot hide issues forever.  Active findings are counted per level
and compared against the caps in :class:`GateConfig`.  ``render_markdown``
produces a deterministic summary of the result.

The evaluation date is always passed in explicitly so results are
reproducible.  Malformed baselines and configs raise :class:`GateError`.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, replace
from datetime import date
from typing import Any

from .sarif_normalizer_l23_a07 import LEVELS, Finding, finding_sort_key

GATED_LEVELS = ("error", "warning", "note")
_FINGERPRINT_RE = re.compile(r"^[0-9a-f]{64}$")


class GateError(ValueError):
    """Raised when a baseline or gate configuration is malformed."""


@dataclass(frozen=True)
class Suppression:
    """A baseline entry suppressing one fingerprint until ``expires``."""

    fingerprint: str
    reason: str
    expires: date

    def is_active(self, today: date) -> bool:
        return today <= self.expires


@dataclass(frozen=True)
class GateConfig:
    """Maximum number of active findings allowed per level; ``None`` is unlimited."""

    max_error: int | None = 0
    max_warning: int | None = None
    max_note: int | None = None

    def __post_init__(self) -> None:
        for level in GATED_LEVELS:
            cap = self.cap(level)
            if cap is not None and (isinstance(cap, bool) or not isinstance(cap, int) or cap < 0):
                raise GateError(f"max_{level} must be a non-negative integer or None")

    def cap(self, level: str) -> int | None:
        return getattr(self, f"max_{level}")


@dataclass(frozen=True)
class GateResult:
    """Outcome of :func:`evaluate_gate`."""

    passed: bool
    config: GateConfig
    today: date
    active: tuple[Finding, ...]
    expired: tuple[Finding, ...]
    suppressed: tuple[Finding, ...]
    counts: Mapping[str, int]
    violations: tuple[str, ...]


def merge_findings(*finding_lists: Iterable[Finding]) -> list[Finding]:
    """Deduplicate findings by fingerprint, keeping the most severe level."""
    merged: dict[str, Finding] = {}
    for findings in finding_lists:
        for finding in findings:
            existing = merged.get(finding.fingerprint)
            if existing is None:
                merged[finding.fingerprint] = finding
                continue
            level = min(existing.level, finding.level, key=LEVELS.index)
            tools = tuple(sorted(set(existing.tools) | set(finding.tools)))
            merged[finding.fingerprint] = replace(existing, level=level, tools=tools)
    return sorted(merged.values(), key=finding_sort_key)


def parse_baseline(doc: Mapping[str, Any]) -> list[Suppression]:
    """Validate a decoded baseline document and return its suppressions."""
    if not isinstance(doc, Mapping):
        raise GateError("baseline must be a JSON object")
    entries = doc.get("suppressions")
    if not isinstance(entries, list):
        raise GateError("baseline must contain a 'suppressions' array")
    suppressions: list[Suppression] = []
    seen: set[str] = set()
    for index, entry in enumerate(entries):
        where = f"suppressions[{index}]"
        if not isinstance(entry, Mapping):
            raise GateError(f"{where} must be an object")
        fingerprint = entry.get("fingerprint")
        if not isinstance(fingerprint, str) or not _FINGERPRINT_RE.match(fingerprint):
            raise GateError(f"{where}.fingerprint must be a lowercase SHA-256 hex digest")
        if fingerprint in seen:
            raise GateError(f"{where}.fingerprint is duplicated")
        seen.add(fingerprint)
        reason = entry.get("reason")
        if not isinstance(reason, str) or not reason.strip():
            raise GateError(f"{where}.reason must be a non-empty string")
        suppressions.append(
            Suppression(fingerprint=fingerprint, reason=reason.strip(), expires=_parse_date(entry, where))
        )
    return suppressions


def evaluate_gate(
    findings: Iterable[Finding],
    suppressions: Iterable[Suppression],
    config: GateConfig,
    today: date,
) -> GateResult:
    """Apply ``suppressions`` to deduplicated ``findings`` and check the caps."""
    by_fingerprint = {item.fingerprint: item for item in suppressions}
    active: list[Finding] = []
    expired: list[Finding] = []
    suppressed: list[Finding] = []
    for finding in merge_findings(findings):
        suppression = by_fingerprint.get(finding.fingerprint)
        if suppression is None:
            active.append(finding)
        elif suppression.is_active(today):
            suppressed.append(finding)
        else:
            expired.append(finding)
            active.append(finding)

    counts = {level: sum(1 for item in active if item.level == level) for level in GATED_LEVELS}
    violations = []
    for level in GATED_LEVELS:
        cap = config.cap(level)
        if cap is not None and counts[level] > cap:
            violations.append(f"{counts[level]} active {level} finding(s) exceed the cap of {cap}")
    return GateResult(
        passed=not violations,
        config=config,
        today=today,
        active=tuple(active),
        expired=tuple(expired),
        suppressed=tuple(suppressed),
        counts=counts,
        violations=tuple(violations),
    )


def render_markdown(result: GateResult) -> str:
    """Render ``result`` as a deterministic Markdown summary."""
    expired = {item.fingerprint for item in result.expired}
    lines = [
        f"## SARIF gate: {'PASSED' if result.passed else 'FAILED'}",
        "",
        f"Evaluated on {result.today.isoformat()}.",
        "",
        "| Level | Active | Cap |",
        "| --- | ---: | ---: |",
    ]
    for level in GATED_LEVELS:
        cap = result.config.cap(level)
        lines.append(f"| {level} | {result.counts[level]} | {'unlimited' if cap is None else cap} |")
    lines.append("")
    lines.append(
        f"Suppressed: {len(result.suppressed)}; expired suppressions: {len(result.expired)}."
    )
    if result.violations:
        lines.extend(["", "### Violations", ""])
        lines.extend(f"- {violation}" for violation in result.violations)
    if result.active:
        lines.extend(["", "### Active findings", ""])
        lines.append("| Level | Rule | Location | Tools | Message |")
        lines.append("| --- | --- | --- | --- | --- |")
        for finding in result.active:
            note = " (suppression expired)" if finding.fingerprint in expired else ""
            lines.append(
                f"| {finding.level} | {_cell(finding.rule_id)} | {_cell(_location(finding))} "
                f"| {_cell(', '.join(finding.tools))} | {_cell(finding.message)}{note} |"
            )
    return "\n".join(lines) + "\n"


def _parse_date(entry: Mapping[str, Any], where: str) -> date:
    value = entry.get("expires")
    if not isinstance(value, str):
        raise GateError(f"{where}.expires must be an ISO date string (YYYY-MM-DD)")
    try:
        return date.fromisoformat(value)
    except ValueError:
        raise GateError(f"{where}.expires must be an ISO date string (YYYY-MM-DD)") from None


def _location(finding: Finding) -> str:
    if not finding.uri:
        return "-"
    return finding.uri if finding.start_line is None else f"{finding.uri}:{finding.start_line}"


def _cell(text: str) -> str:
    return text.replace("|", "\\|")
