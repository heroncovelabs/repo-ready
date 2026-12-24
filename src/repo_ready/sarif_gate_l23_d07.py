"""Merge SARIF findings, apply a suppression baseline and evaluate a CI gate.

``merge_findings`` deduplicates findings from several tools by content
fingerprint, keeping the most severe level and the union of reporting tools.
``load_baseline`` validates a suppression baseline of the form::

    {"suppressions": [{"fingerprint": "<sha256>", "reason": "...",
                       "expires": "YYYY-MM-DD"}]}

``evaluate_gate`` splits findings into suppressed and active ones.  A
suppression covers its finding through the ``expires`` date inclusive; after
that the finding is reported as expired *and* counted as active, so stale
suppressions fail the gate.  Active error/warning/note counts are compared to
the caps in :class:`GateConfig`.  ``render_markdown`` produces a deterministic
summary for CI logs or pull-request comments.

All inputs are validated fail-closed and evaluation takes ``today`` explicitly
so results never depend on the wall clock.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, replace
from datetime import date
from typing import Any

from .sarif_normalizer_l23_d07 import SarifFinding, level_rank, sort_key

GATED_LEVELS = ("error", "warning", "note")
_FINGERPRINT_RE = re.compile(r"^[0-9a-f]{64}$")


class BaselineError(ValueError):
    """Raised when a suppression baseline is malformed."""


@dataclass(frozen=True)
class Suppression:
    fingerprint: str
    reason: str
    expires: date


@dataclass(frozen=True)
class GateConfig:
    """Maximum allowed active findings per level; ``None`` means unlimited."""

    max_errors: int | None = 0
    max_warnings: int | None = None
    max_notes: int | None = None

    def __post_init__(self) -> None:
        for name in ("max_errors", "max_warnings", "max_notes"):
            cap = getattr(self, name)
            if cap is not None and (isinstance(cap, bool) or not isinstance(cap, int) or cap < 0):
                raise ValueError(f"{name} must be a non-negative integer or None")

    def cap_for(self, level: str) -> int | None:
        return {"error": self.max_errors, "warning": self.max_warnings, "note": self.max_notes}[level]


@dataclass(frozen=True)
class GateResult:
    passed: bool
    active: tuple[SarifFinding, ...]
    suppressed: tuple[SarifFinding, ...]
    expired: tuple[SarifFinding, ...]
    counts: dict[str, int]
    violations: tuple[str, ...]


def merge_findings(*finding_lists: Iterable[SarifFinding]) -> list[SarifFinding]:
    """Deduplicate findings across tools by fingerprint, sorted deterministically."""
    merged: dict[str, SarifFinding] = {}
    for findings in finding_lists:
        for finding in findings:
            existing = merged.get(finding.fingerprint)
            if existing is None:
                merged[finding.fingerprint] = finding
                continue
            level = min(existing.level, finding.level, key=level_rank)
            tools = tuple(sorted(set(existing.tools) | set(finding.tools)))
            merged[finding.fingerprint] = replace(existing, level=level, tools=tools)
    return sorted(merged.values(), key=sort_key)


def load_baseline(data: Mapping[str, Any]) -> dict[str, Suppression]:
    """Validate a baseline mapping and return suppressions keyed by fingerprint."""
    if not isinstance(data, Mapping):
        raise BaselineError("baseline must be an object")
    entries = data.get("suppressions")
    if not isinstance(entries, list):
        raise BaselineError("baseline 'suppressions' must be an array")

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
        expires = entry.get("expires")
        try:
            expiry = date.fromisoformat(expires) if isinstance(expires, str) else None
        except ValueError:
            expiry = None
        if expiry is None:
            raise BaselineError(f"{where}.expires must be an ISO date (YYYY-MM-DD)")
        suppressions[fingerprint] = Suppression(fingerprint, reason.strip(), expiry)
    return suppressions


def evaluate_gate(
    findings: Iterable[SarifFinding],
    suppressions: Mapping[str, Suppression],
    config: GateConfig,
    today: date,
) -> GateResult:
    """Apply suppressions and severity caps to ``findings`` as of ``today``."""
    active: list[SarifFinding] = []
    suppressed: list[SarifFinding] = []
    expired: list[SarifFinding] = []
    for finding in sorted(findings, key=sort_key):
        suppression = suppressions.get(finding.fingerprint)
        if suppression is None:
            active.append(finding)
        elif today <= suppression.expires:
            suppressed.append(finding)
        else:
            expired.append(finding)
            active.append(finding)

    counts = {level: sum(1 for f in active if f.level == level) for level in GATED_LEVELS}
    violations = []
    for level in GATED_LEVELS:
        cap = config.cap_for(level)
        if cap is not None and counts[level] > cap:
            violations.append(f"{counts[level]} active {level} finding(s) exceed the cap of {cap}")
    return GateResult(
        passed=not violations,
        active=tuple(active),
        suppressed=tuple(suppressed),
        expired=tuple(expired),
        counts=counts,
        violations=tuple(violations),
    )


def render_markdown(result: GateResult) -> str:
    """Render a deterministic Markdown summary of ``result``."""
    lines = [
        f"## SARIF gate: {'PASSED' if result.passed else 'FAILED'}",
        "",
        "| Level | Active |",
        "| --- | ---: |",
    ]
    lines.extend(f"| {level} | {result.counts[level]} |" for level in GATED_LEVELS)
    lines.extend(
        [
            "",
            f"Suppressed: {len(result.suppressed)}, expired suppressions: {len(result.expired)}",
        ]
    )
    if result.violations:
        lines.extend(["", "### Violations", ""])
        lines.extend(f"- {violation}" for violation in result.violations)
    if result.active:
        expired = {finding.fingerprint for finding in result.expired}
        lines.extend(["", "### Active findings", ""])
        lines.append("| Level | Rule | Location | Tools | Message |")
        lines.append("| --- | --- | --- | --- | --- |")
        for finding in result.active:
            location = f"{finding.path}:{finding.start_line}" if finding.path else "-"
            note = " (suppression expired)" if finding.fingerprint in expired else ""
            lines.append(
                f"| {finding.level} | `{finding.rule_id}` | {_cell(location)} "
                f"| {_cell(', '.join(finding.tools))} | {_cell(finding.message)}{note} |"
            )
    return "\n".join(lines) + "\n"


def _cell(text: str) -> str:
    return text.replace("|", "\\|")
