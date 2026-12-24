"""Merge SARIF findings, apply a baseline of suppressions, and gate CI.

The pipeline is:

1. ``deduplicate`` merges findings from several tools/runs that share a
   content fingerprint, keeping the most severe level and recording every
   reporting tool.
2. ``parse_baseline`` reads suppressions keyed by fingerprint.  Every
   suppression must carry a reason and an ISO ``expires`` date.
3. ``evaluate_gate`` splits findings into suppressed and active ones.  A
   suppression whose expiry date is before ``today`` no longer applies, so its
   finding counts as active and can fail the gate.  Active findings are
   counted per level and compared with the configured caps.
4. ``render_markdown`` renders a deterministic summary of the result.

Every function fails closed: malformed baselines or thresholds raise
:class:`repo_ready.sarif_normalizer_l23_b07.SarifError`.
"""

from __future__ import annotations

import datetime as dt
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, replace
from typing import Any

from .sarif_normalizer_l23_b07 import LEVELS, Finding, SarifError

GATED_LEVELS = ("error", "warning", "note")
_SEVERITY_RANK = {level: rank for rank, level in enumerate(LEVELS)}
_FINGERPRINT_RE = re.compile(r"^[0-9a-f]{64}$")


@dataclass(frozen=True)
class Suppression:
    """A baseline entry that suppresses one fingerprint until ``expires``."""

    fingerprint: str
    reason: str
    expires: dt.date

    def is_active(self, today: dt.date) -> bool:
        """Return whether the suppression still applies on ``today`` (inclusive)."""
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
                raise SarifError(f"threshold for {level} must be a non-negative integer or None")


@dataclass(frozen=True)
class GateResult:
    """Outcome of evaluating findings against a baseline and thresholds."""

    passed: bool
    active: tuple[Finding, ...]
    suppressed: tuple[Finding, ...]
    expired: tuple[Finding, ...]
    counts: Mapping[str, int]
    violations: tuple[str, ...]


def deduplicate(findings: Iterable[Finding]) -> list[Finding]:
    """Merge findings sharing a fingerprint and return them in a stable order.

    The merged finding keeps the most severe level and the sorted union of
    tools that reported it.
    """
    merged: dict[str, Finding] = {}
    for finding in findings:
        existing = merged.get(finding.fingerprint)
        if existing is None:
            merged[finding.fingerprint] = finding
            continue
        level = min(existing.level, finding.level, key=_SEVERITY_RANK.__getitem__)
        tools = tuple(sorted(set(existing.tools) | set(finding.tools)))
        merged[finding.fingerprint] = replace(existing, level=level, tools=tools)
    return sorted(merged.values(), key=_sort_key)


def parse_baseline(baseline: Mapping[str, Any]) -> dict[str, Suppression]:
    """Return suppressions keyed by fingerprint from a baseline mapping.

    Expected shape: ``{"suppressions": [{"fingerprint": "<sha256>",
    "reason": "...", "expires": "YYYY-MM-DD"}, ...]}``.
    """
    if not isinstance(baseline, Mapping):
        raise SarifError("baseline must be an object")
    entries = baseline.get("suppressions")
    if not isinstance(entries, list):
        raise SarifError("baseline must contain a 'suppressions' array")

    suppressions: dict[str, Suppression] = {}
    for index, entry in enumerate(entries):
        where = f"suppressions[{index}]"
        if not isinstance(entry, Mapping):
            raise SarifError(f"{where} must be an object")
        fingerprint = entry.get("fingerprint")
        if not isinstance(fingerprint, str) or not _FINGERPRINT_RE.match(fingerprint):
            raise SarifError(f"{where}.fingerprint must be a lowercase SHA-256 hex digest")
        if fingerprint in suppressions:
            raise SarifError(f"{where}.fingerprint is duplicated")
        reason = entry.get("reason")
        if not isinstance(reason, str) or not reason.strip():
            raise SarifError(f"{where}.reason is required")
        expires = entry.get("expires")
        try:
            expiry = dt.date.fromisoformat(expires) if isinstance(expires, str) else None
        except ValueError:
            expiry = None
        if expiry is None:
            raise SarifError(f"{where}.expires must be an ISO date (YYYY-MM-DD)")
        suppressions[fingerprint] = Suppression(fingerprint, reason.strip(), expiry)
    return suppressions


def evaluate_gate(
    findings: Iterable[Finding],
    suppressions: Mapping[str, Suppression],
    thresholds: GateThresholds,
    today: dt.date,
) -> GateResult:
    """Deduplicate ``findings``, apply ``suppressions`` and check ``thresholds``."""
    active: list[Finding] = []
    suppressed: list[Finding] = []
    expired: list[Finding] = []
    for finding in deduplicate(findings):
        suppression = suppressions.get(finding.fingerprint)
        if suppression is None:
            active.append(finding)
        elif suppression.is_active(today):
            suppressed.append(finding)
        else:
            expired.append(finding)
            active.append(finding)

    counts = {level: sum(1 for f in active if f.level == level) for level in LEVELS}
    violations = tuple(
        f"{level}: {counts[level]} active finding(s) exceed cap of {cap}"
        for level in GATED_LEVELS
        if (cap := getattr(thresholds, level)) is not None and counts[level] > cap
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
        "| --- | ---: |",
    ]
    lines += [f"| {level} | {result.counts[level]} |" for level in LEVELS]
    lines += ["", f"Suppressed: {len(result.suppressed)}", f"Expired suppressions: {len(result.expired)}"]
    if result.violations:
        lines += ["", "## Violations", ""]
        lines += [f"- {violation}" for violation in result.violations]
    if result.active:
        lines += [
            "",
            "## Active findings",
            "",
            "| Level | Rule | Location | Tools | Message |",
            "| --- | --- | --- | --- | --- |",
        ]
        lines += [_finding_row(finding) for finding in result.active]
    return "\n".join(lines) + "\n"


def _finding_row(finding: Finding) -> str:
    location = finding.path or "-"
    if finding.start_line is not None:
        location += f":{finding.start_line}"
    cells = (finding.level, finding.rule_id, location, ", ".join(finding.tools), finding.message)
    return "| " + " | ".join(_escape_cell(cell) for cell in cells) + " |"


def _escape_cell(text: str) -> str:
    return " ".join(text.split()).replace("|", "\\|")


def _sort_key(finding: Finding) -> tuple[int, str, int, str, str]:
    return (
        _SEVERITY_RANK[finding.level],
        finding.path,
        finding.start_line or 0,
        finding.rule_id,
        finding.fingerprint,
    )
