"""Merge SARIF findings across tools, apply a baseline, and evaluate a CI gate.

Findings from several tools are deduplicated by content fingerprint (see
:mod:`repo_ready.sarif_normalizer_l23_a07`); a merged finding keeps the most
severe level and the sorted set of reporting tools.

A baseline lists suppressions, each with a fingerprint, a reason and a
mandatory ``expires`` date (ISO ``YYYY-MM-DD``).  A suppression is honoured up
to and including its expiry date; afterwards the finding counts as active
again so stale suppressions fail the gate instead of hiding issues forever.
Malformed baselines and gate configurations raise :class:`ValueError`.

The gate caps the number of active findings per level; a cap of ``None``
means unlimited.  All output ordering is deterministic.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from datetime import date
from typing import Any

from repo_ready.sarif_normalizer_l23_a07 import LEVELS, Finding

GATED_LEVELS = ("error", "warning", "note")
_SEVERITY_RANK = {level: rank for rank, level in enumerate(LEVELS)}
_FINGERPRINT_RE = re.compile(r"^[0-9a-f]{64}$")


@dataclass(frozen=True)
class MergedFinding:
    """A finding deduplicated across one or more tools."""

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
    """Maximum active findings allowed per level (``None`` = unlimited)."""

    max_error: int | None = 0
    max_warning: int | None = None
    max_note: int | None = None

    def __post_init__(self) -> None:
        for level in GATED_LEVELS:
            cap = self.cap(level)
            if cap is not None and (type(cap) is not int or cap < 0):
                raise ValueError(f"max_{level} must be a non-negative integer or None")

    def cap(self, level: str) -> int | None:
        return getattr(self, f"max_{level}")


@dataclass(frozen=True)
class GateResult:
    passed: bool
    active: tuple[MergedFinding, ...]
    suppressed: tuple[MergedFinding, ...]
    expired: tuple[MergedFinding, ...]
    unused_suppressions: tuple[str, ...]
    counts: Mapping[str, int] = field(default_factory=dict)
    violations: tuple[str, ...] = ()


def merge_findings(findings: Iterable[Finding]) -> list[MergedFinding]:
    """Deduplicate ``findings`` by fingerprint, keeping the most severe level."""
    groups: dict[str, list[Finding]] = {}
    for finding in findings:
        groups.setdefault(finding.fingerprint, []).append(finding)
    merged = []
    for fingerprint, group in groups.items():
        first = min(group, key=lambda item: (_SEVERITY_RANK[item.level], item.tool))
        merged.append(
            MergedFinding(
                fingerprint=fingerprint,
                rule_id=first.rule_id,
                level=first.level,
                message=first.message,
                uri=first.uri,
                start_line=first.start_line,
                tools=tuple(sorted({item.tool for item in group})),
            )
        )
    return sorted(merged, key=_sort_key)


def parse_baseline(data: Any) -> list[Suppression]:
    """Validate a baseline document and return its suppressions."""
    if not isinstance(data, Mapping) or not isinstance(data.get("suppressions"), list):
        raise ValueError("baseline must be an object with a 'suppressions' array")
    suppressions: list[Suppression] = []
    seen: set[str] = set()
    for index, entry in enumerate(data["suppressions"]):
        where = f"suppressions[{index}]"
        if not isinstance(entry, Mapping):
            raise ValueError(f"{where} must be an object")
        fingerprint = entry.get("fingerprint")
        if not isinstance(fingerprint, str) or not _FINGERPRINT_RE.match(fingerprint):
            raise ValueError(f"{where}.fingerprint must be a 64-character lowercase hex digest")
        if fingerprint in seen:
            raise ValueError(f"{where}.fingerprint is duplicated")
        seen.add(fingerprint)
        reason = entry.get("reason")
        if not isinstance(reason, str) or not reason.strip():
            raise ValueError(f"{where}.reason must be a non-empty string")
        expires = entry.get("expires")
        try:
            expiry = date.fromisoformat(expires) if isinstance(expires, str) else None
        except ValueError:
            expiry = None
        if expiry is None:
            raise ValueError(f"{where}.expires must be an ISO date (YYYY-MM-DD)")
        suppressions.append(Suppression(fingerprint, reason, expiry))
    return suppressions


def evaluate_gate(
    findings: Iterable[MergedFinding],
    suppressions: Iterable[Suppression],
    config: GateConfig,
    today: date,
) -> GateResult:
    """Apply ``suppressions`` as of ``today`` and check level caps."""
    by_fingerprint = {suppression.fingerprint: suppression for suppression in suppressions}
    active: list[MergedFinding] = []
    suppressed: list[MergedFinding] = []
    expired: list[MergedFinding] = []
    matched: set[str] = set()
    for finding in sorted(findings, key=_sort_key):
        suppression = by_fingerprint.get(finding.fingerprint)
        if suppression is None:
            active.append(finding)
            continue
        matched.add(finding.fingerprint)
        if suppression.expires < today:
            expired.append(finding)
            active.append(finding)
        else:
            suppressed.append(finding)
    counts = {level: sum(1 for item in active if item.level == level) for level in GATED_LEVELS}
    violations = []
    for level in GATED_LEVELS:
        cap = config.cap(level)
        if cap is not None and counts[level] > cap:
            violations.append(f"{counts[level]} active {level} finding(s) exceed the cap of {cap}")
    return GateResult(
        passed=not violations,
        active=tuple(active),
        suppressed=tuple(suppressed),
        expired=tuple(expired),
        unused_suppressions=tuple(sorted(set(by_fingerprint) - matched)),
        counts=counts,
        violations=tuple(violations),
    )


def render_markdown(result: GateResult, config: GateConfig) -> str:
    """Render a deterministic Markdown summary of ``result``."""
    lines = [
        "# SARIF gate: " + ("PASS" if result.passed else "FAIL"),
        "",
        "| Level | Active | Cap |",
        "| --- | ---: | ---: |",
    ]
    for level in GATED_LEVELS:
        cap = config.cap(level)
        lines.append(f"| {level} | {result.counts[level]} | {'unlimited' if cap is None else cap} |")
    lines += [
        "",
        f"- Suppressed: {len(result.suppressed)}",
        f"- Expired suppressions: {len(result.expired)}",
        f"- Unused suppressions: {len(result.unused_suppressions)}",
    ]
    if result.violations:
        lines += ["", "## Violations", ""]
        lines += [f"- {violation}" for violation in result.violations]
    if result.active:
        expired = {finding.fingerprint for finding in result.expired}
        lines += [
            "",
            "## Active findings",
            "",
            "| Level | Rule | Location | Tools | Message |",
            "| --- | --- | --- | --- | --- |",
        ]
        for finding in result.active:
            location = finding.uri or "-"
            if finding.start_line is not None:
                location += f":{finding.start_line}"
            note = " (suppression expired)" if finding.fingerprint in expired else ""
            lines.append(
                f"| {finding.level} | {_cell(finding.rule_id)} | {_cell(location)} | "
                f"{_cell(', '.join(finding.tools))} | {_cell(finding.message)}{note} |"
            )
    return "\n".join(lines) + "\n"


def _sort_key(finding: MergedFinding) -> tuple[Any, ...]:
    return (
        _SEVERITY_RANK[finding.level],
        finding.uri,
        finding.start_line or 0,
        finding.rule_id,
        finding.fingerprint,
    )


def _cell(text: str) -> str:
    return " ".join(text.split()).replace("|", "\\|")
