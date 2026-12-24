"""Merge SARIF findings, apply a suppression baseline and evaluate a CI gate.

``merge_sarif`` parses several SARIF logs (see
:mod:`repo_ready.sarif_normalizer_l23_c07`) and collapses findings sharing a
content fingerprint into one, keeping the most severe level and recording
every tool that reported it.

A baseline is a JSON object ``{"suppressions": [...]}`` whose entries carry a
64-hex ``fingerprint``, a non-empty ``reason`` and an ISO ``expires`` date.
A suppression is honoured through its expiry date inclusive; afterwards the
finding is reported as expired and counts as active again.  Malformed
baselines raise :class:`BaselineError` rather than suppressing anything.

``evaluate_gate`` compares active findings against per-level caps and
``render_markdown`` produces a deterministic summary for CI logs or PR
comments.
"""

from __future__ import annotations

import datetime as dt
import json
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, replace
from typing import Any

from .sarif_normalizer_l23_c07 import LEVELS, NormalizedFinding, parse_sarif

GATED_LEVELS = ("error", "warning", "note")
_FINGERPRINT_RE = re.compile(r"^[0-9a-f]{64}$")


class BaselineError(ValueError):
    """Raised when a suppression baseline is malformed."""


@dataclass(frozen=True)
class Suppression:
    fingerprint: str
    reason: str
    expires: dt.date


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
    passed: bool
    active: tuple[NormalizedFinding, ...]
    suppressed: tuple[NormalizedFinding, ...]
    expired: tuple[NormalizedFinding, ...]
    counts: Mapping[str, int]
    violations: tuple[str, ...]


def merge_sarif(sources: Iterable[str | bytes | Mapping[str, Any]]) -> list[NormalizedFinding]:
    """Parse every SARIF log in ``sources`` and return deduplicated findings."""
    findings: list[NormalizedFinding] = []
    for source in sources:
        findings.extend(parse_sarif(source))
    return deduplicate(findings)


def deduplicate(findings: Iterable[NormalizedFinding]) -> list[NormalizedFinding]:
    """Collapse findings with equal fingerprints into one, sorted.

    The merged finding keeps the most severe level, the lowest non-zero start
    line and the sorted union of reporting tools.
    """
    merged: dict[str, NormalizedFinding] = {}
    for finding in sorted(findings):
        existing = merged.get(finding.fingerprint)
        if existing is None:
            merged[finding.fingerprint] = finding
            continue
        lines = [line for line in (existing.start_line, finding.start_line) if line]
        merged[finding.fingerprint] = replace(
            existing,
            level=min(existing.level, finding.level, key=LEVELS.index),
            start_line=min(lines, default=0),
            tools=tuple(sorted(set(existing.tools) | set(finding.tools))),
        )
    return sorted(merged.values())


def load_baseline(source: str | bytes | Mapping[str, Any]) -> list[Suppression]:
    """Parse a suppression baseline; raise :class:`BaselineError` if malformed."""
    if isinstance(source, (str, bytes)):
        try:
            source = json.loads(source)
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise BaselineError("baseline is not valid JSON") from exc
    entries = source.get("suppressions") if isinstance(source, Mapping) else None
    if not isinstance(entries, list):
        raise BaselineError("baseline must be an object with a 'suppressions' array")

    suppressions: dict[str, Suppression] = {}
    for index, entry in enumerate(entries):
        where = f"suppressions[{index}]"
        if not isinstance(entry, Mapping):
            raise BaselineError(f"{where} must be an object")
        fingerprint = entry.get("fingerprint")
        if not isinstance(fingerprint, str) or not _FINGERPRINT_RE.match(fingerprint):
            raise BaselineError(f"{where}.fingerprint must be a 64-character lowercase hex string")
        if fingerprint in suppressions:
            raise BaselineError(f"{where}.fingerprint is duplicated")
        reason = entry.get("reason")
        if not isinstance(reason, str) or not reason.strip():
            raise BaselineError(f"{where}.reason must be a non-empty string")
        expires = entry.get("expires")
        try:
            expiry = dt.date.fromisoformat(expires) if isinstance(expires, str) else None
        except ValueError:
            expiry = None
        if expiry is None:
            raise BaselineError(f"{where}.expires must be an ISO date (YYYY-MM-DD)")
        suppressions[fingerprint] = Suppression(fingerprint, reason.strip(), expiry)
    return sorted(suppressions.values(), key=lambda item: item.fingerprint)


def evaluate_gate(
    findings: Iterable[NormalizedFinding],
    suppressions: Iterable[Suppression],
    thresholds: GateThresholds,
    today: dt.date,
) -> GateResult:
    """Apply ``suppressions`` as of ``today`` and check active counts against caps.

    Findings with an expired suppression are active and listed in ``expired``.
    Findings at level ``none`` are never counted against a cap.
    """
    by_fingerprint = {item.fingerprint: item for item in suppressions}
    active: list[NormalizedFinding] = []
    suppressed: list[NormalizedFinding] = []
    expired: list[NormalizedFinding] = []
    for finding in deduplicate(findings):
        suppression = by_fingerprint.get(finding.fingerprint)
        if suppression is None:
            active.append(finding)
        elif suppression.expires >= today:
            suppressed.append(finding)
        else:
            expired.append(finding)
            active.append(finding)

    counts = {level: sum(1 for item in active if item.level == level) for level in GATED_LEVELS}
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
    """Render ``result`` as a deterministic Markdown summary."""
    lines = [
        f"## SARIF gate: {'PASS' if result.passed else 'FAIL'}",
        "",
        "| Level | Active |",
        "| --- | ---: |",
    ]
    lines.extend(f"| {level} | {result.counts[level]} |" for level in GATED_LEVELS)
    lines.extend(
        [
            "",
            f"Suppressed: {len(result.suppressed)}; expired suppressions: {len(result.expired)}",
        ]
    )
    if result.violations:
        lines.extend(["", "### Violations", ""])
        lines.extend(f"- {violation}" for violation in result.violations)
    if result.active:
        expired = {item.fingerprint for item in result.expired}
        lines.extend(["", "### Active findings", ""])
        lines.append("| Level | Rule | Location | Tools | Note |")
        lines.append("| --- | --- | --- | --- | --- |")
        ordered = sorted(result.active, key=lambda item: (LEVELS.index(item.level), item))
        for item in ordered:
            location = f"{item.uri}:{item.start_line}" if item.start_line else item.uri or "-"
            note = "suppression expired" if item.fingerprint in expired else ""
            lines.append(
                f"| {item.level} | {_cell(item.rule_id)} | {_cell(location)} "
                f"| {_cell(', '.join(item.tools))} | {note} |"
            )
    return "\n".join(lines) + "\n"


def _cell(text: str) -> str:
    return text.replace("|", "\\|")
