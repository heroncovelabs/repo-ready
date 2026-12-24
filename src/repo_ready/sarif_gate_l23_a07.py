"""Merge SARIF findings, apply a baseline, and evaluate a CI severity gate.

Findings from several tools are deduplicated on their content fingerprint
plus start line; a merged finding keeps the most severe level and lists every
reporting tool.  A baseline suppresses findings by fingerprint until its
``expires`` date (inclusive).  Once a suppression has expired the finding is
reported separately *and* counted as active, so stale baselines fail the gate
instead of hiding issues forever.

The gate compares active counts per level against configurable caps
(``None`` means unlimited) and the outcome renders to deterministic Markdown.
The evaluation date is always passed in explicitly, never read from the
clock.  Malformed baselines and thresholds raise ``ValueError``.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, replace
from datetime import date
from typing import Any

from repo_ready.sarif_normalizer_l23_a07 import LEVELS, Finding, parse_sarif

_FINGERPRINT_RE = re.compile(r"^[0-9a-f]{64}$")
_SEVERITY_RANK = {level: rank for rank, level in enumerate(LEVELS)}
_CAPPED_LEVELS = ("error", "warning", "note")


@dataclass(frozen=True)
class Suppression:
    fingerprint: str
    reason: str
    expires: date


@dataclass(frozen=True)
class GateThresholds:
    """Maximum allowed active findings per level; ``None`` disables a cap."""

    max_errors: int | None = 0
    max_warnings: int | None = None
    max_notes: int | None = None

    def __post_init__(self) -> None:
        for name in ("max_errors", "max_warnings", "max_notes"):
            value = getattr(self, name)
            if value is None:
                continue
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{name} must be a non-negative integer or None")

    def cap_for(self, level: str) -> int | None:
        return {"error": self.max_errors, "warning": self.max_warnings, "note": self.max_notes}[level]


@dataclass(frozen=True)
class GateResult:
    passed: bool
    thresholds: GateThresholds
    counts: dict[str, int]
    violations: tuple[str, ...]
    active: tuple[Finding, ...]
    expired: tuple[Finding, ...]
    suppressed: tuple[Finding, ...]


def deduplicate(findings: Iterable[Finding]) -> list[Finding]:
    """Merge findings sharing a fingerprint and start line, sorted stably."""
    merged: dict[tuple[str, int], Finding] = {}
    for finding in findings:
        key = (finding.fingerprint, finding.start_line)
        existing = merged.get(key)
        if existing is None:
            merged[key] = finding
            continue
        level = min(existing.level, finding.level, key=_SEVERITY_RANK.__getitem__)
        tools = tuple(sorted(set(existing.tools) | set(finding.tools)))
        merged[key] = replace(existing, level=level, tools=tools)
    return sorted(merged.values(), key=_sort_key)


def parse_baseline(document: Mapping[str, Any]) -> dict[str, Suppression]:
    """Validate a baseline mapping and index its suppressions by fingerprint.

    Expected shape: ``{"suppressions": [{"fingerprint": <sha256 hex>,
    "reason": <text>, "expires": "YYYY-MM-DD"}, ...]}``.
    """
    if not isinstance(document, Mapping):
        raise ValueError("baseline must be an object")
    entries = document.get("suppressions")
    if not isinstance(entries, list):
        raise ValueError("baseline is missing a 'suppressions' array")
    suppressions: dict[str, Suppression] = {}
    for index, entry in enumerate(entries):
        where = f"suppressions[{index}]"
        if not isinstance(entry, Mapping):
            raise ValueError(f"{where} must be an object")
        fingerprint = entry.get("fingerprint")
        if not isinstance(fingerprint, str) or not _FINGERPRINT_RE.match(fingerprint):
            raise ValueError(f"{where}.fingerprint must be a lowercase SHA-256 hex digest")
        if fingerprint in suppressions:
            raise ValueError(f"{where}.fingerprint is duplicated")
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
        suppressions[fingerprint] = Suppression(fingerprint, reason.strip(), expiry)
    return suppressions


def apply_baseline(
    findings: Iterable[Finding], suppressions: Mapping[str, Suppression], today: date
) -> tuple[list[Finding], list[Finding], list[Finding]]:
    """Split findings into ``(active, suppressed, expired)``.

    A suppression is honoured through its ``expires`` date; afterwards the
    finding lands in ``expired`` and must be treated as active by callers.
    """
    active: list[Finding] = []
    suppressed: list[Finding] = []
    expired: list[Finding] = []
    for finding in findings:
        suppression = suppressions.get(finding.fingerprint)
        if suppression is None:
            active.append(finding)
        elif suppression.expires < today:
            expired.append(finding)
        else:
            suppressed.append(finding)
    return active, suppressed, expired


def evaluate_gate(
    sarif_documents: Iterable[str | bytes | Mapping[str, Any]],
    baseline: Mapping[str, Any] | None,
    thresholds: GateThresholds,
    today: date,
) -> GateResult:
    """Parse, merge and baseline SARIF logs, then check them against caps."""
    findings = deduplicate(
        finding for document in sarif_documents for finding in parse_sarif(document)
    )
    suppressions = parse_baseline(baseline) if baseline is not None else {}
    active, suppressed, expired = apply_baseline(findings, suppressions, today)

    gated = sorted(active + expired, key=_sort_key)
    counts = {level: 0 for level in LEVELS}
    for finding in gated:
        counts[finding.level] += 1
    violations = []
    for level in _CAPPED_LEVELS:
        cap = thresholds.cap_for(level)
        if cap is not None and counts[level] > cap:
            violations.append(f"{counts[level]} {level} finding(s) exceed the cap of {cap}")
    return GateResult(
        passed=not violations,
        thresholds=thresholds,
        counts=counts,
        violations=tuple(violations),
        active=tuple(gated),
        expired=tuple(expired),
        suppressed=tuple(suppressed),
    )


def render_markdown(result: GateResult) -> str:
    """Render a gate result as a deterministic Markdown summary."""
    lines = [
        f"# SARIF gate: {'PASS' if result.passed else 'FAIL'}",
        "",
        "| Level | Active | Cap |",
        "| --- | ---: | ---: |",
    ]
    for level in _CAPPED_LEVELS:
        cap = result.thresholds.cap_for(level)
        lines.append(f"| {level} | {result.counts[level]} | {'unlimited' if cap is None else cap} |")
    lines.append("")
    lines.append(
        f"Suppressed: {len(result.suppressed)}; expired suppressions: {len(result.expired)}"
    )
    if result.violations:
        lines += ["", "## Violations", ""]
        lines += [f"- {violation}" for violation in result.violations]
    expired = set(result.expired)
    sections = (
        ("Active findings", result.active),
        ("Suppressed findings", result.suppressed),
    )
    for title, findings in sections:
        if not findings:
            continue
        lines += [
            "",
            f"## {title} ({len(findings)})",
            "",
            "| Level | Rule | Location | Tools | Fingerprint | Note |",
            "| --- | --- | --- | --- | --- | --- |",
        ]
        for finding in findings:
            location = f"{finding.path}:{finding.start_line}" if finding.path else "(none)"
            note = "suppression expired" if finding in expired else ""
            cells = (
                finding.level,
                finding.rule_id,
                location,
                ", ".join(finding.tools),
                finding.fingerprint[:12],
                note,
            )
            lines.append("| " + " | ".join(_escape_cell(cell) for cell in cells) + " |")
    return "\n".join(lines) + "\n"


def _sort_key(finding: Finding) -> tuple[str, int, str, str]:
    return (finding.path, finding.start_line, finding.rule_id, finding.fingerprint)


def _escape_cell(text: str) -> str:
    return text.replace("\\", "\\\\").replace("|", "\\|").replace("\n", " ")
