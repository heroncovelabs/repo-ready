"""Merge SARIF findings across tools, apply a baseline, and gate CI on severity.

Findings from :mod:`repo_ready.sarif_normalizer_l23_a07` are deduplicated by
content fingerprint; a finding reported by several tools is kept once, with
the most severe level and the sorted set of reporting tools.

A baseline lists suppressions as ``{"fingerprint", "expires", "reason"}``
entries, where ``expires`` is an ISO ``YYYY-MM-DD`` date.  A suppression
covers a finding up to and including its expiry date; afterwards the finding
counts as active again and is reported as expired, so stale suppressions
fail the gate instead of hiding findings forever.

The gate compares active ``error``/``warning``/``note`` counts against
configurable caps (``None`` means unlimited).  The evaluation date is always
passed in explicitly, so results and the Markdown summary are deterministic.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import date
from typing import Any

from repo_ready.sarif_normalizer_l23_a07 import Finding, parse_sarif

GATED_LEVELS = ("error", "warning", "note")
_LEVEL_RANK = {"error": 0, "warning": 1, "note": 2, "none": 3}
_FINGERPRINT_RE = re.compile(r"^[0-9a-f]{64}$")


class BaselineError(ValueError):
    """Raised when a baseline document is malformed."""


@dataclass(frozen=True)
class MergedFinding:
    """A deduplicated finding together with every tool that reported it."""

    fingerprint: str
    rule_id: str
    level: str
    message: str
    path: str
    start_line: int
    tools: tuple[str, ...]


@dataclass(frozen=True)
class Suppression:
    fingerprint: str
    expires: date
    reason: str


@dataclass(frozen=True)
class GateThresholds:
    """Maximum allowed active findings per level; ``None`` means unlimited."""

    error: int | None = 0
    warning: int | None = None
    note: int | None = None

    def __post_init__(self) -> None:
        for level in GATED_LEVELS:
            cap = getattr(self, level)
            if cap is not None and (not isinstance(cap, int) or isinstance(cap, bool) or cap < 0):
                raise ValueError(f"{level} cap must be a non-negative integer or None")


@dataclass(frozen=True)
class GateResult:
    passed: bool
    counts: dict[str, int]
    violations: tuple[str, ...]
    active: tuple[MergedFinding, ...]
    suppressed: tuple[MergedFinding, ...]
    expired: tuple[MergedFinding, ...]


def deduplicate(findings: Iterable[Finding]) -> list[MergedFinding]:
    """Collapse findings sharing a fingerprint, keeping the most severe level.

    The result is sorted by severity, path, line, rule and fingerprint so it
    does not depend on input or tool order.
    """
    groups: dict[str, list[Finding]] = {}
    for finding in findings:
        groups.setdefault(finding.fingerprint, []).append(finding)

    merged = []
    for fingerprint, group in groups.items():
        first = group[0]
        merged.append(
            MergedFinding(
                fingerprint=fingerprint,
                rule_id=first.rule_id,
                level=min((f.level for f in group), key=_LEVEL_RANK.__getitem__),
                message=first.message,
                path=first.path,
                start_line=first.start_line,
                tools=tuple(sorted({f.tool for f in group})),
            )
        )
    return sorted(merged, key=_sort_key)


def merge_sarif(documents: Iterable[str | bytes | Mapping[str, Any]]) -> list[MergedFinding]:
    """Parse every SARIF document and return the deduplicated findings."""
    findings: list[Finding] = []
    for document in documents:
        findings.extend(parse_sarif(document))
    return deduplicate(findings)


def parse_baseline(document: Mapping[str, Any]) -> dict[str, Suppression]:
    """Return suppressions keyed by fingerprint from a baseline mapping.

    Raises :class:`BaselineError` on a missing/ill-typed field, a malformed
    fingerprint or expiry date, or a fingerprint listed twice.
    """
    if not isinstance(document, Mapping):
        raise BaselineError("baseline must be an object")
    entries = document.get("suppressions")
    if not isinstance(entries, list):
        raise BaselineError("baseline.suppressions must be an array")

    suppressions: dict[str, Suppression] = {}
    for index, entry in enumerate(entries):
        where = f"baseline.suppressions[{index}]"
        if not isinstance(entry, Mapping):
            raise BaselineError(f"{where} must be an object")
        fingerprint = entry.get("fingerprint")
        if not isinstance(fingerprint, str) or not _FINGERPRINT_RE.match(fingerprint):
            raise BaselineError(f"{where}.fingerprint must be a 64-character hex digest")
        if fingerprint in suppressions:
            raise BaselineError(f"{where}.fingerprint is duplicated")
        expires = entry.get("expires")
        try:
            if not isinstance(expires, str):
                raise ValueError
            expiry = date.fromisoformat(expires)
        except ValueError:
            raise BaselineError(f"{where}.expires must be a YYYY-MM-DD date") from None
        reason = entry.get("reason")
        if not isinstance(reason, str) or not reason.strip():
            raise BaselineError(f"{where}.reason must be a non-empty string")
        suppressions[fingerprint] = Suppression(fingerprint, expiry, reason.strip())
    return suppressions


def apply_baseline(
    findings: Iterable[MergedFinding],
    suppressions: Mapping[str, Suppression],
    today: date,
) -> tuple[list[MergedFinding], list[MergedFinding], list[MergedFinding]]:
    """Split findings into ``(active, suppressed, expired)``.

    Findings whose suppression expired before ``today`` appear in both
    ``active`` and ``expired``.
    """
    active, suppressed, expired = [], [], []
    for finding in findings:
        suppression = suppressions.get(finding.fingerprint)
        if suppression is None:
            active.append(finding)
        elif suppression.expires >= today:
            suppressed.append(finding)
        else:
            active.append(finding)
            expired.append(finding)
    return active, suppressed, expired


def evaluate_gate(
    findings: Iterable[MergedFinding],
    suppressions: Mapping[str, Suppression],
    thresholds: GateThresholds,
    today: date,
) -> GateResult:
    """Apply the baseline and compare active counts against ``thresholds``."""
    ordered = sorted(findings, key=_sort_key)
    active, suppressed, expired = apply_baseline(ordered, suppressions, today)
    counts = {level: 0 for level in GATED_LEVELS}
    for finding in active:
        if finding.level in counts:
            counts[finding.level] += 1

    violations = []
    for level in GATED_LEVELS:
        cap = getattr(thresholds, level)
        if cap is not None and counts[level] > cap:
            violations.append(f"{level}: {counts[level]} active > cap {cap}")
    return GateResult(
        passed=not violations,
        counts=counts,
        violations=tuple(violations),
        active=tuple(active),
        suppressed=tuple(suppressed),
        expired=tuple(expired),
    )


def render_markdown(result: GateResult, thresholds: GateThresholds) -> str:
    """Return a deterministic Markdown summary of a gate evaluation."""
    lines = [
        f"## SARIF gate: {'PASS' if result.passed else 'FAIL'}",
        "",
        "| Level | Active | Cap |",
        "| --- | ---: | ---: |",
    ]
    for level in GATED_LEVELS:
        cap = getattr(thresholds, level)
        lines.append(f"| {level} | {result.counts[level]} | {'unlimited' if cap is None else cap} |")
    lines.append("")
    lines.append(
        f"Suppressed: {len(result.suppressed)} · Expired suppressions: {len(result.expired)}"
    )

    if result.violations:
        lines += ["", "### Violations", ""]
        lines += [f"- {violation}" for violation in result.violations]
    if result.expired:
        lines += ["", "### Expired suppressions", ""]
        lines += [_finding_line(finding) for finding in result.expired]
    if result.active:
        lines += ["", "### Active findings", ""]
        lines += [_finding_line(finding) for finding in result.active]
    return "\n".join(lines) + "\n"


def _finding_line(finding: MergedFinding) -> str:
    location = finding.path or "(no location)"
    if finding.start_line:
        location = f"{location}:{finding.start_line}"
    return (
        f"- **{finding.level}** `{finding.rule_id}` {location} — {finding.message} "
        f"({', '.join(finding.tools)}; `{finding.fingerprint[:12]}`)"
    )


def _sort_key(finding: MergedFinding) -> tuple[int, str, int, str, str]:
    return (
        _LEVEL_RANK[finding.level],
        finding.path,
        finding.start_line,
        finding.rule_id,
        finding.fingerprint,
    )
