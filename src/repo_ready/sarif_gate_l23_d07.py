"""Merge SARIF findings from several tools, apply a baseline, and gate CI.

``merge_findings`` deduplicates normalized findings by content fingerprint,
keeping the highest severity and the sorted set of tools that reported it.
``parse_baseline`` reads suppressions of the form::

    {"version": 1, "suppressions": [
        {"fingerprint": "<sha256>", "expires": "YYYY-MM-DD", "reason": "..."}]}

``apply_baseline`` splits findings into active and suppressed ones.  A
suppression is valid through its ``expires`` date; after that the finding is
reported as active again (and listed as expired), so it counts against the
gate.  ``evaluate_gate`` compares active counts per level with configurable
caps and ``render_markdown`` produces a deterministic summary.  Malformed
baselines raise :class:`BaselineError`.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import date
from typing import Any

from repo_ready.sarif_normalizer_l23_d07 import LEVELS, SarifFinding

BASELINE_VERSION = 1
GATED_LEVELS = ("error", "warning", "note")

_FINGERPRINT_RE = re.compile(r"^[0-9a-f]{64}$")
_SEVERITY_RANK = {level: rank for rank, level in enumerate(LEVELS)}


class BaselineError(ValueError):
    """Raised when a baseline document is malformed."""


@dataclass(frozen=True)
class MergedFinding:
    """A finding deduplicated across tools and runs."""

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
    expires: date
    reason: str


@dataclass(frozen=True)
class TriageResult:
    active: tuple[MergedFinding, ...]
    suppressed: tuple[MergedFinding, ...]
    expired: tuple[MergedFinding, ...]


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
    counts: Mapping[str, int]
    thresholds: GateThresholds
    violations: tuple[str, ...]
    triage: TriageResult


def merge_findings(findings: Iterable[SarifFinding]) -> list[MergedFinding]:
    """Deduplicate findings by fingerprint and return them in a stable order."""
    groups: dict[str, list[SarifFinding]] = {}
    for finding in findings:
        groups.setdefault(finding.fingerprint, []).append(finding)

    merged = []
    for fingerprint, group in groups.items():
        lines = [item.start_line for item in group if item.start_line is not None]
        representative = min(group, key=lambda item: (item.tool, item.message))
        merged.append(
            MergedFinding(
                fingerprint=fingerprint,
                rule_id=representative.rule_id,
                level=max((item.level for item in group), key=_SEVERITY_RANK.__getitem__),
                message=representative.message,
                path=representative.path,
                start_line=min(lines) if lines else None,
                tools=tuple(sorted({item.tool for item in group})),
            )
        )
    return sorted(merged, key=_sort_key)


def parse_baseline(source: str | bytes | Mapping[str, Any]) -> list[Suppression]:
    """Return the suppressions of a baseline document, failing closed."""
    if isinstance(source, (str, bytes)):
        try:
            document = json.loads(source)
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise BaselineError("baseline is not valid JSON") from exc
    else:
        document = source
    if not isinstance(document, Mapping):
        raise BaselineError("baseline must be a JSON object")
    if document.get("version") != BASELINE_VERSION:
        raise BaselineError(f"baseline version must be {BASELINE_VERSION}")
    entries = document.get("suppressions")
    if not isinstance(entries, list):
        raise BaselineError("baseline 'suppressions' must be a list")

    suppressions = []
    seen: set[str] = set()
    for index, entry in enumerate(entries):
        where = f"suppressions[{index}]"
        if not isinstance(entry, Mapping):
            raise BaselineError(f"{where} must be an object")
        fingerprint = entry.get("fingerprint")
        if not isinstance(fingerprint, str) or not _FINGERPRINT_RE.match(fingerprint):
            raise BaselineError(f"{where}.fingerprint must be a SHA-256 hex digest")
        if fingerprint in seen:
            raise BaselineError(f"{where}.fingerprint is duplicated")
        seen.add(fingerprint)
        expires = entry.get("expires")
        try:
            expiry = date.fromisoformat(expires) if isinstance(expires, str) else None
        except ValueError:
            expiry = None
        if expiry is None:
            raise BaselineError(f"{where}.expires must be an ISO date (YYYY-MM-DD)")
        reason = entry.get("reason")
        if not isinstance(reason, str) or not reason.strip():
            raise BaselineError(f"{where}.reason must be a non-empty string")
        suppressions.append(Suppression(fingerprint, expiry, reason))
    return suppressions


def apply_baseline(
    findings: Iterable[MergedFinding], suppressions: Iterable[Suppression], today: date
) -> TriageResult:
    """Split findings into active and suppressed; expired suppressions stay active."""
    by_fingerprint = {item.fingerprint: item for item in suppressions}
    active, suppressed, expired = [], [], []
    for finding in findings:
        suppression = by_fingerprint.get(finding.fingerprint)
        if suppression is None:
            active.append(finding)
        elif today > suppression.expires:
            active.append(finding)
            expired.append(finding)
        else:
            suppressed.append(finding)
    return TriageResult(tuple(active), tuple(suppressed), tuple(expired))


def evaluate_gate(triage: TriageResult, thresholds: GateThresholds) -> GateResult:
    """Compare active finding counts per level against ``thresholds``."""
    counts = {level: 0 for level in GATED_LEVELS}
    for finding in triage.active:
        if finding.level in counts:
            counts[finding.level] += 1
    violations = tuple(
        f"{level}: {counts[level]} active > cap {cap}"
        for level in GATED_LEVELS
        if (cap := getattr(thresholds, level)) is not None and counts[level] > cap
    )
    return GateResult(not violations, counts, thresholds, violations, triage)


def run_gate(
    sarif_findings: Iterable[SarifFinding],
    suppressions: Iterable[Suppression],
    thresholds: GateThresholds,
    today: date,
) -> GateResult:
    """Merge, suppress and gate findings in one step."""
    triage = apply_baseline(merge_findings(sarif_findings), suppressions, today)
    return evaluate_gate(triage, thresholds)


def render_markdown(result: GateResult) -> str:
    """Render a deterministic Markdown summary of a gate result."""
    lines = [
        "# SARIF gate: " + ("PASS" if result.passed else "FAIL"),
        "",
        "| Level | Active | Cap |",
        "| --- | ---: | ---: |",
    ]
    for level in GATED_LEVELS:
        cap = getattr(result.thresholds, level)
        lines.append(f"| {level} | {result.counts[level]} | {'-' if cap is None else cap} |")
    if result.violations:
        lines += ["", "## Violations", ""]
        lines += [f"- {violation}" for violation in result.violations]
    triage = result.triage
    lines += ["", f"## Active findings ({len(triage.active)})", ""]
    lines += _finding_table(triage.active)
    lines += ["", f"## Expired suppressions ({len(triage.expired)})", ""]
    lines += _finding_table(triage.expired)
    lines += ["", f"## Suppressed findings ({len(triage.suppressed)})", ""]
    lines += _finding_table(triage.suppressed)
    return "\n".join(lines) + "\n"


def _finding_table(findings: Iterable[MergedFinding]) -> list[str]:
    rows = [
        f"| {f.level} | {_cell(f.rule_id)} | {_cell(_location(f))} | {_cell(f.message)} "
        f"| {_cell(', '.join(f.tools))} | `{f.fingerprint[:12]}` |"
        for f in findings
    ]
    if not rows:
        return ["_None._"]
    return [
        "| Level | Rule | Location | Message | Tools | Fingerprint |",
        "| --- | --- | --- | --- | --- | --- |",
        *rows,
    ]


def _location(finding: MergedFinding) -> str:
    if finding.start_line is None:
        return finding.path or "-"
    return f"{finding.path}:{finding.start_line}"


def _cell(text: str) -> str:
    return " ".join(text.split()).replace("|", "\\|")


def _sort_key(finding: MergedFinding) -> tuple[Any, ...]:
    return (
        -_SEVERITY_RANK[finding.level],
        finding.path,
        finding.start_line or 0,
        finding.rule_id,
        finding.fingerprint,
    )
