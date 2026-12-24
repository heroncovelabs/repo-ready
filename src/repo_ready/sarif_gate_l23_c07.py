"""Merge SARIF findings from several tools, apply a baseline, and gate CI.

``evaluate_gate`` parses each SARIF log with
:func:`repo_ready.sarif_normalizer_l23_c07.parse_sarif`, collapses findings
that share a content fingerprint (the same issue reported by several tools, or
reported twice) into one :class:`MergedFinding`, removes findings covered by
an unexpired baseline suppression, and compares the remaining per-level counts
against :class:`GateThresholds`.

A baseline is a mapping ``{"suppressions": [{"fingerprint": ..., "reason":
..., "expires": "YYYY-MM-DD"}]}``.  A suppression is honoured strictly before
its ``expires`` date; on or after that date it is expired, and the finding it
covered counts as active again so it fails the gate like any new finding.
The evaluation date is always passed in explicitly, so equal inputs give
equal results and equal Markdown summaries.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import date
from typing import Any

from .sarif_normalizer_l23_c07 import LEVELS, Finding, SarifError, parse_sarif

GATED_LEVELS = ("error", "warning", "note")
_FINGERPRINT_RE = re.compile(r"^[0-9a-f]{64}$")


class BaselineError(ValueError):
    """Raised when a baseline document is malformed."""


@dataclass(frozen=True)
class Suppression:
    """A baseline entry silencing one fingerprint until ``expires``."""

    fingerprint: str
    reason: str
    expires: date

    def is_expired(self, today: date) -> bool:
        return today >= self.expires


@dataclass(frozen=True)
class MergedFinding:
    """A deduplicated finding and every tool that reported it."""

    finding: Finding
    tools: tuple[str, ...]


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
                raise ValueError(f"{level} threshold must be a non-negative integer or None")


@dataclass(frozen=True)
class GateResult:
    """Outcome of a gate evaluation."""

    passed: bool
    active: tuple[MergedFinding, ...]
    suppressed: tuple[MergedFinding, ...]
    expired: tuple[MergedFinding, ...]
    counts: Mapping[str, int]
    violations: tuple[str, ...]
    thresholds: GateThresholds


def parse_baseline(data: Mapping[str, Any]) -> dict[str, Suppression]:
    """Return the suppressions of ``data`` keyed by fingerprint.

    Raises :class:`BaselineError` for a malformed document, an invalid
    fingerprint or date, a missing reason, or a duplicated fingerprint.
    """
    if not isinstance(data, Mapping):
        raise BaselineError("baseline must be an object")
    entries = data.get("suppressions")
    if not isinstance(entries, list):
        raise BaselineError("baseline must have a 'suppressions' list")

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
            expires_date = date.fromisoformat(expires) if isinstance(expires, str) else None
        except ValueError:
            expires_date = None
        if expires_date is None:
            raise BaselineError(f"{where}.expires must be an ISO date (YYYY-MM-DD)")
        suppressions[fingerprint] = Suppression(fingerprint, reason, expires_date)
    return suppressions


def deduplicate(findings: Iterable[Finding]) -> list[MergedFinding]:
    """Collapse findings sharing a fingerprint, keeping the most severe one.

    Ties are broken by tool name and line so the representative does not
    depend on input order.  The result is sorted most severe first, then by
    path, line, rule, and fingerprint.
    """
    groups: dict[str, list[Finding]] = {}
    for finding in findings:
        groups.setdefault(finding.fingerprint, []).append(finding)

    merged = []
    for group in groups.values():
        representative = min(
            group,
            key=lambda f: (LEVELS.index(f.level), f.tool, f.start_line or 0),
        )
        tools = tuple(sorted({f.tool for f in group}))
        merged.append(MergedFinding(representative, tools))
    merged.sort(key=_sort_key)
    return merged


def evaluate_gate(
    sarif_logs: Iterable[str | bytes | Mapping[str, Any]],
    *,
    today: date,
    baseline: Mapping[str, Any] | None = None,
    thresholds: GateThresholds | None = None,
) -> GateResult:
    """Merge ``sarif_logs``, apply ``baseline`` as of ``today``, and gate.

    Raises :class:`SarifError` for any malformed SARIF log and
    :class:`BaselineError` for a malformed baseline, so invalid input never
    produces a passing result.
    """
    if not isinstance(today, date):
        raise TypeError("today must be a datetime.date")
    thresholds = thresholds or GateThresholds()
    suppressions = parse_baseline(baseline) if baseline is not None else {}

    findings: list[Finding] = []
    for index, log in enumerate(sarif_logs):
        try:
            findings.extend(parse_sarif(log))
        except SarifError as exc:
            raise SarifError(f"SARIF log {index}: {exc}") from None

    active: list[MergedFinding] = []
    suppressed: list[MergedFinding] = []
    expired: list[MergedFinding] = []
    for merged in deduplicate(findings):
        suppression = suppressions.get(merged.finding.fingerprint)
        if suppression is None:
            active.append(merged)
        elif suppression.is_expired(today):
            expired.append(merged)
            active.append(merged)
        else:
            suppressed.append(merged)

    counts = {level: 0 for level in GATED_LEVELS}
    for merged in active:
        if merged.finding.level in counts:
            counts[merged.finding.level] += 1

    violations = []
    for level in GATED_LEVELS:
        cap = getattr(thresholds, level)
        if cap is not None and counts[level] > cap:
            violations.append(f"{counts[level]} active {level} finding(s) exceed the cap of {cap}")

    return GateResult(
        passed=not violations,
        active=tuple(active),
        suppressed=tuple(suppressed),
        expired=tuple(expired),
        counts=counts,
        violations=tuple(violations),
        thresholds=thresholds,
    )


def render_markdown(result: GateResult) -> str:
    """Return a deterministic Markdown summary of ``result``."""
    lines = [
        "# SARIF gate: " + ("PASS" if result.passed else "FAIL"),
        "",
        "| Level | Active | Cap |",
        "| --- | ---: | ---: |",
    ]
    for level in GATED_LEVELS:
        cap = getattr(result.thresholds, level)
        lines.append(f"| {level} | {result.counts[level]} | {'unlimited' if cap is None else cap} |")
    lines.append("")
    lines.append(
        f"Active: {len(result.active)}, suppressed: {len(result.suppressed)},"
        f" expired suppressions: {len(result.expired)}"
    )

    if result.violations:
        lines += ["", "## Violations", ""]
        lines += [f"- {violation}" for violation in result.violations]

    expired_fingerprints = {merged.finding.fingerprint for merged in result.expired}
    if result.active:
        lines += ["", "## Active findings", ""]
        lines += ["| Level | Rule | Location | Tools | Message |", "| --- | --- | --- | --- | --- |"]
        for merged in result.active:
            finding = merged.finding
            rule = finding.rule_id
            if finding.fingerprint in expired_fingerprints:
                rule += " (suppression expired)"
            lines.append(
                f"| {finding.level} | {_cell(rule)} | {_cell(_location(finding))}"
                f" | {_cell(', '.join(merged.tools))} | {_cell(finding.message)} |"
            )
    return "\n".join(lines) + "\n"


def _sort_key(merged: MergedFinding) -> tuple[Any, ...]:
    finding = merged.finding
    return (
        LEVELS.index(finding.level),
        finding.path,
        finding.start_line or 0,
        finding.rule_id,
        finding.fingerprint,
    )


def _location(finding: Finding) -> str:
    if not finding.path:
        return "-"
    if finding.start_line is None:
        return finding.path
    return f"{finding.path}:{finding.start_line}"


def _cell(text: str) -> str:
    return " ".join(text.split()).replace("|", "\\|")
