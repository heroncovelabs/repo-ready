"""Multi-tool SARIF merging, baseline suppression and CI gate evaluation.

``merge_findings`` deduplicates findings from several SARIF logs by content
fingerprint, keeping the most severe level and the union of reporting tools.
``parse_baseline`` reads suppressions that each carry a mandatory expiry
date; ``evaluate_gate`` applies them against an explicit ``today`` (so runs
are reproducible) and compares the remaining active findings with per-level
caps from ``GateConfig``.  An expired suppression no longer hides anything:
its findings count as active and can fail the gate.  ``render_markdown``
produces a deterministic summary of a ``GateResult``.

Baselines fail closed like SARIF logs: malformed entries raise
``BaselineError`` rather than being skipped.
"""

from __future__ import annotations

import dataclasses
import datetime as dt
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

from .sarif_normalizer_l23_c07 import LEVELS, Finding, parse_sarif, sort_key

# Levels that can be capped; "none" results are informational only.
GATED_LEVELS = ("error", "warning", "note")


class BaselineError(ValueError):
    """Raised when a baseline document is malformed."""


@dataclass(frozen=True)
class Suppression:
    fingerprint: str
    reason: str
    expires: dt.date


@dataclass(frozen=True)
class GateConfig:
    """Maximum allowed active findings per level; ``None`` means unlimited."""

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
    active: tuple[Finding, ...]
    suppressed: tuple[Finding, ...]
    expired: tuple[Finding, ...]
    counts: dict[str, int]
    violations: tuple[str, ...]


def merge_findings(finding_lists: Iterable[Iterable[Finding]]) -> list[Finding]:
    """Deduplicate findings across tools by fingerprint.

    A fingerprint reported more than once keeps its most severe level and the
    sorted union of tool names.  The result is sorted deterministically.
    """
    merged: dict[str, Finding] = {}
    for findings in finding_lists:
        for finding in findings:
            seen = merged.get(finding.fingerprint)
            if seen is None:
                merged[finding.fingerprint] = finding
                continue
            merged[finding.fingerprint] = dataclasses.replace(
                seen,
                level=min(seen.level, finding.level, key=LEVELS.index),
                tools=tuple(sorted(set(seen.tools) | set(finding.tools))),
            )
    return sorted(merged.values(), key=sort_key)


def parse_baseline(baseline: Mapping[str, Any]) -> dict[str, Suppression]:
    """Parse ``{"suppressions": [{"fingerprint", "reason", "expires"}]}``.

    ``expires`` must be an ISO ``YYYY-MM-DD`` date.  Raises ``BaselineError``
    for a missing array, non-object entries, empty fields, invalid dates or
    duplicate fingerprints.
    """
    if not isinstance(baseline, Mapping) or not isinstance(baseline.get("suppressions"), list):
        raise BaselineError("baseline must be an object with a 'suppressions' array")

    suppressions: dict[str, Suppression] = {}
    for index, entry in enumerate(baseline["suppressions"]):
        where = f"suppressions[{index}]"
        if not isinstance(entry, Mapping):
            raise BaselineError(f"{where} must be an object")
        for field in ("fingerprint", "reason", "expires"):
            value = entry.get(field)
            if not isinstance(value, str) or not value.strip():
                raise BaselineError(f"{where} must contain a non-empty '{field}'")
        try:
            expires = dt.date.fromisoformat(entry["expires"])
        except ValueError as exc:
            raise BaselineError(f"{where} has invalid 'expires' date: {entry['expires']!r}") from exc
        fingerprint = entry["fingerprint"].strip()
        if fingerprint in suppressions:
            raise BaselineError(f"{where} duplicates fingerprint {fingerprint}")
        suppressions[fingerprint] = Suppression(fingerprint, entry["reason"].strip(), expires)
    return suppressions


def evaluate_gate(
    logs: Iterable[str | bytes | Mapping[str, Any]],
    baseline: Mapping[str, Any] | None,
    config: GateConfig,
    today: dt.date,
) -> GateResult:
    """Parse, merge, suppress and gate the given SARIF logs.

    A suppression is active through its ``expires`` date inclusive.  Findings
    matched by an expired suppression are reported in ``expired`` and also
    counted as active.  Any parse error propagates, failing the gate closed.
    """
    findings = merge_findings(parse_sarif(log) for log in logs)
    suppressions = parse_baseline(baseline) if baseline is not None else {}

    active, suppressed, expired = [], [], []
    for finding in findings:
        suppression = suppressions.get(finding.fingerprint)
        if suppression is None:
            active.append(finding)
        elif suppression.expires >= today:
            suppressed.append(finding)
        else:
            expired.append(finding)
            active.append(finding)

    counts = {level: sum(1 for f in active if f.level == level) for level in GATED_LEVELS}
    violations = tuple(
        f"{counts[level]} active {level} finding(s) exceed cap {config.cap(level)}"
        for level in GATED_LEVELS
        if config.cap(level) is not None and counts[level] > config.cap(level)
    )
    return GateResult(
        passed=not violations,
        active=tuple(active),
        suppressed=tuple(suppressed),
        expired=tuple(expired),
        counts=counts,
        violations=violations,
    )


def render_markdown(result: GateResult, config: GateConfig) -> str:
    """Render ``result`` as a deterministic Markdown summary."""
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
        f"Suppressed: {len(result.suppressed)}, expired suppressions: {len(result.expired)}",
    ]
    if result.violations:
        lines += ["", "## Violations", ""]
        lines += [f"- {violation}" for violation in result.violations]
    if result.active:
        expired = {finding.fingerprint for finding in result.expired}
        lines += ["", "## Active findings", ""]
        lines += [_finding_line(finding, finding.fingerprint in expired) for finding in result.active]
    return "\n".join(lines) + "\n"


def _finding_line(finding: Finding, expired: bool) -> str:
    location = f"{finding.path}:{finding.start_line}" if finding.path else "(no location)"
    note = " (suppression expired)" if expired else ""
    return (
        f"- **{finding.level}** `{finding.rule_id}` {location} - {finding.message}"
        f" [{', '.join(finding.tools)}] `{finding.fingerprint[:12]}`{note}"
    )
