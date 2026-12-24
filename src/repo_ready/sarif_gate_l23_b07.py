"""Merge SARIF findings, apply a baseline, and evaluate a CI severity gate.

``merge_findings`` deduplicates findings reported by several tools by content
fingerprint, keeping the most severe level and recording every reporting tool.
``parse_baseline`` validates suppression entries (fingerprint, ISO expiry date
and reason) and fails closed on anything malformed.  ``evaluate_gate`` splits
merged findings into active and suppressed sets; a suppression whose expiry
date is before ``today`` no longer applies, so its finding counts as active and
is reported as expired.  Active findings are compared against per-level caps
from :class:`GateConfig`, and ``render_markdown`` produces a deterministic
summary of the outcome.
"""

from __future__ import annotations

import datetime as dt
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass

from repo_ready.sarif_normalizer_l23_b07 import Finding, SarifError, parse_sarif

GATED_LEVELS = ("error", "warning", "note")
_SEVERITY_RANK = {"error": 0, "warning": 1, "note": 2, "none": 3}
_FINGERPRINT_RE = re.compile(r"^[0-9a-f]{64}$")


@dataclass(frozen=True)
class MergedFinding:
    """A finding deduplicated across tools."""

    fingerprint: str
    rule_id: str
    level: str
    message: str
    path: str
    start_line: int
    tools: tuple[str, ...]


@dataclass(frozen=True)
class Suppression:
    """A baseline entry suppressing one fingerprint until ``expires`` (inclusive)."""

    fingerprint: str
    expires: dt.date
    reason: str


@dataclass(frozen=True)
class GateConfig:
    """Maximum number of active findings allowed per level; ``None`` means unlimited."""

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
    """Outcome of :func:`evaluate_gate`."""

    passed: bool
    active: tuple[MergedFinding, ...]
    suppressed: tuple[MergedFinding, ...]
    expired: tuple[MergedFinding, ...]
    counts: Mapping[str, int]
    violations: tuple[str, ...]


def merge_findings(findings: Iterable[Finding]) -> tuple[MergedFinding, ...]:
    """Deduplicate ``findings`` by fingerprint, keeping the most severe level."""
    groups: dict[str, list[Finding]] = {}
    for finding in findings:
        groups.setdefault(finding.fingerprint, []).append(finding)

    merged = []
    for fingerprint, group in groups.items():
        worst = min(group, key=lambda item: (_SEVERITY_RANK[item.level], item.tool))
        merged.append(
            MergedFinding(
                fingerprint=fingerprint,
                rule_id=worst.rule_id,
                level=worst.level,
                message=worst.message,
                path=worst.path,
                start_line=worst.start_line,
                tools=tuple(sorted({item.tool for item in group})),
            )
        )
    return tuple(sorted(merged, key=_sort_key))


def merge_sarif(documents: Iterable[object]) -> tuple[MergedFinding, ...]:
    """Parse every SARIF document and return the deduplicated findings."""
    findings: list[Finding] = []
    for document in documents:
        findings.extend(parse_sarif(document))
    return merge_findings(findings)


def parse_baseline(entries: object) -> dict[str, Suppression]:
    """Validate baseline ``entries`` and return suppressions keyed by fingerprint.

    Each entry must be an object with a 64-hex ``fingerprint``, an ISO-8601
    ``expires`` date and a non-empty ``reason``.  Malformed or duplicate
    entries raise :class:`SarifError`.
    """
    if not isinstance(entries, list):
        raise SarifError("baseline must be an array of suppressions")
    suppressions: dict[str, Suppression] = {}
    for index, entry in enumerate(entries):
        where = f"baseline[{index}]"
        if not isinstance(entry, Mapping):
            raise SarifError(f"{where} must be an object")
        fingerprint = entry.get("fingerprint")
        if not isinstance(fingerprint, str) or not _FINGERPRINT_RE.match(fingerprint):
            raise SarifError(f"{where}.fingerprint must be a 64-character hex string")
        if fingerprint in suppressions:
            raise SarifError(f"{where}.fingerprint duplicates an earlier entry")
        expires = entry.get("expires")
        try:
            expiry = dt.date.fromisoformat(expires) if isinstance(expires, str) else None
        except ValueError:
            expiry = None
        if expiry is None:
            raise SarifError(f"{where}.expires must be an ISO date (YYYY-MM-DD)")
        reason = entry.get("reason")
        if not isinstance(reason, str) or not reason.strip():
            raise SarifError(f"{where}.reason must be a non-empty string")
        suppressions[fingerprint] = Suppression(fingerprint, expiry, reason)
    return suppressions


def evaluate_gate(
    findings: Iterable[MergedFinding],
    suppressions: Mapping[str, Suppression],
    config: GateConfig,
    today: dt.date,
) -> GateResult:
    """Apply ``suppressions`` as of ``today`` and check active findings against ``config``."""
    active: list[MergedFinding] = []
    suppressed: list[MergedFinding] = []
    expired: list[MergedFinding] = []
    for finding in sorted(findings, key=_sort_key):
        suppression = suppressions.get(finding.fingerprint)
        if suppression is None:
            active.append(finding)
        elif today <= suppression.expires:
            suppressed.append(finding)
        else:
            expired.append(finding)
            active.append(finding)

    counts = {level: sum(1 for item in active if item.level == level) for level in GATED_LEVELS}
    violations = []
    for level in GATED_LEVELS:
        cap = config.cap(level)
        if cap is not None and counts[level] > cap:
            violations.append(f"{counts[level]} active {level} finding(s) exceed cap of {cap}")
    return GateResult(
        passed=not violations,
        active=tuple(active),
        suppressed=tuple(suppressed),
        expired=tuple(expired),
        counts=counts,
        violations=tuple(violations),
    )


def render_markdown(result: GateResult, config: GateConfig) -> str:
    """Render a deterministic Markdown summary of a gate result."""
    lines = [
        "# SARIF gate: " + ("PASSED" if result.passed else "FAILED"),
        "",
        "| Level | Active | Cap |",
        "| --- | ---: | ---: |",
    ]
    for level in GATED_LEVELS:
        cap = config.cap(level)
        lines.append(f"| {level} | {result.counts[level]} | {'unlimited' if cap is None else cap} |")
    lines += [
        "",
        f"Suppressed: {len(result.suppressed)}; expired suppressions: {len(result.expired)}",
    ]
    if result.violations:
        lines += ["", "## Violations", ""]
        lines += [f"- {violation}" for violation in result.violations]
    if result.active:
        expired = {item.fingerprint for item in result.expired}
        lines += ["", "## Active findings", ""]
        for item in result.active:
            location = f"{item.path}:{item.start_line}" if item.path else "(no location)"
            note = " (suppression expired)" if item.fingerprint in expired else ""
            message = " ".join(item.message.split())
            lines.append(
                f"- **{item.level}** `{item.rule_id}` {location} — {message} "
                f"[{', '.join(item.tools)}]{note}"
            )
    return "\n".join(lines) + "\n"


def _sort_key(finding: MergedFinding) -> tuple[int, str, int, str, str]:
    return (
        _SEVERITY_RANK[finding.level],
        finding.path,
        finding.start_line,
        finding.rule_id,
        finding.fingerprint,
    )
