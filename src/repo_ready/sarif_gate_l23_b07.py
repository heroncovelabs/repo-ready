"""Merge SARIF findings, apply a baseline, and evaluate a CI severity gate.

``deduplicate`` collapses findings that share a content fingerprint (for
example the same issue reported by two tools), keeping the most severe level
and the sorted union of reporting tools.

``parse_baseline`` reads suppressions of the form::

    {"suppressions": [{"fingerprint": "<sha256>", "reason": "...",
                       "expires": "YYYY-MM-DD"}]}

Every suppression must carry an expiration date.  A suppression is honoured
through its ``expires`` day; afterwards the finding counts as active again and
is also listed as expired, so stale baselines fail the gate.

``evaluate_gate`` applies per-level caps from :class:`GateThresholds` to the
active findings and ``render_markdown`` turns the result into a deterministic
Markdown summary.  All inputs are validated and malformed data raises
:class:`~repo_ready.sarif_normalizer_l23_b07.SarifError` (fail closed).
"""

from __future__ import annotations

import dataclasses
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import date
from typing import Any

from .sarif_normalizer_l23_b07 import LEVELS, SarifError, SarifFinding, finding_sort_key

GATED_LEVELS = ("error", "warning", "note")
_FINGERPRINT_RE = re.compile(r"^[0-9a-f]{64}$")


@dataclass(frozen=True)
class Suppression:
    """A baseline entry suppressing one fingerprint until ``expires``."""

    fingerprint: str
    reason: str
    expires: date

    def is_expired(self, today: date) -> bool:
        return today > self.expires


@dataclass(frozen=True)
class GateThresholds:
    """Maximum allowed active findings per level; ``None`` means unlimited."""

    max_error: int | None = 0
    max_warning: int | None = None
    max_note: int | None = None

    def __post_init__(self) -> None:
        for level in GATED_LEVELS:
            cap = self.cap(level)
            if cap is not None and (isinstance(cap, bool) or not isinstance(cap, int) or cap < 0):
                raise SarifError(f"max_{level} must be a non-negative integer or None")

    def cap(self, level: str) -> int | None:
        return getattr(self, f"max_{level}")


@dataclass(frozen=True)
class GateResult:
    """Outcome of :func:`evaluate_gate`."""

    passed: bool
    active: tuple[SarifFinding, ...]
    suppressed: tuple[SarifFinding, ...]
    expired: tuple[SarifFinding, ...]
    counts: Mapping[str, int]
    violations: tuple[str, ...]
    thresholds: GateThresholds


def deduplicate(findings: Iterable[SarifFinding]) -> list[SarifFinding]:
    """Merge findings with equal fingerprints; return them sorted."""
    merged: dict[str, SarifFinding] = {}
    for finding in findings:
        existing = merged.get(finding.fingerprint)
        if existing is None:
            merged[finding.fingerprint] = finding
            continue
        merged[finding.fingerprint] = dataclasses.replace(
            existing,
            level=min(existing.level, finding.level, key=LEVELS.index),
            tools=tuple(sorted(set(existing.tools) | set(finding.tools))),
        )
    return sorted(merged.values(), key=finding_sort_key)


def parse_baseline(data: Mapping[str, Any]) -> dict[str, Suppression]:
    """Return suppressions keyed by fingerprint; raise ``SarifError`` if invalid."""
    if not isinstance(data, Mapping):
        raise SarifError("baseline must be a JSON object")
    entries = data.get("suppressions")
    if not isinstance(entries, list):
        raise SarifError("baseline 'suppressions' must be a list")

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
            expiry = date.fromisoformat(expires) if isinstance(expires, str) else None
        except ValueError:
            expiry = None
        if expiry is None:
            raise SarifError(f"{where}.expires must be an ISO date (YYYY-MM-DD)")
        suppressions[fingerprint] = Suppression(fingerprint, reason.strip(), expiry)
    return suppressions


def evaluate_gate(
    findings: Iterable[SarifFinding],
    baseline: Mapping[str, Suppression],
    thresholds: GateThresholds,
    *,
    today: date,
) -> GateResult:
    """Deduplicate ``findings``, apply ``baseline`` as of ``today``, and gate them."""
    active: list[SarifFinding] = []
    suppressed: list[SarifFinding] = []
    expired: list[SarifFinding] = []
    for finding in deduplicate(findings):
        suppression = baseline.get(finding.fingerprint)
        if suppression is None:
            active.append(finding)
        elif suppression.is_expired(today):
            expired.append(finding)
            active.append(finding)
        else:
            suppressed.append(finding)

    counts = {level: sum(1 for f in active if f.level == level) for level in LEVELS}
    violations = tuple(
        f"{counts[level]} active {level} finding(s) exceed the cap of {thresholds.cap(level)}"
        for level in GATED_LEVELS
        if thresholds.cap(level) is not None and counts[level] > thresholds.cap(level)
    )
    return GateResult(
        passed=not violations,
        active=tuple(active),
        suppressed=tuple(suppressed),
        expired=tuple(expired),
        counts=counts,
        violations=violations,
        thresholds=thresholds,
    )


def render_markdown(result: GateResult) -> str:
    """Render ``result`` as a deterministic Markdown summary."""
    lines = [
        f"## SARIF gate: {'PASS' if result.passed else 'FAIL'}",
        "",
        "| Level | Active | Cap |",
        "| --- | ---: | ---: |",
    ]
    for level in GATED_LEVELS:
        cap = result.thresholds.cap(level)
        lines.append(f"| {level} | {result.counts[level]} | {'unlimited' if cap is None else cap} |")
    lines += [
        "",
        f"Suppressed: {len(result.suppressed)}; expired suppressions: {len(result.expired)}",
    ]
    if result.violations:
        lines += ["", "### Violations", ""]
        lines += [f"- {violation}" for violation in result.violations]
    if result.active:
        expired = {finding.fingerprint for finding in result.expired}
        lines += ["", "### Active findings", ""]
        for finding in result.active:
            location = f"{finding.path}:{finding.start_line}" if finding.path else "(no location)"
            note = " (suppression expired)" if finding.fingerprint in expired else ""
            lines.append(
                f"- **{finding.level}** {_md_escape(finding.rule_id)} at {_md_escape(location)}"
                f" ({_md_escape(', '.join(finding.tools))}): {_md_escape(finding.message)}{note}"
            )
    return "\n".join(lines) + "\n"


def _md_escape(text: str) -> str:
    """Flatten newlines and neutralize characters that break Markdown lists."""
    flat = " ".join(text.split())
    return re.sub(r"([\\`*_\[\]|<>])", r"\\\1", flat)
