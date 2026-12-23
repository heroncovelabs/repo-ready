"""Multi-tool SARIF merge, baseline suppression and CI gate evaluation.

``merge_findings`` deduplicates normalized findings by content fingerprint,
``parse_baseline`` validates a suppression baseline, ``evaluate_gate``
applies suppressions and per-level caps, and ``render_markdown`` renders a
deterministic summary.  A suppression is honoured up to and including its
``expires`` date; after that the finding is reported as expired and counts
against the caps like any other active finding.  ``today`` is always passed
explicitly so results never depend on the wall clock.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, replace
from datetime import date
from typing import Any

from .sarif_normalizer_l23_c07 import Finding, SarifError, load_findings, sort_key

GATED_LEVELS = ("error", "warning", "note")
_FINGERPRINT = re.compile(r"[0-9a-f]{64}")


@dataclass(frozen=True)
class Suppression:
    """A baseline entry silencing one fingerprint until ``expires`` (inclusive)."""

    fingerprint: str
    reason: str
    expires: date


@dataclass(frozen=True)
class GateThresholds:
    """Maximum active findings allowed per level; ``None`` means unlimited."""

    max_error: int | None = 0
    max_warning: int | None = None
    max_note: int | None = None

    def __post_init__(self) -> None:
        for level in GATED_LEVELS:
            cap = self.cap(level)
            if cap is not None and (not isinstance(cap, int) or isinstance(cap, bool) or cap < 0):
                raise ValueError(f"max_{level} must be a non-negative integer or None")

    def cap(self, level: str) -> int | None:
        return getattr(self, f"max_{level}")


@dataclass(frozen=True)
class GateResult:
    """Outcome of one gate run; ``active`` includes the ``expired`` findings."""

    passed: bool
    active: tuple[Finding, ...]
    suppressed: tuple[Finding, ...]
    expired: tuple[Finding, ...]
    counts: Mapping[str, int]
    violations: tuple[str, ...]


def merge_findings(findings: Iterable[Finding]) -> list[Finding]:
    """Collapse findings sharing a fingerprint into one, across tools and runs.

    The merged finding keeps the most severe level, the earliest known line
    and the sorted union of reporting tools.
    """
    merged: dict[str, Finding] = {}
    # Most severe first, so the first finding per fingerprint fixes the level.
    for finding in sorted(findings, key=sort_key):
        current = merged.get(finding.fingerprint)
        if current is None:
            merged[finding.fingerprint] = finding
            continue
        lines = [line for line in (current.start_line, finding.start_line) if line is not None]
        merged[finding.fingerprint] = replace(
            current,
            start_line=min(lines) if lines else None,
            tools=tuple(sorted(set(current.tools) | set(finding.tools))),
        )
    return sorted(merged.values(), key=sort_key)


def merge_sarif(sources: Iterable[str | bytes | Mapping[str, Any]]) -> list[Finding]:
    """Parse every SARIF log in ``sources`` and return the merged findings."""
    findings: list[Finding] = []
    for source in sources:
        findings.extend(load_findings(source))
    return merge_findings(findings)


def parse_baseline(data: Mapping[str, Any]) -> tuple[Suppression, ...]:
    """Validate a ``{"suppressions": [...]}`` baseline and return its entries.

    Each entry needs a 64-char lowercase hex ``fingerprint``, a non-empty
    ``reason`` and an ISO ``expires`` date.  Raises ``SarifError`` on any
    malformed or duplicate entry so a broken baseline never hides findings.
    """
    if not isinstance(data, Mapping) or not isinstance(data.get("suppressions"), list):
        raise SarifError("baseline must be an object with a 'suppressions' array")
    suppressions: dict[str, Suppression] = {}
    for index, entry in enumerate(data["suppressions"]):
        where = f"suppressions[{index}]"
        if not isinstance(entry, Mapping):
            raise SarifError(f"{where} must be an object")
        fingerprint = entry.get("fingerprint")
        if not isinstance(fingerprint, str) or not _FINGERPRINT.fullmatch(fingerprint):
            raise SarifError(f"{where}.fingerprint must be a sha256 hex digest")
        if fingerprint in suppressions:
            raise SarifError(f"{where}.fingerprint is duplicated")
        reason = entry.get("reason")
        if not isinstance(reason, str) or not reason.strip():
            raise SarifError(f"{where}.reason is required")
        expires = entry.get("expires")
        try:
            expiry = date.fromisoformat(expires)
        except (TypeError, ValueError):
            raise SarifError(f"{where}.expires must be an ISO date (YYYY-MM-DD)") from None
        suppressions[fingerprint] = Suppression(fingerprint, reason.strip(), expiry)
    return tuple(sorted(suppressions.values(), key=lambda s: s.fingerprint))


def evaluate_gate(
    findings: Iterable[Finding],
    suppressions: Iterable[Suppression],
    thresholds: GateThresholds,
    *,
    today: date,
) -> GateResult:
    """Apply ``suppressions`` and ``thresholds`` to deduplicated ``findings``."""
    by_fingerprint = {suppression.fingerprint: suppression for suppression in suppressions}
    active: list[Finding] = []
    suppressed: list[Finding] = []
    expired: list[Finding] = []
    for finding in merge_findings(findings):
        suppression = by_fingerprint.get(finding.fingerprint)
        if suppression is not None and today <= suppression.expires:
            suppressed.append(finding)
            continue
        if suppression is not None:
            expired.append(finding)
        active.append(finding)

    counts = {level: sum(f.level == level for f in active) for level in GATED_LEVELS}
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
    )


def render_markdown(result: GateResult, thresholds: GateThresholds) -> str:
    """Render ``result`` as a deterministic Markdown summary."""
    lines = [
        "# SARIF gate: " + ("PASS" if result.passed else "FAIL"),
        "",
        "| Level | Active | Cap |",
        "| --- | ---: | ---: |",
    ]
    for level in GATED_LEVELS:
        cap = thresholds.cap(level)
        lines.append(f"| {level} | {result.counts[level]} | {'-' if cap is None else cap} |")
    lines += [
        "",
        f"Suppressed: {len(result.suppressed)}; expired suppressions: {len(result.expired)}",
    ]
    if result.violations:
        lines += ["", "## Violations", ""]
        lines += [f"- {violation}" for violation in result.violations]
    expired = {finding.fingerprint for finding in result.expired}
    if result.active:
        lines += ["", "## Active findings", ""]
        for finding in result.active:
            location = finding.uri or "(no location)"
            if finding.start_line is not None:
                location += f":{finding.start_line}"
            note = " (suppression expired)" if finding.fingerprint in expired else ""
            lines.append(
                f"- **{finding.level}** `{finding.rule_id}` {_escape(location)}: "
                f"{_escape(finding.message)} [{', '.join(finding.tools)}]{note}"
            )
    return "\n".join(lines) + "\n"


def _escape(text: str) -> str:
    """Neutralise Markdown/HTML control characters in untrusted SARIF text."""
    return re.sub(r"([\\`*_\[\]<>|])", r"\\\1", text)
