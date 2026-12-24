"""Merge SARIF findings, apply baseline suppressions, and evaluate a CI gate.

``deduplicate`` merges findings from several tools that share a content
fingerprint, keeping the most severe level and the union of tool names.
``parse_baseline`` reads suppressions of the form::

    {"suppressions": [{"fingerprint": "<sha256>", "reason": "...", "expires": "YYYY-MM-DD"}]}

``evaluate_gate`` applies them on a given date: a suppression is active
through its ``expires`` day inclusive.  Once expired it no longer hides its
finding, which counts as active again and is listed separately so the
stale entry gets renewed or removed.  Active findings are compared against
per-level caps from :class:`GatePolicy`; ``render_markdown`` produces a
deterministic summary for CI logs or pull-request comments.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field, replace
from datetime import date
from typing import Any

from repo_ready.sarif_normalizer_l23_b07 import Finding, SarifError, sort_key

GATED_LEVELS = ("error", "warning", "note")
_SEVERITY_RANK = {"error": 3, "warning": 2, "note": 1, "none": 0}
_FINGERPRINT_RE = re.compile(r"^[0-9a-f]{64}$")


@dataclass(frozen=True)
class Suppression:
    """A baseline entry hiding one fingerprint until ``expires`` (inclusive)."""

    fingerprint: str
    reason: str
    expires: date


@dataclass(frozen=True)
class GatePolicy:
    """Maximum active findings allowed per level; ``None`` means unlimited."""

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
    active: tuple[Finding, ...]
    suppressed: tuple[Finding, ...]
    expired: tuple[tuple[Finding, Suppression], ...]
    counts: Mapping[str, int]
    violations: tuple[str, ...]
    policy: GatePolicy = field(default_factory=GatePolicy)


def deduplicate(findings: Iterable[Finding]) -> list[Finding]:
    """Merge findings sharing a fingerprint, keeping the most severe level."""
    merged: dict[str, Finding] = {}
    for finding in findings:
        existing = merged.get(finding.fingerprint)
        if existing is None:
            merged[finding.fingerprint] = finding
            continue
        primary = min((existing, finding), key=_merge_preference)
        merged[finding.fingerprint] = replace(
            primary, tools=tuple(sorted(set(existing.tools) | set(finding.tools)))
        )
    return sorted(merged.values(), key=sort_key)


def parse_baseline(data: Mapping[str, Any]) -> list[Suppression]:
    """Validate a baseline mapping and return its suppressions."""
    if not isinstance(data, Mapping) or not isinstance(data.get("suppressions"), list):
        raise SarifError("baseline field 'suppressions' must be a list")
    suppressions = []
    seen = set()
    for index, entry in enumerate(data["suppressions"]):
        where = f"suppressions[{index}]"
        if not isinstance(entry, Mapping):
            raise SarifError(f"{where} must be an object")
        fingerprint = entry.get("fingerprint")
        if not isinstance(fingerprint, str) or not _FINGERPRINT_RE.match(fingerprint):
            raise SarifError(f"{where}.fingerprint must be a SHA-256 hex digest")
        if fingerprint in seen:
            raise SarifError(f"{where}.fingerprint is duplicated")
        seen.add(fingerprint)
        reason = entry.get("reason")
        if not isinstance(reason, str) or not reason.strip():
            raise SarifError(f"{where}.reason is required")
        expires = entry.get("expires")
        try:
            expires_on = date.fromisoformat(expires) if isinstance(expires, str) else None
        except ValueError:
            expires_on = None
        if expires_on is None:
            raise SarifError(f"{where}.expires must be an ISO date (YYYY-MM-DD)")
        suppressions.append(Suppression(fingerprint, reason.strip(), expires_on))
    return suppressions


def evaluate_gate(
    findings: Iterable[Finding],
    suppressions: Iterable[Suppression],
    policy: GatePolicy,
    today: date,
) -> GateResult:
    """Deduplicate ``findings``, apply ``suppressions`` on ``today``, and gate."""
    by_fingerprint = {item.fingerprint: item for item in suppressions}
    active, suppressed, expired = [], [], []
    for finding in deduplicate(findings):
        suppression = by_fingerprint.get(finding.fingerprint)
        if suppression is None:
            active.append(finding)
        elif suppression.expires < today:
            active.append(finding)
            expired.append((finding, suppression))
        else:
            suppressed.append(finding)

    counts = {level: sum(1 for item in active if item.level == level) for level in GATED_LEVELS}
    violations = []
    for level in GATED_LEVELS:
        cap = policy.cap(level)
        if cap is not None and counts[level] > cap:
            violations.append(f"{counts[level]} active {level} finding(s) exceed cap of {cap}")
    return GateResult(
        passed=not violations,
        active=tuple(active),
        suppressed=tuple(suppressed),
        expired=tuple(expired),
        counts=counts,
        violations=tuple(violations),
        policy=policy,
    )


def render_markdown(result: GateResult) -> str:
    """Render a deterministic Markdown summary of a gate result."""
    lines = [
        f"## SARIF gate: {'PASS' if result.passed else 'FAIL'}",
        "",
        "| Level | Active | Cap |",
        "| --- | ---: | ---: |",
    ]
    for level in GATED_LEVELS:
        cap = result.policy.cap(level)
        lines.append(f"| {level} | {result.counts[level]} | {'unlimited' if cap is None else cap} |")
    lines += [
        "",
        f"Suppressed: {len(result.suppressed)}, Expired suppressions: {len(result.expired)}",
    ]
    if result.violations:
        lines += ["", "### Violations", ""]
        lines += [f"- {violation}" for violation in result.violations]
    if result.expired:
        lines += ["", "### Expired suppressions", ""]
        lines += [
            f"- `{finding.rule_id}` {_location(finding)} expired {suppression.expires.isoformat()}"
            f" ({_escape(suppression.reason)})"
            for finding, suppression in result.expired
        ]
    if result.active:
        lines += ["", "### Active findings", "", "| Level | Rule | Location | Tools | Message |"]
        lines.append("| --- | --- | --- | --- | --- |")
        for finding in result.active:
            lines.append(
                f"| {finding.level} | `{finding.rule_id}` | {_location(finding)} |"
                f" {', '.join(finding.tools)} | {_escape(finding.message)} |"
            )
    return "\n".join(lines) + "\n"


def _merge_preference(finding: Finding) -> tuple[int, int]:
    line = finding.start_line if finding.start_line is not None else 0
    return (-_SEVERITY_RANK[finding.level], line)


def _location(finding: Finding) -> str:
    if not finding.path:
        return "(no location)"
    if finding.start_line is None:
        return f"`{finding.path}`"
    return f"`{finding.path}:{finding.start_line}`"


def _escape(text: str) -> str:
    return text.replace("|", "\\|")
