"""Multi-tool SARIF merger, baseline suppressor and CI gate evaluator.

``evaluate_gate`` parses several SARIF logs, merges findings that share a
content fingerprint, applies a baseline of time-boxed suppressions and checks
the remaining findings against per-level caps.  Everything is deterministic:
the caller supplies ``today`` and all output is sorted.

Suppressions expire at the end of their ``expires`` date.  A finding matched
only by an expired suppression is treated as active (it counts towards the
caps) and the expired suppression itself is a gate violation, so stale
baselines always fail CI until they are renewed or the issue is fixed.
Malformed SARIF or baseline input raises ``SarifError``; nothing fails open.
"""

from __future__ import annotations

import datetime as dt
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, replace
from typing import Any

from .sarif_normalizer_l23_b07 import LEVELS, Finding, SarifError, parse_sarif, sort_key

GATED_LEVELS = ("error", "warning", "note")


@dataclass(frozen=True)
class Suppression:
    """A baseline entry silencing one fingerprint until ``expires`` (inclusive)."""

    fingerprint: str
    reason: str
    expires: dt.date


@dataclass(frozen=True)
class GateConfig:
    """Maximum allowed active findings per level; ``None`` means unlimited."""

    max_errors: int | None = 0
    max_warnings: int | None = None
    max_notes: int | None = None

    def __post_init__(self) -> None:
        for name in ("max_errors", "max_warnings", "max_notes"):
            cap = getattr(self, name)
            if cap is not None and (isinstance(cap, bool) or not isinstance(cap, int) or cap < 0):
                raise ValueError(f"{name} must be a non-negative integer or None")

    def cap(self, level: str) -> int | None:
        return {"error": self.max_errors, "warning": self.max_warnings, "note": self.max_notes}[level]


@dataclass(frozen=True)
class GateResult:
    passed: bool
    active: tuple[Finding, ...]
    suppressed: tuple[Finding, ...]
    expired: tuple[tuple[Finding, Suppression], ...]
    counts: Mapping[str, int]
    violations: tuple[str, ...]


def deduplicate(findings: Iterable[Finding]) -> tuple[Finding, ...]:
    """Merge findings sharing a fingerprint, keeping the most severe level and all tools."""
    merged: dict[str, Finding] = {}
    for finding in findings:
        seen = merged.get(finding.fingerprint)
        if seen is None:
            merged[finding.fingerprint] = finding
            continue
        level = min(seen.level, finding.level, key=LEVELS.index)
        tools = tuple(sorted(set(seen.tools) | set(finding.tools)))
        merged[finding.fingerprint] = replace(seen, level=level, tools=tools)
    return tuple(sorted(merged.values(), key=sort_key))


def load_baseline(data: Mapping[str, Any]) -> tuple[Suppression, ...]:
    """Validate ``{"suppressions": [{"fingerprint", "reason", "expires"}]}``.

    ``expires`` must be an ISO ``YYYY-MM-DD`` date.  Raises ``SarifError`` on
    any malformed entry or duplicate fingerprint.
    """
    if not isinstance(data, Mapping) or not isinstance(data.get("suppressions"), list):
        raise SarifError("baseline must be an object with a 'suppressions' array")
    suppressions: dict[str, Suppression] = {}
    for index, entry in enumerate(data["suppressions"]):
        where = f"suppressions[{index}]"
        if not isinstance(entry, Mapping):
            raise SarifError(f"{where} must be an object")
        values = {}
        for key in ("fingerprint", "reason", "expires"):
            value = entry.get(key)
            if not isinstance(value, str) or not value.strip():
                raise SarifError(f"{where}.{key} must be a non-empty string")
            values[key] = value.strip()
        try:
            expires = dt.date.fromisoformat(values["expires"])
        except ValueError as exc:
            raise SarifError(f"{where}.expires is not an ISO date: {values['expires']!r}") from exc
        if values["fingerprint"] in suppressions:
            raise SarifError(f"{where}.fingerprint is duplicated: {values['fingerprint']}")
        suppressions[values["fingerprint"]] = Suppression(values["fingerprint"], values["reason"], expires)
    return tuple(sorted(suppressions.values(), key=lambda s: s.fingerprint))


def apply_baseline(
    findings: Iterable[Finding], suppressions: Iterable[Suppression], today: dt.date
) -> tuple[tuple[Finding, ...], tuple[Finding, ...], tuple[tuple[Finding, Suppression], ...]]:
    """Split findings into ``(active, suppressed, expired)``.

    Findings matched by an expired suppression appear in both ``active`` and
    ``expired`` (paired with the suppression that lapsed).
    """
    by_fingerprint = {s.fingerprint: s for s in suppressions}
    active, suppressed, expired = [], [], []
    for finding in findings:
        suppression = by_fingerprint.get(finding.fingerprint)
        if suppression is None:
            active.append(finding)
        elif suppression.expires >= today:
            suppressed.append(finding)
        else:
            active.append(finding)
            expired.append((finding, suppression))
    return tuple(active), tuple(suppressed), tuple(expired)


def evaluate_gate(
    logs: Iterable[str | bytes | Mapping[str, Any]],
    *,
    today: dt.date,
    baseline: Mapping[str, Any] | None = None,
    config: GateConfig | None = None,
) -> GateResult:
    """Merge ``logs``, apply ``baseline`` as of ``today`` and enforce ``config`` caps."""
    config = config or GateConfig()
    suppressions = load_baseline(baseline) if baseline is not None else ()
    findings = deduplicate(f for log in logs for f in parse_sarif(log))
    active, suppressed, expired = apply_baseline(findings, suppressions, today)

    counts = {level: sum(1 for f in active if f.level == level) for level in GATED_LEVELS}
    violations = []
    for level in GATED_LEVELS:
        cap = config.cap(level)
        if cap is not None and counts[level] > cap:
            violations.append(f"{counts[level]} active {level} finding(s) exceed cap of {cap}")
    for finding, suppression in expired:
        violations.append(f"suppression for {finding.fingerprint[:12]} expired on {suppression.expires.isoformat()}")

    return GateResult(
        passed=not violations,
        active=active,
        suppressed=suppressed,
        expired=expired,
        counts=counts,
        violations=tuple(violations),
    )


def render_markdown(result: GateResult) -> str:
    """Render a deterministic Markdown summary of ``result``."""
    lines = [
        f"# SARIF gate: {'PASS' if result.passed else 'FAIL'}",
        "",
        "| Level | Active |",
        "| --- | --- |",
    ]
    lines += [f"| {level} | {result.counts.get(level, 0)} |" for level in GATED_LEVELS]
    lines += ["", f"Suppressed: {len(result.suppressed)}", f"Expired suppressions: {len(result.expired)}"]

    if result.violations:
        lines += ["", "## Violations", ""]
        lines += [f"- {violation}" for violation in result.violations]
    if result.active:
        lines += ["", "## Active findings", "", "| Level | Rule | Location | Tools | Message |", "| --- | --- | --- | --- | --- |"]
        for finding in result.active:
            location = f"{finding.uri}:{finding.start_line}" if finding.uri else "-"
            lines.append(
                f"| {finding.level} | {_cell(finding.rule_id)} | {_cell(location)} "
                f"| {_cell(', '.join(finding.tools))} | {_cell(finding.message)} |"
            )
    return "\n".join(lines) + "\n"


def _cell(text: str) -> str:
    return text.replace("|", "\\|")
