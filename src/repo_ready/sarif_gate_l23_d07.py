"""Merge SARIF findings, apply baseline suppressions, and evaluate a CI gate.

Findings from several tools are deduplicated by content fingerprint; merged
duplicates keep the most severe level and list every reporting tool.  A
baseline is a JSON object ``{"suppressions": [{"fingerprint", "reason",
"expires"}]}`` where ``expires`` is an ISO ``YYYY-MM-DD`` date.  A suppression
is valid through its expiry date inclusive; once expired, the finding it
covered counts as active again so the gate cannot be bypassed by a stale
baseline.  Malformed baselines raise :class:`BaselineError`.

The gate compares active finding counts with per-level caps (``None`` means
unlimited) and :func:`render_markdown` produces byte-identical output for
equal inputs.
"""

from __future__ import annotations

import datetime as dt
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, replace

from repo_ready.sarif_normalizer_l23_d07 import NormalizedFinding

GATED_LEVELS = ("error", "warning", "note")
_SEVERITY_RANK = {"error": 3, "warning": 2, "note": 1, "none": 0}
_FINGERPRINT_RE = re.compile(r"^[0-9a-f]{64}$")


class BaselineError(ValueError):
    """Raised when a baseline document is malformed."""


@dataclass(frozen=True)
class Suppression:
    fingerprint: str
    reason: str
    expires: dt.date


@dataclass(frozen=True)
class GateConfig:
    max_error: int | None = 0
    max_warning: int | None = None
    max_note: int | None = None

    def cap(self, level: str) -> int | None:
        return {"error": self.max_error, "warning": self.max_warning, "note": self.max_note}[level]


@dataclass(frozen=True)
class GateResult:
    passed: bool
    counts: dict[str, int]
    violations: tuple[str, ...]
    active: tuple[NormalizedFinding, ...]
    suppressed: tuple[NormalizedFinding, ...]
    expired: tuple[NormalizedFinding, ...]


def merge_findings(*finding_lists: Iterable[NormalizedFinding]) -> list[NormalizedFinding]:
    """Deduplicate findings across tools by fingerprint, sorted deterministically."""
    merged: dict[str, NormalizedFinding] = {}
    for findings in finding_lists:
        for finding in findings:
            existing = merged.get(finding.fingerprint)
            if existing is None:
                merged[finding.fingerprint] = finding
                continue
            level = max(existing.level, finding.level, key=_SEVERITY_RANK.__getitem__)
            tools = tuple(sorted(set(existing.tools) | set(finding.tools)))
            merged[finding.fingerprint] = replace(existing, level=level, tools=tools)
    return sorted(merged.values(), key=_sort_key)


def parse_baseline(data: object) -> list[Suppression]:
    """Validate a decoded baseline document and return its suppressions."""
    if not isinstance(data, Mapping) or not isinstance(data.get("suppressions"), list):
        raise BaselineError("baseline must be an object with a 'suppressions' array")
    suppressions: list[Suppression] = []
    seen: set[str] = set()
    for index, entry in enumerate(data["suppressions"]):
        where = f"suppressions[{index}]"
        if not isinstance(entry, Mapping):
            raise BaselineError(f"{where} must be an object")
        fp = entry.get("fingerprint")
        if not isinstance(fp, str) or not _FINGERPRINT_RE.match(fp):
            raise BaselineError(f"{where}.fingerprint must be a 64-character lowercase hex string")
        if fp in seen:
            raise BaselineError(f"{where}.fingerprint is duplicated")
        seen.add(fp)
        reason = entry.get("reason")
        if not isinstance(reason, str) or not reason.strip():
            raise BaselineError(f"{where}.reason is required")
        expires = entry.get("expires")
        try:
            expiry = dt.date.fromisoformat(expires) if isinstance(expires, str) else None
        except ValueError:
            expiry = None
        if expiry is None:
            raise BaselineError(f"{where}.expires must be an ISO date (YYYY-MM-DD)")
        suppressions.append(Suppression(fp, reason, expiry))
    return suppressions


def apply_baseline(
    findings: Iterable[NormalizedFinding],
    suppressions: Iterable[Suppression],
    today: dt.date,
) -> tuple[list[NormalizedFinding], list[NormalizedFinding], list[NormalizedFinding]]:
    """Split findings into ``(active, suppressed, expired)``.

    ``active`` includes the ``expired`` findings, whose suppression ended
    before ``today``.
    """
    by_fingerprint = {suppression.fingerprint: suppression for suppression in suppressions}
    active: list[NormalizedFinding] = []
    suppressed: list[NormalizedFinding] = []
    expired: list[NormalizedFinding] = []
    for finding in sorted(findings, key=_sort_key):
        suppression = by_fingerprint.get(finding.fingerprint)
        if suppression is None:
            active.append(finding)
        elif suppression.expires < today:
            expired.append(finding)
            active.append(finding)
        else:
            suppressed.append(finding)
    return active, suppressed, expired


def evaluate_gate(
    findings: Iterable[NormalizedFinding],
    suppressions: Iterable[Suppression],
    config: GateConfig,
    today: dt.date,
) -> GateResult:
    """Merge ``findings``, apply ``suppressions`` and check the level caps."""
    for level in GATED_LEVELS:
        cap = config.cap(level)
        if cap is not None and (isinstance(cap, bool) or not isinstance(cap, int) or cap < 0):
            raise ValueError(f"max_{level} must be a non-negative integer or None")

    active, suppressed, expired = apply_baseline(merge_findings(findings), suppressions, today)
    counts = {level: sum(1 for f in active if f.level == level) for level in GATED_LEVELS}
    violations = tuple(
        f"{level}: {counts[level]} > {config.cap(level)}"
        for level in GATED_LEVELS
        if config.cap(level) is not None and counts[level] > config.cap(level)
    )
    return GateResult(
        passed=not violations,
        counts=counts,
        violations=violations,
        active=tuple(active),
        suppressed=tuple(suppressed),
        expired=tuple(expired),
    )


def render_markdown(result: GateResult, config: GateConfig) -> str:
    """Return a deterministic Markdown summary of ``result``."""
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
        f"Suppressed: {len(result.suppressed)}; expired suppressions: {len(result.expired)}",
    ]
    if result.violations:
        lines += ["", "## Violations", ""]
        lines += [f"- {violation}" for violation in result.violations]
    if result.active:
        expired = {finding.fingerprint for finding in result.expired}
        lines += ["", "## Active findings", ""]
        for finding in result.active:
            location = f"{finding.uri}:{finding.start_line}" if finding.uri else "(no location)"
            note = " (suppression expired)" if finding.fingerprint in expired else ""
            message = _escape(" ".join(finding.message.split()))
            lines.append(
                f"- **{finding.level}** `{finding.rule_id}` {_escape(location)} "
                f"[{', '.join(finding.tools)}]: {message}{note}"
            )
    return "\n".join(lines) + "\n"


def _sort_key(finding: NormalizedFinding) -> tuple[int, str, int, str, str]:
    return (
        -_SEVERITY_RANK[finding.level],
        finding.uri,
        finding.start_line,
        finding.rule_id,
        finding.fingerprint,
    )


def _escape(text: str) -> str:
    return text.replace("|", "\\|").replace("`", "\\`")
