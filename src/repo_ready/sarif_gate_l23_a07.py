"""Merge SARIF findings, apply baseline suppressions, and evaluate a CI gate.

Findings from several tools are deduplicated by content fingerprint (see
:mod:`repo_ready.sarif_normalizer_l23_a07`); a merged finding keeps the most
severe level, the earliest line and the sorted set of reporting tools.

A baseline is a JSON object ``{"suppressions": [...]}`` whose entries carry a
``fingerprint``, a ``reason`` and an ``expires`` ISO date.  A suppression is
honoured up to and including its expiry date; afterwards the finding counts
as active again and is reported as an expired suppression.  Malformed
baselines raise :class:`BaselineError` so the gate fails closed.

The gate compares active error/warning/note counts against configurable caps
(``None`` means unlimited).  :func:`render_markdown` renders a deterministic
summary suitable for a CI job page or pull-request comment.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import date

from repo_ready.sarif_normalizer_l23_a07 import Finding, finding_sort_key, normalize_sarif

GATED_LEVELS = ("error", "warning", "note")
_SEVERITY_RANK = {"none": 0, "note": 1, "warning": 2, "error": 3}
_FINGERPRINT_RE = re.compile(r"^[0-9a-f]{64}$")


class BaselineError(ValueError):
    """Raised when a baseline document is malformed; callers must fail closed."""


@dataclass(frozen=True)
class Suppression:
    fingerprint: str
    reason: str
    expires: date


@dataclass(frozen=True)
class GatePolicy:
    max_errors: int | None = 0
    max_warnings: int | None = None
    max_notes: int | None = None

    def __post_init__(self) -> None:
        for name in ("max_errors", "max_warnings", "max_notes"):
            cap = getattr(self, name)
            if cap is not None and (isinstance(cap, bool) or not isinstance(cap, int) or cap < 0):
                raise ValueError(f"{name} must be a non-negative integer or None")

    def cap(self, level: str) -> int | None:
        return {"error": self.max_errors, "warning": self.max_warnings, "note": self.max_notes}[
            level
        ]


@dataclass(frozen=True)
class GateResult:
    passed: bool
    policy: GatePolicy
    counts: Mapping[str, int]
    active: tuple[Finding, ...]
    suppressed: tuple[Finding, ...]
    expired: tuple[tuple[Finding, Suppression], ...]
    unused_suppressions: tuple[str, ...]
    violations: tuple[str, ...]


def parse_baseline(data: object) -> dict[str, Suppression]:
    """Validate a baseline document and return suppressions keyed by fingerprint."""
    if not isinstance(data, Mapping):
        raise BaselineError("baseline must be an object")
    entries = data.get("suppressions")
    if not isinstance(entries, list):
        raise BaselineError("baseline.suppressions must be an array")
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
        suppressions[fingerprint] = Suppression(
            fingerprint, reason.strip(), _expiry(entry.get("expires"), f"{where}.expires")
        )
    return suppressions


def _expiry(value: object, where: str) -> date:
    if not isinstance(value, str):
        raise BaselineError(f"{where} must be an ISO date string (YYYY-MM-DD)")
    try:
        return date.fromisoformat(value)
    except ValueError:
        raise BaselineError(f"{where} must be an ISO date string (YYYY-MM-DD)") from None


def deduplicate(findings: Iterable[Finding]) -> list[Finding]:
    """Collapse findings sharing a fingerprint, keeping the most severe level."""
    merged: dict[str, Finding] = {}
    for finding in findings:
        prior = merged.get(finding.fingerprint)
        if prior is None:
            merged[finding.fingerprint] = finding
            continue
        lines = [line for line in (prior.line, finding.line) if line is not None]
        merged[finding.fingerprint] = Finding(
            fingerprint=prior.fingerprint,
            rule_id=prior.rule_id,
            level=max(prior.level, finding.level, key=_SEVERITY_RANK.__getitem__),
            message=prior.message,
            path=prior.path,
            line=min(lines) if lines else None,
            tools=tuple(sorted(set(prior.tools) | set(finding.tools))),
        )
    return sorted(merged.values(), key=finding_sort_key)


def merge_sarif(documents: Iterable[object]) -> list[Finding]:
    """Normalize several SARIF documents and deduplicate their findings."""
    return deduplicate(finding for document in documents for finding in normalize_sarif(document))


def evaluate_gate(
    findings: Iterable[Finding],
    baseline: Mapping[str, Suppression],
    policy: GatePolicy,
    *,
    today: date,
) -> GateResult:
    """Apply ``baseline`` to ``findings`` as of ``today`` and check ``policy`` caps."""
    active: list[Finding] = []
    suppressed: list[Finding] = []
    expired: list[tuple[Finding, Suppression]] = []
    matched: set[str] = set()
    for finding in deduplicate(findings):
        suppression = baseline.get(finding.fingerprint)
        if suppression is None:
            active.append(finding)
            continue
        matched.add(finding.fingerprint)
        if today > suppression.expires:
            active.append(finding)
            expired.append((finding, suppression))
        else:
            suppressed.append(finding)

    counts = {level: sum(1 for f in active if f.level == level) for level in GATED_LEVELS}
    violations = tuple(
        f"{level} findings: {counts[level]} exceeds cap {cap}"
        for level in GATED_LEVELS
        if (cap := policy.cap(level)) is not None and counts[level] > cap
    )
    return GateResult(
        passed=not violations,
        policy=policy,
        counts=counts,
        active=tuple(active),
        suppressed=tuple(suppressed),
        expired=tuple(expired),
        unused_suppressions=tuple(sorted(set(baseline) - matched)),
        violations=violations,
    )


def render_markdown(result: GateResult) -> str:
    """Render a deterministic Markdown summary of ``result``."""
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
        f"Suppressed: {len(result.suppressed)} · "
        f"Expired suppressions: {len(result.expired)} · "
        f"Unused suppressions: {len(result.unused_suppressions)}",
    ]
    if result.violations:
        lines += ["", "### Violations", ""]
        lines += [f"- {violation}" for violation in result.violations]
    if result.active:
        lines += [
            "",
            "### Active findings",
            "",
            "| Level | Rule | Location | Tools | Message | Fingerprint |",
            "| --- | --- | --- | --- | --- | --- |",
        ]
        lines += [
            f"| {f.level} | {_cell(f.rule_id)} | {_cell(_location(f))} | "
            f"{_cell(', '.join(f.tools))} | {_cell(f.message)} | `{f.fingerprint[:12]}` |"
            for f in result.active
        ]
    if result.expired:
        lines += ["", "### Expired suppressions", ""]
        lines += [
            f"- `{f.fingerprint[:12]}` {_cell(f.rule_id)} at {_cell(_location(f))}: "
            f"expired {s.expires.isoformat()} ({_cell(s.reason)})"
            for f, s in result.expired
        ]
    if result.unused_suppressions:
        lines += ["", "### Unused suppressions", ""]
        lines += [f"- `{fingerprint[:12]}`" for fingerprint in result.unused_suppressions]
    return "\n".join(lines) + "\n"


def _location(finding: Finding) -> str:
    if not finding.path:
        return "-"
    return f"{finding.path}:{finding.line}" if finding.line is not None else finding.path


def _cell(text: str) -> str:
    return " ".join(text.split()).replace("|", "\\|")
