"""Baseline suppression and severity-cap CI gate for normalized SARIF findings.

A baseline lists suppressed finding fingerprints, each with an ``expires``
date (``YYYY-MM-DD``).  A suppression is honoured through its expiry date
inclusive.  After that date the matching finding becomes active again and the
gate fails, whatever the caps say.

Caps are maximum allowed *active* counts per level (``error``, ``warning``,
``note``).  ``None`` means no cap.  The default caps allow no errors and any
number of warnings and notes.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from datetime import date, datetime
from typing import Any

from .sarif_normalizer_l23_a07 import (
    LEVELS,
    NormalizedFinding,
    SarifError,
    merge_findings,
    normalize_sarif,
)

__all__ = [
    "DEFAULT_CAPS",
    "GateError",
    "GateResult",
    "Suppression",
    "evaluate_gate",
    "parse_baseline",
    "render_markdown",
    "triage_sarif",
]


class GateError(ValueError):
    """Raised for malformed baselines, caps or gate inputs."""


DEFAULT_CAPS: dict[str, int | None] = {"error": 0, "warning": None, "note": None}

_FINGERPRINT_RE = re.compile(r"^[0-9a-f]{64}$")
_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


@dataclass(frozen=True)
class Suppression:
    """A baseline entry suppressing one fingerprint until ``expires``."""

    fingerprint: str
    expires: date
    reason: str = ""


@dataclass(frozen=True)
class GateResult:
    """Outcome of evaluating the gate.

    ``active`` holds findings that count against caps: unsuppressed findings
    and findings whose suppression has expired.  ``expired`` lists the expired
    suppressions that matched a finding.  ``reasons`` is empty exactly when
    ``passed`` is true.
    """

    passed: bool
    counts: dict[str, int]
    caps: dict[str, int | None]
    active: tuple[NormalizedFinding, ...]
    suppressed: tuple[NormalizedFinding, ...]
    expired: tuple[Suppression, ...]
    reasons: tuple[str, ...] = field(default_factory=tuple)


def parse_baseline(data: str | bytes | Mapping[str, Any] | Iterable[Any]) -> tuple[Suppression, ...]:
    """Validate a baseline and return its suppressions sorted by fingerprint.

    Accepts JSON text, bytes, a mapping with a ``suppressions`` array, or the
    array itself.  Each entry needs a lowercase 64-hex ``fingerprint`` and an
    ``expires`` date in ``YYYY-MM-DD`` form; ``reason`` is optional text.
    Duplicate fingerprints are rejected.  Raises :class:`GateError`.
    """
    if isinstance(data, (bytes, bytearray)):
        try:
            data = bytes(data).decode("utf-8")
        except UnicodeDecodeError as exc:
            raise GateError("baseline is not valid UTF-8") from exc
    if isinstance(data, str):
        try:
            data = json.loads(data)
        except json.JSONDecodeError as exc:
            raise GateError(f"baseline is not valid JSON: {exc.msg}") from exc
    if isinstance(data, Mapping):
        entries = data.get("suppressions")
        if not isinstance(entries, list):
            raise GateError("baseline mapping must contain a 'suppressions' array")
    elif isinstance(data, list):
        entries = data
    else:
        raise GateError("baseline must be JSON text, bytes, a mapping or an array")

    suppressions: dict[str, Suppression] = {}
    for index, entry in enumerate(entries):
        where = f"suppressions[{index}]"
        if not isinstance(entry, Mapping):
            raise GateError(f"{where} must be an object")
        fingerprint = entry.get("fingerprint")
        if not isinstance(fingerprint, str) or not _FINGERPRINT_RE.match(fingerprint):
            raise GateError(f"{where}.fingerprint must be 64 lowercase hex characters")
        expires = _parse_date(entry.get("expires"), f"{where}.expires")
        reason = entry.get("reason", "")
        if not isinstance(reason, str):
            raise GateError(f"{where}.reason must be a string")
        if fingerprint in suppressions:
            raise GateError(f"{where}.fingerprint duplicates an earlier suppression")
        suppressions[fingerprint] = Suppression(fingerprint, expires, reason.strip())
    return tuple(suppressions[key] for key in sorted(suppressions))


def evaluate_gate(
    findings: Iterable[NormalizedFinding],
    suppressions: Iterable[Suppression] = (),
    *,
    today: date,
    caps: Mapping[str, int | None] | None = None,
) -> GateResult:
    """Merge ``findings``, apply ``suppressions`` as of ``today`` and check caps.

    The gate fails when any level's active count exceeds its cap, or when an
    expired suppression matches a finding.  Raises :class:`GateError` for a
    non-date ``today``, invalid caps, or malformed inputs.
    """
    if not isinstance(today, date) or isinstance(today, datetime):
        raise GateError("today must be a datetime.date")
    resolved_caps = _resolve_caps(caps)
    by_fingerprint: dict[str, Suppression] = {}
    for suppression in suppressions:
        if not isinstance(suppression, Suppression):
            raise GateError("suppressions must be Suppression items")
        if suppression.fingerprint in by_fingerprint:
            raise GateError("duplicate suppression fingerprint")
        by_fingerprint[suppression.fingerprint] = suppression
    merged = merge_findings(findings)

    active: list[NormalizedFinding] = []
    suppressed: list[NormalizedFinding] = []
    expired: dict[str, Suppression] = {}
    for finding in merged:
        suppression = by_fingerprint.get(finding.fingerprint)
        if suppression is None:
            active.append(finding)
        elif today <= suppression.expires:
            suppressed.append(finding)
        else:
            active.append(finding)
            expired[suppression.fingerprint] = suppression

    counts = {level: sum(1 for f in active if f.level == level) for level in LEVELS}
    reasons: list[str] = []
    for level in LEVELS:
        cap = resolved_caps[level]
        if cap is not None and counts[level] > cap:
            reasons.append(f"{level}: {counts[level]} active findings exceed cap {cap}")
    for fingerprint in sorted(expired):
        suppression = expired[fingerprint]
        reasons.append(
            f"expired suppression {fingerprint[:12]} expired {suppression.expires.isoformat()}"
        )
    return GateResult(
        passed=not reasons,
        counts=counts,
        caps=resolved_caps,
        active=tuple(active),
        suppressed=tuple(suppressed),
        expired=tuple(expired[key] for key in sorted(expired)),
        reasons=tuple(reasons),
    )


def triage_sarif(
    sarif_sources: Iterable[str | bytes | Mapping[str, Any]],
    baseline: str | bytes | Mapping[str, Any] | Iterable[Any] | None = None,
    *,
    today: date,
    caps: Mapping[str, int | None] | None = None,
) -> GateResult:
    """Normalize several SARIF logs, merge them and evaluate the gate."""
    findings: list[NormalizedFinding] = []
    for source in sarif_sources:
        findings.extend(normalize_sarif(source))
    suppressions = parse_baseline(baseline) if baseline is not None else ()
    return evaluate_gate(findings, suppressions, today=today, caps=caps)


def render_markdown(result: GateResult) -> str:
    """Render ``result`` as a deterministic Markdown summary."""
    if not isinstance(result, GateResult):
        raise GateError("render_markdown expects a GateResult")
    status = "PASS" if result.passed else "FAIL"
    lines = [f"# SARIF gate: {status}", "", "## Counts", "", "| Level | Active | Cap |", "| --- | --- | --- |"]
    for level in LEVELS:
        cap = result.caps[level]
        lines.append(f"| {level} | {result.counts[level]} | {'none' if cap is None else cap} |")
    lines += ["", f"Suppressed: {len(result.suppressed)}", "", "## Active findings", ""]
    if result.active:
        for finding in result.active:
            location = finding.path or "-"
            if finding.path and finding.line:
                location = f"{finding.path}:{finding.line}"
            lines.append(
                f"- **{finding.level}** `{finding.rule_id}` {location} — {finding.message}"
            )
    else:
        lines.append("None.")
    lines += ["", "## Expired suppressions", ""]
    if result.expired:
        for suppression in result.expired:
            lines.append(
                f"- `{suppression.fingerprint[:12]}` expired {suppression.expires.isoformat()}"
            )
    else:
        lines.append("None.")
    lines += ["", "## Reasons", ""]
    if result.reasons:
        lines += [f"- {reason}" for reason in result.reasons]
    else:
        lines.append("None.")
    return "\n".join(lines) + "\n"


def _parse_date(value: Any, where: str) -> date:
    if not isinstance(value, str) or not _DATE_RE.match(value):
        raise GateError(f"{where} must be a YYYY-MM-DD date string")
    try:
        return date.fromisoformat(value)
    except ValueError as exc:
        raise GateError(f"{where} is not a valid calendar date") from exc


def _resolve_caps(caps: Mapping[str, int | None] | None) -> dict[str, int | None]:
    resolved: dict[str, int | None] = dict(DEFAULT_CAPS)
    if caps is None:
        return resolved
    if not isinstance(caps, Mapping):
        raise GateError("caps must be a mapping")
    unknown = set(caps) - set(LEVELS)
    if unknown:
        raise GateError("caps contains an unknown level")
    for level, value in caps.items():
        if value is not None and (isinstance(value, bool) or not isinstance(value, int) or value < 0):
            raise GateError(f"cap for {level} must be a non-negative integer or None")
        resolved[level] = value
    return resolved
