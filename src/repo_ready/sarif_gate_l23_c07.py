"""Baseline suppression and CI gate evaluation for normalized SARIF findings.

A suppression names a finding by its content fingerprint and carries an
``expires`` date (``YYYY-MM-DD``).  A suppression is active while
``expires >= today``; once it is past its date it no longer hides the finding,
and the finding counts as active again so the gate fails.

``evaluate_gate`` merges findings across tools, applies suppressions and
compares the active counts per level against optional caps (``error``,
``warning``, ``note``).  A cap of ``None`` means unlimited; a cap of ``0``
means no findings of that level are allowed.  ``render_markdown`` produces a
deterministic summary of the outcome.
"""

from __future__ import annotations

import datetime as _dt
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any

from .sarif_normalizer_l23_c07 import Finding, MergedFinding, merge_findings

GATED_LEVELS = ("error", "warning", "note")
_FINGERPRINT_RE = re.compile(r"^[0-9a-f]{64}$")
_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


class GateConfigError(ValueError):
    """Raised for malformed suppressions, caps or dates."""


@dataclass(frozen=True)
class Suppression:
    """A baseline entry suppressing one fingerprint until ``expires``."""

    fingerprint: str
    expires: _dt.date
    reason: str = ""


@dataclass(frozen=True)
class GateResult:
    """Outcome of :func:`evaluate_gate`."""

    passed: bool
    active: tuple[MergedFinding, ...]
    suppressed: tuple[MergedFinding, ...]
    expired: tuple[MergedFinding, ...]
    counts: Mapping[str, int] = field(default_factory=dict)
    violations: tuple[str, ...] = ()


def parse_date(value: Any) -> _dt.date:
    """Parse a ``YYYY-MM-DD`` string into a date, raising :class:`GateConfigError`."""
    if not isinstance(value, str) or not _DATE_RE.match(value):
        raise GateConfigError("date must be a YYYY-MM-DD string")
    try:
        return _dt.date.fromisoformat(value)
    except ValueError:
        raise GateConfigError("date is not a valid calendar date") from None


def parse_suppressions(raw: Iterable[Mapping[str, Any]]) -> list[Suppression]:
    """Validate baseline suppression entries.

    Each entry needs a ``fingerprint`` (64 lowercase hex characters) and an
    ``expires`` date; ``reason`` is optional text.  Raises
    :class:`GateConfigError` for any malformed entry.
    """
    if isinstance(raw, (str, bytes, Mapping)) or not isinstance(raw, Iterable):
        raise GateConfigError("suppressions must be a list of mappings")
    result: list[Suppression] = []
    for index, entry in enumerate(raw):
        if not isinstance(entry, Mapping):
            raise GateConfigError(f"suppression[{index}] must be a mapping")
        fingerprint = entry.get("fingerprint")
        if not isinstance(fingerprint, str) or not _FINGERPRINT_RE.match(fingerprint):
            raise GateConfigError(f"suppression[{index}].fingerprint is invalid")
        expires = parse_date(entry.get("expires"))
        reason = entry.get("reason", "")
        if not isinstance(reason, str):
            raise GateConfigError(f"suppression[{index}].reason must be a string")
        result.append(Suppression(fingerprint, expires, reason.strip()))
    return result


def _validate_caps(caps: Mapping[str, int | None]) -> dict[str, int | None]:
    if not isinstance(caps, Mapping):
        raise GateConfigError("caps must be a mapping")
    unknown = set(caps) - set(GATED_LEVELS)
    if unknown:
        raise GateConfigError("caps contain an unknown level")
    checked: dict[str, int | None] = {}
    for level in GATED_LEVELS:
        cap = caps.get(level)
        if cap is not None and (isinstance(cap, bool) or not isinstance(cap, int) or cap < 0):
            raise GateConfigError(f"cap for {level!r} must be a non-negative integer or None")
        checked[level] = cap
    return checked


def evaluate_gate(
    findings: Iterable[Finding],
    suppressions: Iterable[Suppression] = (),
    *,
    caps: Mapping[str, int | None] | None = None,
    today: _dt.date,
) -> GateResult:
    """Merge, suppress and gate ``findings``.

    Findings are merged by fingerprint first.  A merged finding is suppressed
    only by an unexpired suppression with the same fingerprint; expired
    suppressions leave it active and are reported in ``expired``.  The gate
    passes when every active count is within its cap.  ``caps`` defaults to
    no limits.  Raises :class:`GateConfigError` for invalid inputs.
    """
    if not isinstance(today, _dt.date) or isinstance(today, _dt.datetime):
        raise GateConfigError("today must be a datetime.date")
    checked_caps = _validate_caps(caps or {})
    active_until: dict[str, _dt.date] = {}
    expired_fps: set[str] = set()
    for suppression in suppressions:
        if not isinstance(suppression, Suppression):
            raise GateConfigError("suppressions must contain Suppression objects")
        if suppression.expires >= today:
            active_until[suppression.fingerprint] = suppression.expires
        else:
            expired_fps.add(suppression.fingerprint)

    active: list[MergedFinding] = []
    suppressed: list[MergedFinding] = []
    expired: list[MergedFinding] = []
    for merged in merge_findings(findings):
        if merged.fingerprint in active_until:
            suppressed.append(merged)
            continue
        if merged.fingerprint in expired_fps:
            expired.append(merged)
        active.append(merged)

    counts = {level: sum(1 for m in active if m.level == level) for level in GATED_LEVELS}
    violations = tuple(
        f"{level}: {counts[level]} active finding(s) exceed cap {cap}"
        for level, cap in checked_caps.items()
        if cap is not None and counts[level] > cap
    )
    return GateResult(
        passed=not violations,
        active=tuple(active),
        suppressed=tuple(suppressed),
        expired=tuple(expired),
        counts=counts,
        violations=violations,
    )


def render_markdown(result: GateResult) -> str:
    """Return a deterministic Markdown summary of ``result``."""
    status = "PASS" if result.passed else "FAIL"
    lines = [
        "# SARIF gate: " + status,
        "",
        "| Level | Active |",
        "| --- | ---: |",
    ]
    for level in GATED_LEVELS:
        lines.append(f"| {level} | {result.counts.get(level, 0)} |")
    lines.append("")
    lines.append(f"Suppressed: {len(result.suppressed)}")
    lines.append(f"Expired suppressions (active): {len(result.expired)}")
    if result.violations:
        lines.append("")
        lines.append("## Violations")
        lines.extend(f"- {violation}" for violation in result.violations)
    if result.active:
        lines.append("")
        lines.append("## Active findings")
        for m in result.active:
            location = f"{m.path}:{m.line}" if m.line is not None else m.path or "-"
            lines.append(
                f"- [{m.level}] {m.rule_id} at {location}: {m.message} "
                f"(tools: {', '.join(m.tools)})"
            )
    return "\n".join(lines) + "\n"
