"""Multi-tool SARIF merge, baseline suppression and CI gate evaluation (stdlib only).

Findings come from :mod:`repo_ready.sarif_normalizer_l23_b07`.  The pipeline is:

1. :func:`merge_findings` collapses findings with the same fingerprint across
   tools into one :class:`MergedFinding`, keeping the most severe level and the
   sorted set of tools that reported it.
2. :func:`parse_suppressions` validates baseline suppressions.  Each one names a
   fingerprint and an ``expires`` date (``YYYY-MM-DD``).
3. :func:`evaluate_gate` splits merged findings into suppressed and active.  A
   suppression whose ``expires`` is before ``today`` no longer applies, so its
   finding is active and the gate fails.  Active findings are then compared
   with per-level caps (``error``/``warning``/``note``).  Fail closed: any gate
   failure sets ``passed`` to ``False``.

:func:`render_markdown` produces a deterministic summary of a gate result.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field, replace
from datetime import date
from typing import Any

from .sarif_normalizer_l23_b07 import LEVEL_RANK, LEVELS, Finding, SarifError

CAPPED_LEVELS = ("error", "warning", "note")
_FINGERPRINT_RE = re.compile(r"^[0-9a-f]{64}$")
_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


@dataclass(frozen=True)
class MergedFinding:
    """A finding after cross-tool deduplication."""

    fingerprint: str
    rule_id: str
    level: str
    message: str
    path: str
    line: int
    tools: tuple[str, ...]


@dataclass(frozen=True)
class Suppression:
    """A baseline suppression valid until ``expires`` (inclusive)."""

    fingerprint: str
    expires: date
    reason: str


@dataclass(frozen=True)
class GateResult:
    """Outcome of :func:`evaluate_gate`.

    ``active`` holds findings that count against the gate (including those whose
    suppression expired), ``suppressed`` holds findings covered by a live
    suppression, and ``expired`` holds the fingerprints of expired suppressions.
    ``level_counts`` counts active findings per level and ``failures`` lists the
    human-readable reasons the gate failed.
    """

    passed: bool
    active: tuple[MergedFinding, ...]
    suppressed: tuple[MergedFinding, ...]
    expired: tuple[str, ...]
    level_counts: dict[str, int]
    failures: tuple[str, ...]
    markdown: str = field(default="", repr=False)


def merge_findings(tool_runs: Iterable[Iterable[Finding]]) -> list[MergedFinding]:
    """Deduplicate findings from several tools by fingerprint.

    The result is sorted by fingerprint.  Each group keeps the most severe level
    (``error`` over ``warning`` over ``note`` over ``none``), the first message,
    path and line in input order, and the sorted tuple of reporting tools.
    Raises ``TypeError`` for non-iterable input and ``ValueError`` for a
    non-:class:`Finding` item.
    """
    groups: dict[str, list[Finding]] = {}
    for run in _iterate(tool_runs, "tool_runs"):
        for finding in _iterate(run, "findings"):
            if not isinstance(finding, Finding):
                raise ValueError("every item must be a Finding")
            groups.setdefault(finding.fingerprint, []).append(finding)

    merged: list[MergedFinding] = []
    for fingerprint in sorted(groups):
        items = groups[fingerprint]
        first = items[0]
        level = min((item.level for item in items), key=LEVEL_RANK.__getitem__)
        merged.append(
            MergedFinding(
                fingerprint=fingerprint,
                rule_id=first.rule_id,
                level=level,
                message=first.message,
                path=first.path,
                line=first.line,
                tools=tuple(sorted({item.tool for item in items})),
            )
        )
    return merged


def parse_suppressions(raw: Any) -> list[Suppression]:
    """Validate a list of suppression mappings.

    Each entry needs a ``fingerprint`` (64 lowercase hex characters) and an
    ``expires`` date string in ``YYYY-MM-DD`` form.  ``reason`` is optional text.
    Raises :class:`SarifError` for any invalid entry and ``TypeError`` when
    ``raw`` is not a list.
    """
    if not isinstance(raw, list):
        raise TypeError("suppressions must be a list")
    suppressions: list[Suppression] = []
    for index, entry in enumerate(raw):
        where = f"suppressions[{index}]"
        if not isinstance(entry, Mapping):
            raise SarifError(f"{where} must be an object")
        fingerprint = entry.get("fingerprint")
        if not isinstance(fingerprint, str) or not _FINGERPRINT_RE.match(fingerprint):
            raise SarifError(f"{where} requires a 64-character lowercase hex 'fingerprint'")
        expires = entry.get("expires")
        if not isinstance(expires, str) or not _DATE_RE.match(expires):
            raise SarifError(f"{where} requires an 'expires' date in YYYY-MM-DD form")
        try:
            expiry = date.fromisoformat(expires)
        except ValueError as exc:
            raise SarifError(f"{where} has an invalid 'expires' date") from exc
        reason = entry.get("reason", "")
        if not isinstance(reason, str):
            raise SarifError(f"{where} 'reason' must be a string")
        suppressions.append(Suppression(fingerprint, expiry, reason.strip()))
    return suppressions


def evaluate_gate(
    tool_runs: Iterable[Iterable[Finding]],
    suppressions: Iterable[Suppression],
    *,
    today: date,
    caps: Mapping[str, int | None] | None = None,
) -> GateResult:
    """Merge, suppress and gate findings.

    ``caps`` maps ``error``/``warning``/``note`` to the maximum number of active
    findings allowed at that level; ``None`` or a missing key means no cap.
    Caps must be non-negative integers.  A suppression applies while
    ``today <= expires``.  The gate fails when any active finding remains from an
    expired suppression or when a level count exceeds its cap.
    """
    if not isinstance(today, date):
        raise TypeError("today must be a date")
    limits = _validate_caps(caps or {})
    live: set[str] = set()
    expired_fps: set[str] = set()
    for suppression in _iterate(suppressions, "suppressions"):
        if not isinstance(suppression, Suppression):
            raise ValueError("every suppression must be a Suppression")
        if suppression.expires >= today:
            live.add(suppression.fingerprint)
        else:
            expired_fps.add(suppression.fingerprint)

    merged = merge_findings(tool_runs)
    active: list[MergedFinding] = []
    suppressed: list[MergedFinding] = []
    for finding in merged:
        if finding.fingerprint in live:
            suppressed.append(finding)
        else:
            active.append(finding)

    # An expired suppression no longer hides its finding, so it counts as active.
    expired = tuple(sorted(fp for fp in expired_fps if fp not in live))
    level_counts = {level: 0 for level in LEVELS}
    for finding in active:
        level_counts[finding.level] += 1

    failures: list[str] = []
    for finding in active:
        if finding.fingerprint in expired_fps:
            failures.append(f"expired suppression for active finding {finding.fingerprint}")
    for level in CAPPED_LEVELS:
        cap = limits.get(level)
        if cap is not None and level_counts[level] > cap:
            failures.append(f"{level_counts[level]} {level} finding(s) exceed cap of {cap}")

    result = GateResult(
        passed=not failures,
        active=tuple(active),
        suppressed=tuple(suppressed),
        expired=expired,
        level_counts=level_counts,
        failures=tuple(failures),
    )
    return replace(result, markdown=render_markdown(result))


def render_markdown(result: GateResult) -> str:
    """Return a deterministic Markdown summary of ``result``."""
    lines = [
        "# SARIF gate summary",
        "",
        f"**Status:** {'PASS' if result.passed else 'FAIL'}",
        "",
        "| Level | Active |",
        "| --- | ---: |",
    ]
    for level in LEVELS:
        lines.append(f"| {level} | {result.level_counts.get(level, 0)} |")
    lines.append("")
    lines.append(f"Suppressed: {len(result.suppressed)}")
    lines.append(f"Expired suppressions: {len(result.expired)}")
    if result.failures:
        lines.extend(["", "## Failures", ""])
        lines.extend(f"- {failure}" for failure in result.failures)
    if result.active:
        lines.extend(["", "## Active findings", ""])
        for finding in result.active:
            location = f"{finding.path}:{finding.line}" if finding.path else "-"
            lines.append(
                f"- [{finding.level}] {finding.rule_id} at {location}: "
                f"{finding.message} (tools: {', '.join(finding.tools)})"
            )
    return "\n".join(lines) + "\n"


def _validate_caps(caps: Mapping[str, Any]) -> dict[str, int | None]:
    if not isinstance(caps, Mapping):
        raise TypeError("caps must be a mapping")
    unknown = set(caps) - set(CAPPED_LEVELS)
    if unknown:
        raise ValueError(f"unknown cap level; expected one of {', '.join(CAPPED_LEVELS)}")
    limits: dict[str, int | None] = {}
    for level, value in caps.items():
        if value is None:
            limits[level] = None
            continue
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValueError(f"cap for {level} must be a non-negative integer or None")
        limits[level] = value
    return limits


def _iterate(values: Any, name: str) -> list[Any]:
    if values is None or isinstance(values, (str, bytes, Mapping)):
        raise TypeError(f"{name} must be an iterable")
    try:
        return list(values)
    except TypeError:
        raise TypeError(f"{name} must be an iterable") from None
