"""Merge SARIF findings, apply a baseline, and evaluate a CI severity gate.

Pure standard library.  The pipeline is:

1. :func:`merge_findings` de-duplicates findings from any number of logs by
   their content fingerprint.  Duplicates collapse into one entry that lists
   every tool that reported it (sorted, unique).
2. :func:`apply_baseline` matches each merged finding against baseline
   suppressions by fingerprint.  A suppression is ``active`` while its
   ``expires`` date is on or after ``today``; once it is past, it is
   ``expired`` and the finding counts as an active finding again.
3. :func:`evaluate_gate` counts the active findings per level and fails when
   a level exceeds its cap in ``thresholds`` (``None`` means no cap).  An
   expired suppression always fails the gate.

:func:`render_markdown` produces a deterministic summary of a gate result.
Malformed baseline entries and invalid thresholds raise :class:`GateConfigError`.
"""

from __future__ import annotations

import datetime as _dt
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

from .sarif_normalizer_l23_b07 import LEVELS, NormalizedFinding

__all__ = [
    "ACTIVE",
    "EXPIRED",
    "BaselineEntry",
    "GateConfigError",
    "GateResult",
    "MergedFinding",
    "apply_baseline",
    "evaluate_gate",
    "load_baseline",
    "merge_findings",
    "render_markdown",
]

ACTIVE = "active"
EXPIRED = "expired"
_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


class GateConfigError(ValueError):
    """Raised for malformed baseline entries, dates, or thresholds."""


@dataclass(frozen=True)
class MergedFinding:
    """One unique finding after de-duplication across tools.

    ``tools`` is the sorted tuple of tool names that reported it; ``status``
    is ``None`` until :func:`apply_baseline` sets it to ``active`` (no
    suppression, or a suppression that has expired) or ``suppressed``.
    """

    fingerprint: str
    tool: str
    tools: tuple[str, ...]
    rule_id: str
    level: str
    message: str
    locations: tuple[tuple[str, int], ...]
    status: str | None = None
    suppression_reason: str | None = None
    suppression_expires: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "fingerprint": self.fingerprint,
            "tool": self.tool,
            "tools": list(self.tools),
            "rule_id": self.rule_id,
            "level": self.level,
            "message": self.message,
            "locations": [{"uri": uri, "start_line": line} for uri, line in self.locations],
            "status": self.status,
            "suppression_reason": self.suppression_reason,
            "suppression_expires": self.suppression_expires,
        }


@dataclass(frozen=True)
class BaselineEntry:
    """A suppression: ``fingerprint`` is accepted until ``expires`` (ISO date)."""

    fingerprint: str
    expires: str
    reason: str


@dataclass(frozen=True)
class GateResult:
    """Outcome of :func:`evaluate_gate`.

    ``active`` holds findings still counted against the gate (including those
    whose suppression expired), ``suppressed`` the ones covered by a live
    suppression, ``counts`` the active count per level, and ``failures`` the
    human-readable reasons the gate failed (empty when it passed).
    """

    passed: bool
    active: tuple[MergedFinding, ...]
    suppressed: tuple[MergedFinding, ...]
    counts: dict[str, int]
    failures: tuple[str, ...]


def merge_findings(*logs: Iterable[NormalizedFinding]) -> tuple[MergedFinding, ...]:
    """De-duplicate findings from several logs by fingerprint.

    The representative of each fingerprint is the finding with the most severe
    level, then the smallest (tool, rule_id, message), so the result does not
    depend on input order.  Output is sorted by (level rank, rule_id, fingerprint).
    """
    groups: dict[str, list[NormalizedFinding]] = {}
    for log in logs:
        for finding in log:
            if not isinstance(finding, NormalizedFinding):
                raise GateConfigError("findings must be NormalizedFinding instances")
            groups.setdefault(finding.fingerprint, []).append(finding)
    merged: list[MergedFinding] = []
    for fingerprint, members in groups.items():
        best = min(members, key=lambda f: (LEVELS.index(f.level), f.tool, f.rule_id, f.message))
        merged.append(
            MergedFinding(
                fingerprint=fingerprint,
                tool=best.tool,
                tools=tuple(sorted({f.tool for f in members})),
                rule_id=best.rule_id,
                level=best.level,
                message=best.message,
                locations=best.locations,
            )
        )
    return tuple(sorted(merged, key=lambda m: (LEVELS.index(m.level), m.rule_id, m.fingerprint)))


def _parse_date(value: object, field_name: str) -> _dt.date:
    if not isinstance(value, str) or not _DATE_RE.match(value):
        raise GateConfigError(f"{field_name} must be a YYYY-MM-DD date string")
    try:
        return _dt.date.fromisoformat(value)
    except ValueError as exc:
        raise GateConfigError(f"{field_name} is not a valid date: {value!r}") from exc


def load_baseline(raw: object) -> tuple[BaselineEntry, ...]:
    """Validate a list of baseline mappings with ``fingerprint``, ``expires``, ``reason``.

    Raises :class:`GateConfigError` for anything that is not a list of mappings
    with a non-empty fingerprint, a valid ``YYYY-MM-DD`` expiry, and a non-empty reason.
    Duplicate fingerprints are rejected.
    """
    if not isinstance(raw, (list, tuple)):
        raise GateConfigError("baseline must be a list")
    entries: list[BaselineEntry] = []
    seen: set[str] = set()
    for index, item in enumerate(raw):
        where = f"baseline[{index}]"
        if not isinstance(item, Mapping):
            raise GateConfigError(f"{where} must be a mapping")
        fingerprint = item.get("fingerprint")
        if not isinstance(fingerprint, str) or not fingerprint.strip():
            raise GateConfigError(f"{where}.fingerprint must be a non-empty string")
        fingerprint = fingerprint.strip()
        _parse_date(item.get("expires"), f"{where}.expires")
        reason = item.get("reason")
        if not isinstance(reason, str) or not reason.strip():
            raise GateConfigError(f"{where}.reason must be a non-empty string")
        if fingerprint in seen:
            raise GateConfigError(f"{where}.fingerprint is listed twice")
        seen.add(fingerprint)
        entries.append(BaselineEntry(fingerprint, item["expires"], reason.strip()))
    return tuple(entries)


def apply_baseline(
    findings: Iterable[MergedFinding],
    baseline: Iterable[BaselineEntry],
    today: _dt.date,
) -> tuple[MergedFinding, ...]:
    """Return ``findings`` with ``status`` set from the baseline.

    A finding whose fingerprint matches a suppression with ``expires >= today``
    becomes ``suppressed``.  A matching suppression with ``expires < today`` makes
    the finding ``expired``, which keeps it active.  Unmatched findings are ``active``.
    """
    if not isinstance(today, _dt.date):
        raise GateConfigError("today must be a datetime.date")
    by_fp = {entry.fingerprint: entry for entry in baseline}
    result: list[MergedFinding] = []
    for finding in findings:
        entry = by_fp.get(finding.fingerprint)
        if entry is None:
            status = ACTIVE
            reason = expires = None
        else:
            expires = entry.expires
            reason = entry.reason
            live = _dt.date.fromisoformat(entry.expires) >= today
            status = "suppressed" if live else EXPIRED
        result.append(
            MergedFinding(
                **{
                    **finding.__dict__,
                    "status": status,
                    "suppression_reason": reason,
                    "suppression_expires": expires,
                }
            )
        )
    return tuple(result)


def _validate_thresholds(thresholds: Mapping[str, int | None]) -> dict[str, int | None]:
    """Return a checked copy of ``thresholds``; keys must be levels, values ints >= 0 or None."""
    if not isinstance(thresholds, Mapping):
        raise GateConfigError("thresholds must be a mapping")
    checked: dict[str, int | None] = {}
    for level in LEVELS:
        cap = thresholds.get(level)
        if cap is not None and (isinstance(cap, bool) or not isinstance(cap, int) or cap < 0):
            raise GateConfigError(f"threshold for {level!r} must be a non-negative int or None")
        checked[level] = cap
    unknown = sorted(set(thresholds) - set(LEVELS))
    if unknown:
        raise GateConfigError(f"unknown threshold levels: {', '.join(unknown)}")
    return checked


def evaluate_gate(
    findings: Iterable[MergedFinding],
    thresholds: Mapping[str, int | None] | None = None,
) -> GateResult:
    """Split findings into active and suppressed, then check the per-level caps.

    ``thresholds`` maps ``error``/``warning``/``note``/``none`` to the maximum
    number of active findings allowed at that level; ``None`` or a missing key
    means no cap.  The default is zero errors and no other caps.  Findings with
    status ``expired`` or no status (not baseline-checked) count as active.
    The gate fails when any level exceeds its cap or any suppression expired.
    """
    caps = _validate_thresholds(thresholds if thresholds is not None else {"error": 0})
    active: list[MergedFinding] = []
    suppressed: list[MergedFinding] = []
    for finding in findings:
        (suppressed if finding.status == "suppressed" else active).append(finding)
    counts = {level: 0 for level in LEVELS}
    for finding in active:
        counts[finding.level] += 1
    failures: list[str] = []
    for level in LEVELS:
        cap = caps[level]
        if cap is not None and counts[level] > cap:
            failures.append(f"{level}: {counts[level]} active finding(s) exceed cap of {cap}")
    expired = [f for f in active if f.status == EXPIRED]
    if expired:
        failures.append(f"{len(expired)} expired suppression(s) reactivated finding(s)")
    return GateResult(
        passed=not failures,
        active=tuple(active),
        suppressed=tuple(suppressed),
        counts=counts,
        failures=tuple(failures),
    )


def render_markdown(result: GateResult) -> str:
    """Return a deterministic Markdown summary of ``result``.

    The output has a status line, a per-level count table, the failure reasons
    and a table of active findings in their stored order.  Pipes in cell text
    are escaped so the table stays valid.
    """
    if not isinstance(result, GateResult):
        raise TypeError("result must be a GateResult")

    def cell(text: str) -> str:
        return text.replace("|", "\\|").replace("\n", " ")

    lines = [
        "# SARIF gate",
        "",
        f"**Status:** {'PASS' if result.passed else 'FAIL'}",
        "",
        "| Level | Active |",
        "| --- | ---: |",
    ]
    lines.extend(f"| {level} | {result.counts[level]} |" for level in LEVELS)
    lines.extend(["", f"Suppressed: {len(result.suppressed)}", ""])
    if result.failures:
        lines.append("## Failures")
        lines.append("")
        lines.extend(f"- {cell(reason)}" for reason in result.failures)
        lines.append("")
    if result.active:
        lines.extend(
            [
                "## Active findings",
                "",
                "| Level | Rule | Tool | Status | Message |",
                "| --- | --- | --- | --- | --- |",
            ]
        )
        for f in result.active:
            lines.append(
                f"| {f.level} | {cell(f.rule_id)} | {cell(f.tool)} | "
                f"{cell(f.status or '-')} | {cell(f.message)} |"
            )
        lines.append("")
    return "\n".join(lines)
