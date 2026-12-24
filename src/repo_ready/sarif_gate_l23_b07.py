"""Merge SARIF findings across tools, apply a baseline, and gate CI.

Pure standard library.  The pipeline is:

1. :func:`merge_findings` de-duplicates findings from several tools.  Two
   findings are duplicates when they share rule id, message and artifact
   URIs; the most severe copy is kept, ties broken by tool name.
2. :func:`parse_baseline` validates suppression entries.  Each entry has a
   ``fingerprint`` (matching :attr:`Finding.fingerprint`) and an ``expires``
   date in ``YYYY-MM-DD`` form.  A suppression is valid through its expiry
   date inclusive.
3. :func:`triage` splits merged findings into active and suppressed ones.
   A finding matched only by an *expired* suppression is active, so expired
   suppressions fail the gate.
4. :func:`evaluate_gate` compares active counts per level with the caps in
   ``thresholds`` (``None`` means unlimited) and returns a :class:`GateResult`.
5. :func:`render_markdown` produces a deterministic summary.

Invalid suppressions or thresholds raise :class:`GateConfigError`.
"""

from __future__ import annotations

import datetime as _dt
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any

from .sarif_normalizer_l23_b07 import LEVELS, Finding

__all__ = [
    "DEFAULT_THRESHOLDS",
    "GateConfigError",
    "GateResult",
    "Suppression",
    "TriageResult",
    "evaluate_gate",
    "merge_findings",
    "parse_baseline",
    "render_markdown",
    "triage",
]

#: Maximum number of active findings allowed per level.  ``error`` is capped
#: at zero by default; ``warning`` and ``note`` are unlimited.
DEFAULT_THRESHOLDS: dict[str, int | None] = {"error": 0, "warning": None, "note": None}
_RANK = {level: index for index, level in enumerate(LEVELS)}


class GateConfigError(ValueError):
    """Raised for malformed baseline entries or gate thresholds."""


@dataclass(frozen=True)
class Suppression:
    """A baseline entry: ``fingerprint`` is accepted until ``expires``."""

    fingerprint: str
    expires: _dt.date
    reason: str = ""


@dataclass(frozen=True)
class TriageResult:
    """Outcome of :func:`triage`.

    ``active`` holds findings that count toward the gate, including those
    whose suppression expired.  ``suppressed`` holds findings covered by a
    valid suppression.  ``expired`` lists the fingerprints whose suppression
    has expired.
    """

    active: tuple[Finding, ...]
    suppressed: tuple[Finding, ...]
    expired: tuple[str, ...]


@dataclass(frozen=True)
class GateResult:
    """Outcome of :func:`evaluate_gate`: ``passed`` and the per-level breaches."""

    passed: bool
    counts: dict[str, int] = field(default_factory=dict)
    breaches: tuple[str, ...] = ()


def _dedupe_key(finding: Finding) -> tuple[str, str, tuple[str, ...]]:
    return (finding.rule_id, finding.message, finding.uris)


def merge_findings(*groups: Iterable[Finding]) -> tuple[Finding, ...]:
    """Merge findings from several tools into one deterministic tuple.

    Duplicates (same rule id, message and URIs) collapse into one finding,
    keeping the most severe level and then the alphabetically first tool.
    The output is sorted by level severity, rule id, URIs and tool.
    Raises ``TypeError`` for a non-:class:`Finding` item.
    """
    best: dict[tuple[str, str, tuple[str, ...]], Finding] = {}
    for group in groups:
        for finding in group:
            if not isinstance(finding, Finding):
                raise TypeError("findings must be sarif_normalizer_l23_b07.Finding objects")
            key = _dedupe_key(finding)
            current = best.get(key)
            if current is None or (_RANK[finding.level], finding.tool) < (
                _RANK[current.level],
                current.tool,
            ):
                best[key] = finding
    return tuple(
        sorted(
            best.values(),
            key=lambda f: (_RANK[f.level], f.rule_id, f.uris, f.tool, f.fingerprint),
        )
    )


def _parse_date(value: Any, where: str) -> _dt.date:
    if not isinstance(value, str):
        raise GateConfigError(f"{where}.expires must be a YYYY-MM-DD string")
    try:
        return _dt.date.fromisoformat(value)
    except ValueError as exc:
        raise GateConfigError(f"{where}.expires is not a valid YYYY-MM-DD date: {value!r}") from exc


def parse_baseline(entries: Any) -> tuple[Suppression, ...]:
    """Validate baseline entries (a list of mappings) into :class:`Suppression` objects.

    Each entry needs a non-empty string ``fingerprint`` and an ``expires``
    date in ``YYYY-MM-DD`` form; ``reason`` is optional text.  Raises
    :class:`GateConfigError` for any malformed entry or duplicate fingerprint.
    """
    if not isinstance(entries, (list, tuple)):
        raise GateConfigError("baseline must be a list of entries")
    result: list[Suppression] = []
    seen: set[str] = set()
    for index, entry in enumerate(entries):
        where = f"baseline[{index}]"
        if not isinstance(entry, Mapping):
            raise GateConfigError(f"{where} must be a mapping")
        fingerprint = entry.get("fingerprint")
        if not isinstance(fingerprint, str) or not fingerprint.strip():
            raise GateConfigError(f"{where}.fingerprint must be a non-empty string")
        fingerprint = fingerprint.strip()
        if fingerprint in seen:
            raise GateConfigError(f"{where}.fingerprint {fingerprint!r} is listed twice")
        seen.add(fingerprint)
        expires = _parse_date(entry.get("expires"), where)
        reason = entry.get("reason", "")
        if not isinstance(reason, str):
            raise GateConfigError(f"{where}.reason must be a string")
        result.append(Suppression(fingerprint, expires, reason.strip()))
    return tuple(result)


def triage(
    findings: Iterable[Finding], baseline: Iterable[Suppression], today: _dt.date
) -> TriageResult:
    """Split ``findings`` into active, suppressed and expired-suppression groups.

    A finding whose fingerprint has a suppression with ``expires >= today`` is
    suppressed.  If the suppression has ``expires < today`` the finding stays
    active and its fingerprint is listed in ``expired``.
    Raises ``TypeError`` if ``today`` is not a :class:`datetime.date`.
    """
    if not isinstance(today, _dt.date) or isinstance(today, _dt.datetime):
        raise TypeError("today must be a datetime.date")
    suppressions = {s.fingerprint: s for s in baseline}
    active: list[Finding] = []
    suppressed: list[Finding] = []
    expired: set[str] = set()
    for finding in findings:
        sup = suppressions.get(finding.fingerprint)
        if sup is not None and sup.expires >= today:
            suppressed.append(finding)
            continue
        if sup is not None:
            expired.add(sup.fingerprint)
        active.append(finding)
    return TriageResult(tuple(active), tuple(suppressed), tuple(sorted(expired)))


def _validate_thresholds(thresholds: Mapping[str, int | None]) -> None:
    if not isinstance(thresholds, Mapping):
        raise GateConfigError("thresholds must be a mapping")
    for level, cap in thresholds.items():
        if level not in LEVELS:
            raise GateConfigError(f"unknown threshold level {level!r}")
        if cap is None:
            continue
        if not isinstance(cap, int) or isinstance(cap, bool) or cap < 0:
            raise GateConfigError(f"threshold for {level!r} must be a non-negative int or None")


def evaluate_gate(
    active: Iterable[Finding],
    thresholds: Mapping[str, int | None] = DEFAULT_THRESHOLDS,
) -> GateResult:
    """Fail the gate when any level's active count exceeds its cap.

    Levels missing from ``thresholds`` are unlimited.  ``counts`` contains
    every level in :data:`LEVELS` order; ``breaches`` lists the levels over
    their cap, in severity order.
    """
    _validate_thresholds(thresholds)
    counts = {level: 0 for level in LEVELS}
    for finding in active:
        counts[finding.level] += 1
    breaches = tuple(
        level
        for level in LEVELS
        if thresholds.get(level) is not None and counts[level] > thresholds[level]
    )
    return GateResult(passed=not breaches, counts=counts, breaches=breaches)


def _cell(text: str) -> str:
    """Escape a value for a Markdown table cell."""
    return text.replace("|", "\\|").replace("\n", " ")


def render_markdown(result: GateResult, active: Iterable[Finding], expired: Iterable[str] = ()) -> str:
    """Render a deterministic Markdown summary of a gate evaluation.

    The output lists the verdict, per-level counts, expired suppression
    fingerprints and one table row per active finding, sorted by level,
    rule id and fingerprint, so equal inputs always render identically.
    """
    lines = [
        "# SARIF gate",
        "",
        f"Verdict: **{'PASS' if result.passed else 'FAIL'}**",
        "",
        "| Level | Count |",
        "| --- | --- |",
    ]
    for level in LEVELS:
        lines.append(f"| {level} | {result.counts.get(level, 0)} |")
    if result.breaches:
        lines.extend(["", "Breached levels: " + ", ".join(result.breaches)])
    expired_list = sorted(set(expired))
    if expired_list:
        lines.extend(["", "Expired suppressions:", ""])
        lines.extend(f"- `{fp}`" for fp in expired_list)
    rows = sorted(active, key=lambda f: (_RANK[f.level], f.rule_id, f.fingerprint))
    if rows:
        lines.extend(
            [
                "",
                "## Active findings",
                "",
                "| Level | Rule | Location | Message |",
                "| --- | --- | --- | --- |",
            ]
        )
        for f in rows:
            location = _cell(f.uris[0]) if f.uris else "-"
            lines.append(
                f"| {f.level} | {_cell(f.rule_id)} | {location} | {_cell(f.message)} |"
            )
    return "\n".join(lines) + "\n"
