"""Baseline suppression, multi-tool deduplication and CI gate evaluation.

Pure standard library.  Inputs are normalized findings from
:mod:`repo_ready.sarif_normalizer_l23_a07` (or dicts with the same keys) and
baseline suppressions, each with an ``expires`` date in ``YYYY-MM-DD`` form.

- :func:`deduplicate` merges findings reported by several tools for the same
  defect (same rule, uri, line and message) into one record that lists the
  contributing tools.
- :func:`apply_suppressions` marks a finding as suppressed only when a
  suppression matches its fingerprint and has not expired on ``today``.  A
  matching but expired suppression leaves the finding active.
- :func:`evaluate_gate` fails when the number of active findings at each
  level exceeds the configured cap (``error``, ``warning``, ``note``).
- :func:`render_markdown` produces a deterministic Markdown summary.
"""

from __future__ import annotations

import datetime as _dt
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from .sarif_normalizer_l23_a07 import NormalizedFinding, SarifError

__all__ = [
    "GateResult",
    "Suppression",
    "apply_suppressions",
    "deduplicate",
    "evaluate_gate",
    "parse_suppressions",
    "render_markdown",
]

_GATED_LEVELS = ("error", "warning", "note")


@dataclass(frozen=True)
class Suppression:
    """A baseline entry that silences one fingerprint until ``expires``."""

    fingerprint: str
    expires: _dt.date
    reason: str = ""


@dataclass(frozen=True)
class GateResult:
    """Outcome of :func:`evaluate_gate`: ``passed`` plus per-level counts."""

    passed: bool
    counts: dict[str, int]
    caps: dict[str, int]
    failures: tuple[str, ...] = field(default=())


def _to_finding(item: Any) -> NormalizedFinding:
    if isinstance(item, NormalizedFinding):
        return item
    if isinstance(item, Mapping):
        try:
            return NormalizedFinding(
                tool=str(item["tool"]),
                rule_id=str(item["rule_id"]),
                level=str(item["level"]),
                message=str(item["message"]),
                uri=str(item.get("uri", "")),
                line=int(item.get("line", 0)),
                fingerprint=str(item["fingerprint"]),
            )
        except KeyError as exc:
            raise SarifError(f"finding is missing field {exc.args[0]!r}") from exc
    raise SarifError("finding must be a NormalizedFinding or mapping")


def deduplicate(findings: Sequence[Any]) -> tuple[NormalizedFinding, ...]:
    """Collapse findings that describe the same defect across tools.

    Two findings are duplicates when rule id, uri, line, level and message
    agree.  The kept record is the one from the lexicographically smallest
    tool; the fingerprint of that record is kept.  Output is sorted by
    ``(uri, line, rule_id, level, message, tool)``.
    """
    if isinstance(findings, (str, bytes)) or not isinstance(findings, Sequence):
        raise TypeError("findings must be a sequence")
    kept: dict[tuple[str, int, str, str, str], NormalizedFinding] = {}
    for raw in findings:
        item = _to_finding(raw)
        key = (item.uri, item.line, item.rule_id, item.level, item.message)
        current = kept.get(key)
        if current is None or item.tool < current.tool:
            kept[key] = item
    return tuple(
        sorted(kept.values(), key=lambda f: (f.uri, f.line, f.rule_id, f.level, f.message, f.tool))
    )


def parse_suppressions(raw: Sequence[Any]) -> tuple[Suppression, ...]:
    """Validate baseline suppression mappings.

    Each entry needs a non-empty ``fingerprint`` and an ``expires`` value in
    ``YYYY-MM-DD`` form.  ``reason`` is optional text.  Raises
    :class:`SarifError` for any malformed entry.
    """
    if isinstance(raw, (str, bytes)) or not isinstance(raw, Sequence):
        raise SarifError("suppressions must be a list")
    out: list[Suppression] = []
    for index, entry in enumerate(raw):
        where = f"suppressions[{index}]"
        if not isinstance(entry, Mapping):
            raise SarifError(f"{where} must be an object")
        fingerprint = entry.get("fingerprint")
        if not isinstance(fingerprint, str) or not fingerprint.strip():
            raise SarifError(f"{where}.fingerprint must be a non-empty string")
        expires = entry.get("expires")
        if not isinstance(expires, str):
            raise SarifError(f"{where}.expires must be a YYYY-MM-DD string")
        try:
            date = _dt.date.fromisoformat(expires)
        except ValueError as exc:
            raise SarifError(f"{where}.expires must be a YYYY-MM-DD date") from exc
        reason = entry.get("reason", "")
        if not isinstance(reason, str):
            raise SarifError(f"{where}.reason must be a string")
        out.append(Suppression(fingerprint.strip(), date, reason.strip()))
    return tuple(out)


def apply_suppressions(
    findings: Sequence[NormalizedFinding],
    suppressions: Sequence[Suppression],
    today: _dt.date,
) -> tuple[tuple[NormalizedFinding, ...], tuple[NormalizedFinding, ...], tuple[NormalizedFinding, ...]]:
    """Split findings into ``(active, suppressed, expired)``.

    A finding is suppressed when a suppression with the same fingerprint has
    ``expires >= today``.  A finding whose matching suppressions have all
    expired is active and is also listed in ``expired``.  Each list keeps the
    input order.
    """
    if not isinstance(today, _dt.date):
        raise TypeError("today must be a datetime.date")
    live = {s.fingerprint for s in suppressions if s.expires >= today}
    stale = {s.fingerprint for s in suppressions if s.expires < today}
    active: list[NormalizedFinding] = []
    suppressed: list[NormalizedFinding] = []
    expired: list[NormalizedFinding] = []
    for finding in findings:
        if finding.fingerprint in live:
            suppressed.append(finding)
            continue
        active.append(finding)
        if finding.fingerprint in stale:
            expired.append(finding)
    return tuple(active), tuple(suppressed), tuple(expired)


def evaluate_gate(
    active: Sequence[NormalizedFinding],
    caps: Mapping[str, int] | None = None,
) -> GateResult:
    """Fail when active findings at a level exceed its cap.

    ``caps`` maps ``error``/``warning``/``note`` to a non-negative integer
    maximum.  Missing levels default to ``0`` (any such finding fails the
    gate).  Unknown keys or negative/boolean caps raise ``ValueError``.
    """
    caps = dict(caps or {})
    for key, value in caps.items():
        if key not in _GATED_LEVELS:
            raise ValueError(f"unknown cap level: {key!r}")
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValueError(f"cap for {key} must be a non-negative integer")
    full_caps = {level: caps.get(level, 0) for level in _GATED_LEVELS}
    counts = {level: 0 for level in _GATED_LEVELS}
    for finding in active:
        if finding.level in counts:
            counts[finding.level] += 1
    failures = tuple(
        f"{level}: {counts[level]} active finding(s) exceed cap {full_caps[level]}"
        for level in _GATED_LEVELS
        if counts[level] > full_caps[level]
    )
    return GateResult(not failures, counts, full_caps, failures)


def render_markdown(
    result: GateResult,
    active: Sequence[NormalizedFinding],
    suppressed: Sequence[NormalizedFinding] = (),
    expired: Sequence[NormalizedFinding] = (),
) -> str:
    """Return a deterministic Markdown summary of the gate outcome."""
    lines = [
        "# SARIF gate summary",
        "",
        f"Status: {'PASS' if result.passed else 'FAIL'}",
        "",
        "| Level | Active | Cap |",
        "| --- | ---: | ---: |",
    ]
    for level in _GATED_LEVELS:
        lines.append(f"| {level} | {result.counts[level]} | {result.caps[level]} |")
    lines.extend(["", f"Suppressed: {len(suppressed)}", f"Expired suppressions (active): {len(expired)}"])
    if result.failures:
        lines.extend(["", "## Failures", ""])
        lines.extend(f"- {failure}" for failure in result.failures)
    if active:
        lines.extend(["", "## Active findings", ""])
        for f in sorted(active, key=lambda f: (f.uri, f.line, f.rule_id, f.message)):
            location = f"{f.uri}:{f.line}" if f.uri else "-"
            lines.append(f"- [{f.level}] `{f.rule_id}` {location} {f.message}")
    return "\n".join(lines) + "\n"
