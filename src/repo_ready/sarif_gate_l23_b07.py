"""Merge SARIF findings, apply baseline suppressions and evaluate a CI gate.

Pure standard library, built on :mod:`repo_ready.sarif_normalizer_l23_b07`.

- :func:`merge_findings` de-duplicates findings across tools: findings with the
  same ``(path, line, rule_id, message)`` collapse into one, keeping the most
  severe level and the sorted set of reporting tools.
- :func:`apply_baseline` matches merged findings against baseline entries by
  fingerprint.  A suppression whose ``expires`` date is before ``today`` is
  expired: its finding stays active and is flagged ``expired_suppression``.
  Baseline entries must be mappings with a non-empty ``fingerprint`` and an
  ISO ``expires`` date (``YYYY-MM-DD``); anything else raises
  :class:`BaselineError`.
- :func:`evaluate_gate` fails when the active findings of a level exceed the
  cap configured for that level (``None`` means no cap; caps are non-negative
  integers).
- :func:`render_markdown` renders a deterministic Markdown summary.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field, replace
from datetime import date
from typing import Any

from .sarif_normalizer_l23_b07 import LEVELS, NormalizedFinding

__all__ = [
    "BaselineError",
    "GateConfig",
    "GateResult",
    "MergedFinding",
    "Suppression",
    "apply_baseline",
    "evaluate_gate",
    "merge_findings",
    "parse_baseline",
    "render_markdown",
]

_LEVEL_RANK = {level: index for index, level in enumerate(LEVELS)}


class BaselineError(ValueError):
    """Raised when a baseline entry is malformed."""


@dataclass(frozen=True)
class MergedFinding:
    """A de-duplicated finding reported by one or more tools.

    ``tools`` is the sorted tuple of reporting tools, ``fingerprint`` is the
    fingerprint of the kept (most severe) occurrence, ``suppressed`` is set when
    an active baseline entry covers it and ``expired_suppression`` when a
    baseline entry covers it but has expired.
    """

    rule_id: str
    level: str
    message: str
    path: str
    line: int
    tools: tuple[str, ...]
    fingerprint: str
    suppressed: bool = False
    expired_suppression: bool = False

    @property
    def active(self) -> bool:
        """True when the finding still counts against the gate."""
        return not self.suppressed


@dataclass(frozen=True)
class Suppression:
    """A baseline entry: ``fingerprint`` accepted until ``expires`` (inclusive)."""

    fingerprint: str
    expires: date
    reason: str = ""


@dataclass(frozen=True)
class GateConfig:
    """Maximum number of active findings allowed per level (``None`` = no cap)."""

    max_error: int | None = 0
    max_warning: int | None = None
    max_note: int | None = None

    def __post_init__(self) -> None:
        for name in ("max_error", "max_warning", "max_note"):
            value = getattr(self, name)
            if value is None:
                continue
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{name} must be None or a non-negative integer")

    def cap_for(self, level: str) -> int | None:
        return {"error": self.max_error, "warning": self.max_warning, "note": self.max_note}.get(level)


@dataclass(frozen=True)
class GateResult:
    """Outcome of :func:`evaluate_gate`; ``passed`` is False when any cap is exceeded."""

    passed: bool
    counts: Mapping[str, int] = field(default_factory=dict)
    violations: tuple[str, ...] = ()


def parse_baseline(entries: Iterable[Any], today: date | None = None) -> tuple[Suppression, ...]:
    """Validate raw baseline mappings and return :class:`Suppression` objects.

    ``today`` is unused for validation and kept for call-site symmetry.  Raises
    :class:`BaselineError` for non-mappings, blank fingerprints, dates that are
    not ``YYYY-MM-DD`` and non-string reasons.
    """
    if isinstance(entries, (str, bytes, Mapping)) or not isinstance(entries, Iterable):
        raise BaselineError("baseline must be a list of mappings")
    result: list[Suppression] = []
    for index, entry in enumerate(entries):
        if not isinstance(entry, Mapping):
            raise BaselineError(f"baseline[{index}] must be a mapping")
        fingerprint = entry.get("fingerprint")
        if not isinstance(fingerprint, str) or not fingerprint.strip():
            raise BaselineError(f"baseline[{index}].fingerprint must be a non-empty string")
        raw_expires = entry.get("expires")
        if not isinstance(raw_expires, str):
            raise BaselineError(f"baseline[{index}].expires must be a YYYY-MM-DD string")
        try:
            expires = date.fromisoformat(raw_expires)
        except ValueError as exc:
            raise BaselineError(f"baseline[{index}].expires is not a valid date: {raw_expires!r}") from exc
        if len(raw_expires) != 10:
            raise BaselineError(f"baseline[{index}].expires must be YYYY-MM-DD: {raw_expires!r}")
        reason = entry.get("reason", "")
        if not isinstance(reason, str):
            raise BaselineError(f"baseline[{index}].reason must be a string")
        result.append(Suppression(fingerprint.strip(), expires, reason))
    return tuple(result)


def merge_findings(findings: Iterable[NormalizedFinding]) -> tuple[MergedFinding, ...]:
    """De-duplicate findings across tools, sorted deterministically.

    Occurrences sharing ``(path, line, rule_id, message)`` merge into one
    :class:`MergedFinding`.  The kept level is the most severe one seen and the
    kept fingerprint is that of the first occurrence with that level, in sorted
    order, so input order never changes the result.
    """
    ordered = sorted(
        findings,
        key=lambda f: (f.path, f.line, f.rule_id, _LEVEL_RANK[f.level], f.message, f.tool, f.fingerprint),
    )
    groups: dict[tuple[str, int, str, str], list[NormalizedFinding]] = {}
    for item in ordered:
        groups.setdefault((item.path, item.line, item.rule_id, item.message), []).append(item)
    merged: list[MergedFinding] = []
    for (path, line, rule_id, message), members in groups.items():
        best = members[0]
        merged.append(
            MergedFinding(
                rule_id=rule_id,
                level=best.level,
                message=message,
                path=path,
                line=line,
                tools=tuple(sorted({m.tool for m in members})),
                fingerprint=best.fingerprint,
            )
        )
    return tuple(sorted(merged, key=_sort_key))


def _sort_key(finding: MergedFinding) -> tuple:
    return (finding.path, finding.line, finding.rule_id, _LEVEL_RANK[finding.level], finding.message)


def apply_baseline(
    findings: Iterable[MergedFinding],
    suppressions: Iterable[Suppression],
    today: date,
) -> tuple[MergedFinding, ...]:
    """Mark findings covered by baseline entries as suppressed or expired.

    A suppression is active while ``today <= expires``.  A finding matched only
    by expired suppressions stays active with ``expired_suppression=True``.
    When several entries share a fingerprint, any active one wins.
    """
    if not isinstance(today, date):
        raise TypeError("today must be a datetime.date")
    active_fp: set[str] = set()
    expired_fp: set[str] = set()
    for suppression in suppressions:
        if today <= suppression.expires:
            active_fp.add(suppression.fingerprint)
        else:
            expired_fp.add(suppression.fingerprint)
    result: list[MergedFinding] = []
    for finding in findings:
        if finding.fingerprint in active_fp:
            result.append(replace(finding, suppressed=True, expired_suppression=False))
        elif finding.fingerprint in expired_fp:
            result.append(replace(finding, suppressed=False, expired_suppression=True))
        else:
            result.append(finding)
    return tuple(result)


def evaluate_gate(findings: Iterable[MergedFinding], config: GateConfig) -> GateResult:
    """Count active findings per level and fail when a level exceeds its cap."""
    if not isinstance(config, GateConfig):
        raise TypeError("config must be a GateConfig")
    counts = {level: 0 for level in LEVELS}
    for finding in findings:
        if finding.active:
            counts[finding.level] += 1
    violations: list[str] = []
    for level in LEVELS:
        cap = config.cap_for(level)
        if cap is not None and counts[level] > cap:
            violations.append(f"{level}: {counts[level]} active finding(s) exceed the cap of {cap}")
    return GateResult(passed=not violations, counts=dict(counts), violations=tuple(violations))


def render_markdown(findings: Iterable[MergedFinding], result: GateResult) -> str:
    """Render a deterministic Markdown summary of findings and the gate verdict."""
    items = list(findings)
    verdict = "PASS" if result.passed else "FAIL"
    lines = [
        "# SARIF gate summary",
        "",
        f"**Verdict:** {verdict}",
        "",
        "| Level | Active |",
        "| --- | ---: |",
    ]
    for level in LEVELS:
        lines.append(f"| {level} | {result.counts.get(level, 0)} |")
    if result.violations:
        lines.extend(["", "## Violations", ""])
        lines.extend(f"- {violation}" for violation in result.violations)
    if items:
        lines.extend(["", "## Findings", "", "| Level | Rule | Location | Status | Tools | Message |",
                      "| --- | --- | --- | --- | --- | --- |"])
        for item in sorted(items, key=_sort_key):
            location = f"{item.path}:{item.line}" if item.path else "-"
            if item.suppressed:
                status = "suppressed"
            elif item.expired_suppression:
                status = "expired suppression"
            else:
                status = "active"
            tools = ", ".join(item.tools) or "-"
            lines.append(
                f"| {item.level} | {item.rule_id} | {location} | {status} | {tools} | "
                f"{item.message.replace('|', '\\|')} |"
            )
    return "\n".join(lines) + "\n"
