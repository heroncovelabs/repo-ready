"""Merge SARIF findings, apply a baseline and evaluate a CI gate.

Pure standard library.  The pipeline is:

1. :func:`merge_findings` joins findings from several tools.  Findings that
   describe the same defect (same rule id, path, line and message) collapse
   into one :class:`MergedFinding`; its level is the most severe seen and its
   ``tools`` lists every reporting tool, sorted.
2. :func:`load_baseline` validates suppression entries.  Each entry needs a
   non-empty ``fingerprint`` and an ``expires`` date in ``YYYY-MM-DD`` form.
   An entry is active while ``today <= expires``.
3. :func:`evaluate_gate` splits merged findings into suppressed and active.
   A finding matched only by an *expired* suppression is active and is a
   violation on its own.  Remaining active findings are counted per level and
   compared with ``caps`` (maximum allowed count per level, ``None`` means
   unlimited).  The gate passes only when there are no violations.

:func:`render_markdown` produces a deterministic summary of a
:class:`GateResult`.  Dates are injected, so results never depend on the clock.
"""

from __future__ import annotations

import datetime as _dt
from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass, field
from typing import Any

from .sarif_normalizer_l23_d07 import LEVELS, Finding

__all__ = [
    "DEFAULT_CAPS",
    "GateError",
    "GateResult",
    "MergedFinding",
    "Suppression",
    "evaluate_gate",
    "load_baseline",
    "merge_findings",
    "render_markdown",
]

DEFAULT_CAPS: dict[str, int | None] = {"error": 0, "warning": None, "note": None}
_SEVERITY_RANK = {level: rank for rank, level in enumerate(LEVELS)}


class GateError(ValueError):
    """Raised for malformed baseline entries or gate configuration."""


@dataclass(frozen=True)
class MergedFinding:
    """One defect reported by one or more tools."""

    rule_id: str
    level: str
    message: str
    path: str
    line: int
    tools: tuple[str, ...]
    fingerprints: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["tools"] = list(self.tools)
        data["fingerprints"] = list(self.fingerprints)
        return data


@dataclass(frozen=True)
class Suppression:
    """A baseline entry suppressing one fingerprint until ``expires``."""

    fingerprint: str
    expires: _dt.date
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "fingerprint": self.fingerprint,
            "expires": self.expires.isoformat(),
            "reason": self.reason,
        }


@dataclass(frozen=True)
class GateResult:
    """Outcome of :func:`evaluate_gate`."""

    passed: bool
    active: tuple[MergedFinding, ...]
    suppressed: tuple[MergedFinding, ...]
    expired: tuple[MergedFinding, ...]
    counts: dict[str, int] = field(default_factory=dict)
    violations: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "active": [f.to_dict() for f in self.active],
            "suppressed": [f.to_dict() for f in self.suppressed],
            "expired": [f.to_dict() for f in self.expired],
            "counts": dict(self.counts),
            "violations": list(self.violations),
        }


def _sort_key(finding: MergedFinding) -> tuple[str, str, int, str, str]:
    return (finding.path, finding.rule_id, finding.line, finding.message, finding.level)


def merge_findings(findings: Iterable[Finding]) -> tuple[MergedFinding, ...]:
    """Collapse findings describing the same defect across tools.

    Two findings are the same defect when rule id, path, line and message
    match.  Output is sorted by path, rule id, line, message and level.
    Raises :class:`GateError` for non-:class:`Finding` items.
    """
    groups: dict[tuple[str, str, int, str], dict[str, Any]] = {}
    for item in findings:
        if not isinstance(item, Finding):
            raise GateError("merge_findings expects Finding objects")
        key = (item.rule_id, item.path, item.line, item.message)
        group = groups.setdefault(
            key, {"level": item.level, "tools": set(), "fingerprints": set()}
        )
        if _SEVERITY_RANK[item.level] < _SEVERITY_RANK[group["level"]]:
            group["level"] = item.level
        group["tools"].add(item.tool)
        group["fingerprints"].add(item.fingerprint)
    merged = [
        MergedFinding(
            rule_id=rule_id,
            level=group["level"],
            message=message,
            path=path,
            line=line,
            tools=tuple(sorted(group["tools"])),
            fingerprints=tuple(sorted(group["fingerprints"])),
        )
        for (rule_id, path, line, message), group in groups.items()
    ]
    return tuple(sorted(merged, key=_sort_key))


def _parse_date(value: Any, where: str) -> _dt.date:
    if not isinstance(value, str):
        raise GateError(f"{where} must be a YYYY-MM-DD string")
    try:
        parsed = _dt.date.fromisoformat(value)
    except ValueError as exc:
        raise GateError(f"{where} must be a valid YYYY-MM-DD date") from exc
    if parsed.isoformat() != value:
        raise GateError(f"{where} must be a valid YYYY-MM-DD date")
    return parsed


def load_baseline(entries: Iterable[Mapping[str, Any]] | None) -> tuple[Suppression, ...]:
    """Validate baseline entries and return them sorted by fingerprint.

    Each entry is a mapping with a non-empty ``fingerprint`` string, an
    ``expires`` date string (``YYYY-MM-DD``) and an optional string ``reason``.
    ``None`` means no baseline.  Raises :class:`GateError` on any malformed
    entry or duplicate fingerprint.
    """
    if entries is None:
        return ()
    if isinstance(entries, (str, bytes, Mapping)):
        raise GateError("baseline must be a list of entries")
    suppressions: list[Suppression] = []
    seen: set[str] = set()
    for index, entry in enumerate(entries):
        where = f"baseline[{index}]"
        if not isinstance(entry, Mapping):
            raise GateError(f"{where} must be a mapping")
        fingerprint = entry.get("fingerprint")
        if not isinstance(fingerprint, str) or not fingerprint.strip():
            raise GateError(f"{where}.fingerprint must be a non-empty string")
        fingerprint = fingerprint.strip()
        if fingerprint in seen:
            raise GateError(f"{where}.fingerprint {fingerprint!r} is listed twice")
        seen.add(fingerprint)
        expires = _parse_date(entry.get("expires"), f"{where}.expires")
        reason = entry.get("reason", "")
        if not isinstance(reason, str):
            raise GateError(f"{where}.reason must be a string")
        suppressions.append(Suppression(fingerprint, expires, reason.strip()))
    return tuple(sorted(suppressions, key=lambda s: s.fingerprint))


def _validate_caps(caps: Mapping[str, int | None] | None) -> dict[str, int | None]:
    merged = dict(DEFAULT_CAPS)
    if caps is None:
        return merged
    if not isinstance(caps, Mapping):
        raise GateError("caps must be a mapping")
    for level, cap in caps.items():
        if level not in _SEVERITY_RANK:
            raise GateError(f"unknown level {level!r} in caps")
        if cap is not None and (isinstance(cap, bool) or not isinstance(cap, int) or cap < 0):
            raise GateError(f"cap for {level!r} must be None or a non-negative integer")
        merged[level] = cap
    return merged


def evaluate_gate(
    findings: Iterable[Finding],
    baseline: Iterable[Suppression] | None = None,
    *,
    today: _dt.date,
    caps: Mapping[str, int | None] | None = None,
) -> GateResult:
    """Merge, suppress and gate ``findings``.

    ``today`` is required and must be a :class:`datetime.date`.  A finding is
    suppressed when one of its fingerprints matches an unexpired suppression
    (``expires >= today``).  A finding matched only by expired suppressions is
    active and recorded as a violation.  Active findings are counted per level
    and each count above its cap adds a violation.  Default caps allow zero
    errors and unlimited warnings and notes.
    """
    if not isinstance(today, _dt.date) or isinstance(today, _dt.datetime):
        raise GateError("today must be a datetime.date")
    cap_map = _validate_caps(caps)
    suppressions: dict[str, Suppression] = {}
    for item in baseline or ():
        if not isinstance(item, Suppression):
            raise GateError("baseline entries must be Suppression objects")
        suppressions[item.fingerprint] = item

    merged = merge_findings(findings)
    active: list[MergedFinding] = []
    suppressed: list[MergedFinding] = []
    expired: list[MergedFinding] = []
    violations: list[str] = []
    for finding in merged:
        matches = [suppressions[fp] for fp in finding.fingerprints if fp in suppressions]
        live = [s for s in matches if s.expires >= today]
        if live:
            suppressed.append(finding)
        elif matches:
            expired.append(finding)
            active.append(finding)
            violations.append(
                f"expired suppression for {finding.rule_id} at {finding.path}:{finding.line}"
            )
        else:
            active.append(finding)

    counts = {level: 0 for level in LEVELS}
    for finding in active:
        counts[finding.level] += 1
    for level in LEVELS:
        cap = cap_map[level]
        if cap is not None and counts[level] > cap:
            violations.append(f"{level} count {counts[level]} exceeds cap {cap}")

    return GateResult(
        passed=not violations,
        active=tuple(active),
        suppressed=tuple(suppressed),
        expired=tuple(expired),
        counts=counts,
        violations=tuple(violations),
    )


def render_markdown(result: GateResult) -> str:
    """Render ``result`` as a deterministic Markdown summary."""
    if not isinstance(result, GateResult):
        raise GateError("render_markdown expects a GateResult")
    status = "PASS" if result.passed else "FAIL"
    lines = [
        "# SARIF gate summary",
        "",
        f"**Status:** {status}",
        "",
        "| Level | Active |",
        "| --- | ---: |",
    ]
    for level in LEVELS:
        lines.append(f"| {level} | {result.counts.get(level, 0)} |")
    lines.extend(
        [
            "",
            f"Suppressed: {len(result.suppressed)}",
            f"Expired suppressions: {len(result.expired)}",
        ]
    )
    if result.active:
        lines.extend(["", "## Active findings", ""])
        for finding in result.active:
            location = f"{finding.path}:{finding.line}" if finding.path else "(no location)"
            lines.append(
                f"- [{finding.level}] {finding.rule_id} at {location}: {finding.message}"
            )
    if result.violations:
        lines.extend(["", "## Violations", ""])
        lines.extend(f"- {violation}" for violation in result.violations)
    return "\n".join(lines) + "\n"
