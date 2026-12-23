"""Baseline suppression, severity-cap CI gating and Markdown summaries.

Findings (from :mod:`repo_ready.sarif_normalizer_l23_b07`) are first merged
across tools by content fingerprint.  Each merged finding is then matched
against the baseline: a suppression applies only while it has not expired.
A suppression is valid through its ``expires`` date (inclusive); once the
evaluation date is after that, the matching finding is *active* again and the
suppression is reported as expired, so the gate fails on it.

The gate fails when the number of active findings at any level exceeds that
level's cap.  ``caps`` maps ``error``/``warning``/``note`` to a non-negative
integer or ``None`` (unlimited); missing levels default to unlimited except
``error``, which defaults to ``0``.
"""

from __future__ import annotations

import datetime as _dt
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any

from .sarif_normalizer_l23_b07 import Finding, merge_findings

GATED_LEVELS = ("error", "warning", "note")
DEFAULT_CAPS: dict[str, int | None] = {"error": 0, "warning": None, "note": None}
_FINGERPRINT_RE = re.compile(r"^[0-9a-f]{64}$")


@dataclass(frozen=True)
class Suppression:
    """A baseline entry suppressing one finding fingerprint until ``expires``."""

    fingerprint: str
    expires: _dt.date
    reason: str = ""


@dataclass(frozen=True)
class GateResult:
    """Outcome of :func:`evaluate_gate`.

    ``active`` holds findings that count against the gate (unsuppressed, or
    suppressed by an expired entry), ``suppressed`` the findings covered by a
    live suppression, and ``expired`` the suppressions past their expiry.
    ``level_counts`` counts active findings per gated level.
    """

    passed: bool
    active: tuple[Finding, ...]
    suppressed: tuple[Finding, ...]
    expired: tuple[Suppression, ...]
    level_counts: dict[str, int]
    failures: tuple[str, ...] = field(default=())


def parse_suppressions(entries: Iterable[Mapping[str, Any]]) -> list[Suppression]:
    """Validate baseline entries and return them as :class:`Suppression` objects.

    Each entry needs a 64-character lowercase hex ``fingerprint`` and an
    ``expires`` date in ``YYYY-MM-DD`` form; ``reason`` is optional text.
    Raises ``TypeError`` for non-mapping entries and ``ValueError`` for
    malformed fields.
    """
    result: list[Suppression] = []
    for index, entry in enumerate(entries):
        if not isinstance(entry, Mapping):
            raise TypeError(f"suppression[{index}] must be a mapping")
        fp = entry.get("fingerprint")
        if not isinstance(fp, str) or not _FINGERPRINT_RE.match(fp):
            raise ValueError(f"suppression[{index}].fingerprint must be 64 lowercase hex chars")
        expires = entry.get("expires")
        if not isinstance(expires, str) or not re.fullmatch(r"\d{4}-\d{2}-\d{2}", expires):
            raise ValueError(f"suppression[{index}].expires must be a YYYY-MM-DD date")
        try:
            date = _dt.date.fromisoformat(expires)
        except ValueError as exc:
            raise ValueError(f"suppression[{index}].expires is not a valid date") from exc
        reason = entry.get("reason", "")
        if not isinstance(reason, str):
            raise ValueError(f"suppression[{index}].reason must be a string")
        result.append(Suppression(fingerprint=fp, expires=date, reason=reason.strip()))
    return result


def normalize_caps(caps: Mapping[str, int | None] | None) -> dict[str, int | None]:
    """Return complete caps for every gated level, validating the given values."""
    merged: dict[str, int | None] = dict(DEFAULT_CAPS)
    if caps is None:
        return merged
    if not isinstance(caps, Mapping):
        raise TypeError("caps must be a mapping")
    for level, value in caps.items():
        if level not in GATED_LEVELS:
            raise ValueError(f"unknown severity level in caps: {level!r}")
        if value is not None and (isinstance(value, bool) or not isinstance(value, int) or value < 0):
            raise ValueError(f"cap for {level} must be a non-negative integer or None")
        merged[level] = value
    return merged


def evaluate_gate(
    findings: Iterable[Finding],
    suppressions: Iterable[Suppression] = (),
    *,
    caps: Mapping[str, int | None] | None = None,
    today: _dt.date,
) -> GateResult:
    """Merge, suppress and gate ``findings`` as of ``today``.

    Raises ``TypeError`` if ``today`` is not a ``datetime.date``.
    """
    if not isinstance(today, _dt.date) or isinstance(today, _dt.datetime):
        raise TypeError("today must be a datetime.date")
    limits = normalize_caps(caps)

    live: dict[str, Suppression] = {}
    expired: dict[str, Suppression] = {}
    for sup in suppressions:
        if not isinstance(sup, Suppression):
            raise TypeError("suppressions must be Suppression instances")
        if sup.expires < today:
            expired[sup.fingerprint] = sup
        else:
            live[sup.fingerprint] = sup

    merged = merge_findings(findings)
    active: list[Finding] = []
    suppressed: list[Finding] = []
    for finding in merged:
        if finding.fingerprint in live:
            suppressed.append(finding)
        else:
            active.append(finding)

    # Every past-expiry suppression is reported; one that still matches a
    # finding fails the gate, because that finding is active again.
    all_expired = tuple(sorted(expired.values(), key=lambda s: s.fingerprint))
    matched_expired = tuple(
        sup for sup in all_expired if any(f.fingerprint == sup.fingerprint for f in merged)
    )

    counts = {level: 0 for level in GATED_LEVELS}
    for finding in active:
        counts[finding.level] = counts.get(finding.level, 0) + 1

    failures: list[str] = []
    for level in GATED_LEVELS:
        cap = limits[level]
        if cap is not None and counts[level] > cap:
            failures.append(f"{level}: {counts[level]} active findings exceed cap {cap}")
    for sup in matched_expired:
        fp = sup.fingerprint
        failures.append(f"expired suppression for fingerprint {fp}")

    return GateResult(
        passed=not failures,
        active=tuple(active),
        suppressed=tuple(suppressed),
        expired=all_expired,
        level_counts=counts,
        failures=tuple(failures),
    )


def render_markdown(result: GateResult) -> str:
    """Render a deterministic Markdown summary of a :class:`GateResult`."""
    status = "PASS" if result.passed else "FAIL"
    lines = [
        "# SARIF gate summary",
        "",
        f"**Status:** {status}",
        "",
        "| Level | Active |",
        "| --- | ---: |",
    ]
    for level in GATED_LEVELS:
        lines.append(f"| {level} | {result.level_counts.get(level, 0)} |")
    lines += [
        "",
        f"Suppressed: {len(result.suppressed)}",
        f"Expired suppressions: {len(result.expired)}",
    ]
    if result.failures:
        lines += ["", "## Failures", ""]
        lines += [f"- {failure}" for failure in result.failures]
    if result.active:
        lines += ["", "## Active findings", ""]
        for f in result.active:
            location = f"{f.path}:{f.line}" if f.path else "(no location)"
            lines.append(
                f"- [{f.level}] {f.rule_id} at {location}: {f.message}"
                f" (tools: {', '.join(f.tools)})"
            )
    return "\n".join(lines) + "\n"
