"""Multi-tool SARIF merger, baseline suppressor and CI gate evaluator.

Pipeline::

    findings = merge_findings(normalize_sarif(a), normalize_sarif(b))
    triage = apply_baseline(findings, parse_baseline(baseline_json), today=date)
    result = evaluate_gate(triage, GateThresholds(error=0, warning=10))
    print(render_markdown(result))

``merge_findings`` collapses reports that share a fingerprint and start line,
keeping the most severe level and the union of reporting tools.  Baseline
suppressions match by fingerprint; a suppression whose ``expires`` date is in
the past no longer suppresses, and its finding counts against the gate as an
active finding.  Every input is validated and malformed data raises
:class:`~repo_ready.sarif_normalizer_l23_b07.SarifError` (fail closed).
"""

from __future__ import annotations

import datetime as _dt
import json
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any

from .sarif_normalizer_l23_b07 import (
    LEVELS,
    NormalizedFinding,
    SarifError,
    normalize_sarif,
    sort_key,
)

BASELINE_VERSION = 1
GATED_LEVELS = ("error", "warning", "note")


@dataclass(frozen=True)
class Suppression:
    fingerprint: str
    reason: str
    expires: _dt.date | None = None

    def is_expired(self, today: _dt.date) -> bool:
        """A suppression is valid through its ``expires`` date inclusive."""
        return self.expires is not None and today > self.expires


@dataclass(frozen=True)
class TriageResult:
    active: tuple[NormalizedFinding, ...]
    suppressed: tuple[NormalizedFinding, ...]
    expired: tuple[NormalizedFinding, ...]
    stale_suppressions: tuple[Suppression, ...] = ()

    @property
    def failing(self) -> tuple[NormalizedFinding, ...]:
        """Findings that count against the gate: active plus expired."""
        return tuple(sorted(self.active + self.expired, key=sort_key))


@dataclass(frozen=True)
class GateThresholds:
    """Maximum allowed count per level; ``None`` means unlimited."""

    error: int | None = 0
    warning: int | None = None
    note: int | None = None

    def __post_init__(self) -> None:
        for level in GATED_LEVELS:
            value = getattr(self, level)
            if value is None:
                continue
            if not isinstance(value, int) or isinstance(value, bool) or value < 0:
                raise ValueError(f"threshold {level!r} must be a non-negative integer or None")

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any]) -> GateThresholds:
        if not isinstance(data, Mapping):
            raise ValueError("thresholds must be a mapping")
        unknown = sorted(set(data) - set(GATED_LEVELS))
        if unknown:
            raise ValueError(f"unknown threshold levels: {', '.join(unknown)}")
        return cls(**{level: data[level] for level in GATED_LEVELS if level in data})

    def cap(self, level: str) -> int | None:
        return getattr(self, level)


@dataclass(frozen=True)
class GateResult:
    passed: bool
    counts: dict[str, int]
    thresholds: GateThresholds
    violations: tuple[str, ...]
    triage: TriageResult = field(repr=False)


def merge_findings(*groups: Iterable[NormalizedFinding]) -> list[NormalizedFinding]:
    """Deduplicate findings across tools/runs; deterministic output order."""
    merged: dict[tuple[str, int], NormalizedFinding] = {}
    for group in groups:
        for finding in group:
            if not isinstance(finding, NormalizedFinding):
                raise TypeError("merge_findings expects NormalizedFinding items")
            key = finding.dedup_key
            existing = merged.get(key)
            if existing is None:
                merged[key] = finding
                continue
            level = min(existing.level, finding.level, key=LEVELS.index)
            tools = tuple(sorted(set(existing.tools) | set(finding.tools)))
            merged[key] = NormalizedFinding(
                fingerprint=existing.fingerprint,
                rule_id=existing.rule_id,
                level=level,
                message=existing.message,
                path=existing.path,
                start_line=existing.start_line,
                tools=tools,
            )
    return sorted(merged.values(), key=sort_key)


def merge_sarif_logs(*sources: str | bytes | Mapping[str, Any]) -> list[NormalizedFinding]:
    """Parse every SARIF log (failing closed) and merge their findings."""
    return merge_findings(*(normalize_sarif(source) for source in sources))


def parse_baseline(source: str | bytes | Mapping[str, Any]) -> list[Suppression]:
    """Parse a baseline document ``{"version": 1, "suppressions": [...]}``.

    Each suppression needs a 64-char hex ``fingerprint`` and a non-empty
    ``reason``; ``expires`` is an optional ISO ``YYYY-MM-DD`` date.
    """
    if isinstance(source, (str, bytes)):
        try:
            data = json.loads(source)
        except (json.JSONDecodeError, UnicodeDecodeError) as exc:
            raise SarifError(f"baseline is not valid JSON: {exc}") from exc
    else:
        data = source
    if not isinstance(data, Mapping):
        raise SarifError("baseline must be a JSON object")
    if data.get("version") != BASELINE_VERSION:
        raise SarifError(f"unsupported baseline version {data.get('version')!r}")
    entries = data.get("suppressions")
    if not isinstance(entries, list):
        raise SarifError("baseline 'suppressions' must be a list")

    suppressions: list[Suppression] = []
    seen: set[str] = set()
    for index, entry in enumerate(entries):
        where = f"suppressions[{index}]"
        if not isinstance(entry, Mapping):
            raise SarifError(f"{where} must be an object")
        fingerprint = entry.get("fingerprint")
        if not isinstance(fingerprint, str) or not _is_sha256(fingerprint):
            raise SarifError(f"{where}.fingerprint must be a lowercase sha256 hex digest")
        if fingerprint in seen:
            raise SarifError(f"{where}.fingerprint duplicates an earlier suppression")
        seen.add(fingerprint)
        reason = entry.get("reason")
        if not isinstance(reason, str) or not reason.strip():
            raise SarifError(f"{where}.reason must be a non-empty string")
        expires = entry.get("expires")
        expires_date: _dt.date | None = None
        if expires is not None:
            if not isinstance(expires, str):
                raise SarifError(f"{where}.expires must be an ISO date string")
            try:
                expires_date = _dt.date.fromisoformat(expires)
            except ValueError as exc:
                raise SarifError(f"{where}.expires {expires!r} is not a valid YYYY-MM-DD date") from exc
            if len(expires) != 10:
                raise SarifError(f"{where}.expires {expires!r} is not a valid YYYY-MM-DD date")
        suppressions.append(Suppression(fingerprint, reason.strip(), expires_date))
    return sorted(suppressions, key=lambda s: s.fingerprint)


def apply_baseline(
    findings: Iterable[NormalizedFinding],
    suppressions: Iterable[Suppression],
    *,
    today: _dt.date,
) -> TriageResult:
    """Split ``findings`` into active, suppressed and expired-suppression sets."""
    if not isinstance(today, _dt.date):
        raise TypeError("today must be a datetime.date")
    if isinstance(today, _dt.datetime):
        today = today.date()
    by_fingerprint = {s.fingerprint: s for s in suppressions}
    used: set[str] = set()
    active: list[NormalizedFinding] = []
    suppressed: list[NormalizedFinding] = []
    expired: list[NormalizedFinding] = []
    for finding in findings:
        suppression = by_fingerprint.get(finding.fingerprint)
        if suppression is None:
            active.append(finding)
            continue
        used.add(suppression.fingerprint)
        if suppression.is_expired(today):
            expired.append(finding)
        else:
            suppressed.append(finding)
    stale = tuple(s for fp, s in sorted(by_fingerprint.items()) if fp not in used)
    return TriageResult(
        active=tuple(sorted(active, key=sort_key)),
        suppressed=tuple(sorted(suppressed, key=sort_key)),
        expired=tuple(sorted(expired, key=sort_key)),
        stale_suppressions=stale,
    )


def evaluate_gate(triage: TriageResult, thresholds: GateThresholds | None = None) -> GateResult:
    """Compare failing-finding counts per level against ``thresholds``."""
    thresholds = thresholds if thresholds is not None else GateThresholds()
    counts = {level: 0 for level in GATED_LEVELS}
    for finding in triage.failing:
        if finding.level in counts:
            counts[finding.level] += 1
    violations = []
    for level in GATED_LEVELS:
        cap = thresholds.cap(level)
        if cap is not None and counts[level] > cap:
            violations.append(f"{level}: {counts[level]} > {cap}")
    return GateResult(
        passed=not violations,
        counts=counts,
        thresholds=thresholds,
        violations=tuple(violations),
        triage=triage,
    )


def run_gate(
    sarif_sources: Iterable[str | bytes | Mapping[str, Any]],
    *,
    baseline: str | bytes | Mapping[str, Any] | None = None,
    thresholds: GateThresholds | None = None,
    today: _dt.date,
) -> GateResult:
    """Merge logs, apply the baseline and evaluate the gate in one call."""
    findings = merge_sarif_logs(*sarif_sources)
    suppressions = parse_baseline(baseline) if baseline is not None else []
    return evaluate_gate(apply_baseline(findings, suppressions, today=today), thresholds)


def render_markdown(result: GateResult) -> str:
    """Render a deterministic Markdown summary of ``result``."""
    triage = result.triage
    lines = [
        "# SARIF gate: " + ("PASS" if result.passed else "FAIL"),
        "",
        "| Level | Count | Cap |",
        "| --- | ---: | ---: |",
    ]
    for level in GATED_LEVELS:
        cap = result.thresholds.cap(level)
        lines.append(f"| {level} | {result.counts[level]} | {'unlimited' if cap is None else cap} |")
    lines += [
        "",
        f"- Active findings: {len(triage.active)}",
        f"- Expired suppressions: {len(triage.expired)}",
        f"- Suppressed findings: {len(triage.suppressed)}",
        f"- Stale suppressions: {len(triage.stale_suppressions)}",
    ]
    if result.violations:
        lines += ["", "## Violations", ""]
        lines += [f"- {v}" for v in result.violations]
    if triage.failing:
        lines += [
            "",
            "## Failing findings",
            "",
            "| Level | Rule | Location | Tools | Status | Message |",
            "| --- | --- | --- | --- | --- | --- |",
        ]
        expired = set(triage.expired)
        for finding in triage.failing:
            location = finding.path or "-"
            if finding.start_line:
                location += f":{finding.start_line}"
            status = "expired-suppression" if finding in expired else "active"
            lines.append(
                f"| {finding.level} | {_md(finding.rule_id)} | {_md(location)} | "
                f"{_md(', '.join(finding.tools))} | {status} | {_md(finding.message)} |"
            )
    return "\n".join(lines) + "\n"


def _md(text: str) -> str:
    return text.replace("\\", "\\\\").replace("|", "\\|").replace("\n", " ")


def _is_sha256(value: str) -> bool:
    return len(value) == 64 and all(c in "0123456789abcdef" for c in value)
