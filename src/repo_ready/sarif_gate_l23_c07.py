"""Multi-tool SARIF merger, baseline suppressor and CI gate evaluator.

``merge_findings`` deduplicates normalized findings from any number of SARIF
logs by content fingerprint, ``parse_baseline`` validates a suppression
baseline, ``apply_baseline`` splits findings into active, suppressed and
expired-suppression buckets, ``evaluate_gate`` compares active counts with
per-level caps and ``render_markdown`` prints a deterministic summary.

Expired suppressions never hide a finding: a finding whose suppression has
expired counts as active and can fail the gate.  Invalid baselines and gate
configurations raise instead of being ignored (fail closed).
"""

from __future__ import annotations

import datetime as _dt
import json
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any

from .sarif_normalizer_l23_c07 import LEVELS, NormalizedFinding, SarifError, normalize_sarif

_FINGERPRINT_RE = re.compile(r"^[0-9a-f]{64}$")
GATED_LEVELS = ("error", "warning", "note")


class BaselineError(ValueError):
    """Raised when a suppression baseline is malformed."""


@dataclass(frozen=True)
class MergedFinding:
    """A deduplicated finding and every tool that reported it."""

    fingerprint: str
    rule_id: str
    level: str
    path: str
    start_line: int
    message: str
    tools: tuple[str, ...]

    def sort_key(self) -> tuple[Any, ...]:
        return (LEVELS.index(self.level), self.path, self.start_line, self.rule_id, self.fingerprint)


@dataclass(frozen=True)
class Suppression:
    fingerprint: str
    reason: str
    expires: _dt.date | None


@dataclass(frozen=True)
class GateConfig:
    """Maximum allowed active findings per level; ``None`` means unlimited."""

    max_error: int | None = 0
    max_warning: int | None = None
    max_note: int | None = None

    def __post_init__(self) -> None:
        for name in ("max_error", "max_warning", "max_note"):
            value = getattr(self, name)
            if value is None:
                continue
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{name} must be a non-negative integer or None")

    def cap(self, level: str) -> int | None:
        return getattr(self, f"max_{level}")


@dataclass(frozen=True)
class GateResult:
    passed: bool
    counts: dict[str, int]
    violations: tuple[str, ...]
    active: tuple[MergedFinding, ...]
    suppressed: tuple[MergedFinding, ...]
    expired: tuple[MergedFinding, ...]
    config: GateConfig = field(default_factory=GateConfig)


def merge_findings(*groups: Iterable[NormalizedFinding]) -> list[MergedFinding]:
    """Deduplicate findings across tools by fingerprint.

    The merged finding keeps the most severe level, the earliest location
    (path, line) and the sorted set of reporting tools.  Output is sorted
    most severe first, then by path, line, rule id and fingerprint.
    """
    buckets: dict[str, list[NormalizedFinding]] = {}
    for group in groups:
        for finding in group:
            if not isinstance(finding, NormalizedFinding):
                raise TypeError("merge_findings expects NormalizedFinding items")
            buckets.setdefault(finding.fingerprint, []).append(finding)
    merged = []
    for fp, items in buckets.items():
        first = min(items, key=lambda f: (f.path, f.start_line, f.tool))
        level = min((f.level for f in items), key=LEVELS.index)
        merged.append(
            MergedFinding(
                fingerprint=fp,
                rule_id=first.rule_id,
                level=level,
                path=first.path,
                start_line=first.start_line,
                message=first.message,
                tools=tuple(sorted({f.tool for f in items})),
            )
        )
    return sorted(merged, key=MergedFinding.sort_key)


def merge_sarif(*sources: Any) -> list[MergedFinding]:
    """Normalize every SARIF source (fail closed) and merge the findings."""
    return merge_findings(*(normalize_sarif(source) for source in sources))


def parse_baseline(source: str | bytes | Mapping[str, Any]) -> dict[str, Suppression]:
    """Validate a baseline ``{"suppressions": [{"fingerprint", "reason", "expires"?}]}``.

    ``expires`` is an optional ISO ``YYYY-MM-DD`` date; a suppression is
    valid through that day inclusive.  Duplicate fingerprints, bad hex
    fingerprints, empty reasons and bad dates raise :class:`BaselineError`.
    """
    if isinstance(source, (bytes, bytearray)):
        try:
            source = bytes(source).decode("utf-8")
        except UnicodeDecodeError as exc:
            raise BaselineError(f"baseline is not valid UTF-8: {exc}") from exc
    if isinstance(source, str):
        try:
            source = json.loads(source)
        except json.JSONDecodeError as exc:
            raise BaselineError(f"baseline is not valid JSON: {exc.msg}") from exc
    if not isinstance(source, Mapping):
        raise BaselineError("baseline must be a JSON object")
    entries = source.get("suppressions")
    if not isinstance(entries, list):
        raise BaselineError("baseline must contain a 'suppressions' array")
    suppressions: dict[str, Suppression] = {}
    for index, entry in enumerate(entries):
        where = f"suppressions[{index}]"
        if not isinstance(entry, Mapping):
            raise BaselineError(f"{where} must be an object")
        fp = entry.get("fingerprint")
        if not isinstance(fp, str) or not _FINGERPRINT_RE.match(fp):
            raise BaselineError(f"{where}.fingerprint must be 64 lowercase hex characters")
        if fp in suppressions:
            raise BaselineError(f"{where}.fingerprint is duplicated")
        reason = entry.get("reason")
        if not isinstance(reason, str) or not reason.strip():
            raise BaselineError(f"{where}.reason must be a non-empty string")
        expires_raw = entry.get("expires")
        expires: _dt.date | None = None
        if expires_raw is not None:
            if not isinstance(expires_raw, str) or not re.fullmatch(r"\d{4}-\d{2}-\d{2}", expires_raw):
                raise BaselineError(f"{where}.expires must be a YYYY-MM-DD date")
            try:
                expires = _dt.date.fromisoformat(expires_raw)
            except ValueError as exc:
                raise BaselineError(f"{where}.expires is not a valid date") from exc
        suppressions[fp] = Suppression(fp, reason.strip(), expires)
    return suppressions


def apply_baseline(
    findings: Iterable[MergedFinding],
    baseline: Mapping[str, Suppression],
    today: _dt.date,
) -> tuple[list[MergedFinding], list[MergedFinding], list[MergedFinding]]:
    """Split findings into ``(active, suppressed, expired)``.

    Findings under an expired suppression appear in both ``active`` and
    ``expired``: they count against the gate.
    """
    if not isinstance(today, _dt.date):
        raise TypeError("today must be a datetime.date")
    if isinstance(today, _dt.datetime):
        today = today.date()
    active: list[MergedFinding] = []
    suppressed: list[MergedFinding] = []
    expired: list[MergedFinding] = []
    for finding in sorted(findings, key=MergedFinding.sort_key):
        suppression = baseline.get(finding.fingerprint)
        if suppression is None:
            active.append(finding)
        elif suppression.expires is not None and suppression.expires < today:
            active.append(finding)
            expired.append(finding)
        else:
            suppressed.append(finding)
    return active, suppressed, expired


def evaluate_gate(
    findings: Iterable[MergedFinding],
    baseline: Mapping[str, Suppression] | None = None,
    config: GateConfig | None = None,
    *,
    today: _dt.date,
) -> GateResult:
    """Apply the baseline and compare active per-level counts with the caps."""
    config = config or GateConfig()
    active, suppressed, expired = apply_baseline(findings, baseline or {}, today)
    counts = {level: 0 for level in LEVELS}
    for finding in active:
        counts[finding.level] += 1
    violations = []
    for level in GATED_LEVELS:
        cap = config.cap(level)
        if cap is not None and counts[level] > cap:
            violations.append(f"{level}: {counts[level]} active > max {cap}")
    return GateResult(
        passed=not violations,
        counts=counts,
        violations=tuple(violations),
        active=tuple(active),
        suppressed=tuple(suppressed),
        expired=tuple(expired),
        config=config,
    )


def _cell(text: str) -> str:
    return text.replace("\\", "\\\\").replace("|", "\\|").replace("\n", " ")


def _table(findings: Iterable[MergedFinding]) -> list[str]:
    lines = [
        "| Level | Rule | Location | Tools | Message | Fingerprint |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for f in findings:
        location = f"{f.path}:{f.start_line}" if f.path else "-"
        lines.append(
            f"| {f.level} | {_cell(f.rule_id)} | {_cell(location)} | {_cell(', '.join(f.tools))} "
            f"| {_cell(f.message)} | `{f.fingerprint[:12]}` |"
        )
    return lines


def render_markdown(result: GateResult) -> str:
    """Render a deterministic Markdown summary of a gate result."""
    status = "PASSED" if result.passed else "FAILED"
    lines = [f"# SARIF gate: {status}", "", "| Level | Active | Max |", "| --- | --- | --- |"]
    for level in GATED_LEVELS:
        cap = result.config.cap(level)
        lines.append(f"| {level} | {result.counts[level]} | {'unlimited' if cap is None else cap} |")
    lines += [
        "",
        f"Active: {len(result.active)} · Suppressed: {len(result.suppressed)} · "
        f"Expired suppressions: {len(result.expired)}",
    ]
    if result.violations:
        lines += ["", "## Violations", ""] + [f"- {v}" for v in result.violations]
    if result.active:
        lines += ["", "## Active findings", ""] + _table(result.active)
    if result.expired:
        lines += ["", "## Expired suppressions", ""] + _table(result.expired)
    if result.suppressed:
        lines += ["", "## Suppressed findings", ""] + _table(result.suppressed)
    return "\n".join(lines) + "\n"


__all__ = [
    "BaselineError",
    "GateConfig",
    "GateResult",
    "MergedFinding",
    "SarifError",
    "Suppression",
    "apply_baseline",
    "evaluate_gate",
    "merge_findings",
    "merge_sarif",
    "parse_baseline",
    "render_markdown",
]
