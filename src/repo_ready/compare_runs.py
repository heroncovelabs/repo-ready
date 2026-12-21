"""Compare two repo-ready runs: score delta, resolved findings and regressions.

``diff_audit_reports`` accepts two reports, either :class:`repo_ready.models.Report`
objects (anything with a ``to_dict`` method) or mappings shaped like
``Report.to_dict()``, optionally carrying a numeric ``score`` (0-100).  Only
WARN and FAIL findings count as problems; PASS and SKIP entries are ignored.

Findings are matched on their ``id``, sorted ``evidence`` paths and
``message`` (severity is excluded so re-classification is not a regression).
Duplicates are counted, so a problem reported twice before and once after
yields one resolved occurrence.  Output is fully sorted and deterministic.
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Mapping
from typing import Any

from .models import FAIL, SEVERITIES, WARN

_PROBLEM_SEVERITIES = (WARN, FAIL)

_FindingKey = tuple[str, tuple[str, ...], str]


def diff_audit_reports(before_report: object, after_report: object) -> dict[str, Any]:
    """Return the difference between ``before_report`` and ``after_report``.

    The result holds ``before_score``/``after_score`` (``None`` when absent),
    ``score_delta`` (``None`` unless both scores are present), ``before_status``
    and ``after_status``, ``resolved`` and ``regressions`` (sorted lists of
    ``id``/``severity``/``message``/``evidence`` dicts) and ``unchanged_count``.
    Raises ``TypeError`` for non-report inputs and ``ValueError`` for malformed
    scores or findings.
    """
    before = _as_mapping(before_report, "before_report")
    after = _as_mapping(after_report, "after_report")
    before_score = _score(before, "before_report")
    after_score = _score(after, "after_report")
    before_problems = _problems(before, "before_report")
    after_problems = _problems(after, "after_report")

    before_counts = Counter(key for key, _ in before_problems)
    after_counts = Counter(key for key, _ in after_problems)
    resolved = _expand(before_counts - after_counts, before_problems)
    regressions = _expand(after_counts - before_counts, after_problems)
    unchanged = sum((before_counts & after_counts).values())

    delta = None
    if before_score is not None and after_score is not None:
        delta = round(after_score - before_score, 1)
    return {
        "before_score": before_score,
        "after_score": after_score,
        "score_delta": delta,
        "before_status": _status(before),
        "after_status": _status(after),
        "resolved": resolved,
        "regressions": regressions,
        "unchanged_count": unchanged,
    }


def render_audit_diff_markdown(diff: Mapping[str, Any]) -> str:
    """Render a diff from :func:`diff_audit_reports` as markdown."""
    resolved = diff["resolved"]
    regressions = diff["regressions"]
    lines = [
        "# repo-ready run comparison",
        "",
        f"- Score: {_score_line(diff)}",
        f"- Status: {diff['before_status'] or 'unknown'} -> {diff['after_status'] or 'unknown'}",
        f"- Resolved: {len(resolved)}, new regressions: {len(regressions)}, "
        f"unchanged: {diff['unchanged_count']}",
        "",
        f"## Newly resolved findings ({len(resolved)})",
        "",
        *_findings_table(resolved),
        "",
        f"## New regressions ({len(regressions)})",
        "",
        *_findings_table(regressions),
    ]
    return "\n".join(lines) + "\n"


def _as_mapping(report: object, name: str) -> Mapping[str, Any]:
    if isinstance(report, Mapping):
        return report
    to_dict = getattr(report, "to_dict", None)
    if callable(to_dict):
        data = to_dict()
        if isinstance(data, Mapping):
            return data
    raise TypeError(f"{name} must be a report mapping or Report")


def _score(report: Mapping[str, Any], name: str) -> float | None:
    score = report.get("score")
    if score is None:
        return None
    if isinstance(score, bool) or not isinstance(score, (int, float)):
        raise ValueError(f"{name} score must be a number")
    if not math.isfinite(score) or not 0 <= score <= 100:
        raise ValueError(f"{name} score must be between 0 and 100")
    return float(score)


def _status(report: Mapping[str, Any]) -> str | None:
    status = report.get("status")
    return status if isinstance(status, str) else None


def _problems(report: Mapping[str, Any], name: str) -> list[tuple[_FindingKey, str]]:
    """Return ``(key, severity)`` pairs for the WARN/FAIL findings in ``report``."""
    findings = report.get("findings", ())
    if isinstance(findings, (str, bytes, Mapping)) or not isinstance(findings, (list, tuple)):
        raise ValueError(f"{name} findings must be a list")
    problems = []
    for index, finding in enumerate(findings):
        where = f"{name} finding {index}"
        if not isinstance(finding, Mapping):
            raise ValueError(f"{where} must be a mapping")
        finding_id = finding.get("id")
        if not isinstance(finding_id, str) or not finding_id:
            raise ValueError(f"{where} id must be a non-empty string")
        severity = finding.get("severity")
        if severity not in SEVERITIES:
            raise ValueError(f"{where} has an unknown severity")
        message = finding.get("message", "")
        if not isinstance(message, str):
            raise ValueError(f"{where} message must be a string")
        evidence = finding.get("evidence", ())
        if isinstance(evidence, (str, bytes)) or not isinstance(evidence, (list, tuple)):
            raise ValueError(f"{where} evidence must be a list of paths")
        if not all(isinstance(path, str) for path in evidence):
            raise ValueError(f"{where} evidence must be a list of paths")
        if severity in _PROBLEM_SEVERITIES:
            problems.append(((finding_id, tuple(sorted(set(evidence))), message), severity))
    return problems


def _expand(
    counts: Counter[_FindingKey], problems: list[tuple[_FindingKey, str]]
) -> list[dict[str, Any]]:
    """Turn a multiset of finding keys into sorted finding dicts.

    Each entry takes the most severe severity reported for its key in ``problems``.
    """
    severities: dict[_FindingKey, str] = {}
    for key, severity in problems:
        if severities.get(key) != FAIL:
            severities[key] = severity
    entries = []
    for key in sorted(counts):
        finding_id, evidence, message = key
        entry = {
            "id": finding_id,
            "severity": severities[key],
            "message": message,
            "evidence": list(evidence),
        }
        entries.extend(dict(entry) for _ in range(counts[key]))
    return entries


def _score_line(diff: Mapping[str, Any]) -> str:
    before, after, delta = diff["before_score"], diff["after_score"], diff["score_delta"]
    if delta is not None:
        return f"{before:.1f} -> {after:.1f} ({delta:+.1f})"
    before_text = "n/a" if before is None else f"{before:.1f}"
    after_text = "n/a" if after is None else f"{after:.1f}"
    return f"{before_text} -> {after_text} (delta unavailable)"


def _findings_table(findings: list[Mapping[str, Any]]) -> list[str]:
    if not findings:
        return ["- none"]
    lines = ["| Severity | ID | Message | Evidence |", "| --- | --- | --- | --- |"]
    for finding in findings:
        evidence = ", ".join(f"`{_cell(path)}`" for path in finding["evidence"]) or "-"
        lines.append(
            f"| {finding['severity']} | `{_cell(finding['id'])}` "
            f"| {_cell(finding['message'])} | {evidence} |"
        )
    return lines


def _cell(text: str) -> str:
    """Escape ``text`` for a single markdown table cell."""
    return " ".join(text.replace("|", "\\|").split())
