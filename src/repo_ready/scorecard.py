"""Aggregate pass/warn/fail check results into a weighted repository scorecard.

Each check result is a mapping with a ``name`` and ``category`` (non-empty
strings), a ``status`` of ``pass``, ``warn`` or ``fail`` (case-insensitive) and
an optional ``weight`` (finite, positive number, default ``1``)::

    {"name": "has-readme", "category": "docs", "status": "pass", "weight": 2}

A passing check earns its full weight, a warning half of it and a failure
nothing.  Category and overall scores are the earned weight divided by the
total weight, scaled to 0-100 and rounded to one decimal place.  Malformed
results are skipped and counted rather than raised.  Output is independent of
input ordering.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

STATUS_CREDIT = {"pass": 1.0, "warn": 0.5, "fail": 0.0}
GRADE_THRESHOLDS = ((90.0, "A"), (80.0, "B"), (70.0, "C"), (60.0, "D"))
_STATUS_ORDER = {"fail": 0, "warn": 1}


def compute_repo_scorecard(check_results: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Return a scorecard dict for ``check_results``.

    The result holds the overall ``score`` and ``grade``, status ``counts``,
    ``total_checks``, ``skipped`` (malformed results), ``categories`` sorted
    by name and ``issues`` (every warn/fail check, failures first, then by
    category and name).  With no valid checks the score is ``0.0`` (grade F).

    Raises ``TypeError`` if ``check_results`` is not a sequence.
    """
    if isinstance(check_results, (str, bytes)) or not isinstance(check_results, Sequence):
        raise TypeError("check_results must be a sequence of mappings")

    parsed = []
    skipped = 0
    for result in check_results:
        check = _parse_check(result)
        if check is None:
            skipped += 1
        else:
            parsed.append(check)

    by_category: dict[str, list[tuple[str, str, str, float]]] = {}
    for check in parsed:
        by_category.setdefault(check[1], []).append(check)

    categories = []
    for category in sorted(by_category):
        checks = by_category[category]
        score = _score(checks)
        categories.append(
            {
                "name": category,
                "score": score,
                "grade": letter_grade(score),
                "weight": math.fsum(check[3] for check in checks),
                "checks": len(checks),
                **_counts(checks),
            }
        )

    issues = sorted(
        (
            {"category": category, "name": name, "status": status}
            for name, category, status, _ in parsed
            if status != "pass"
        ),
        key=lambda issue: (_STATUS_ORDER[issue["status"]], issue["category"], issue["name"]),
    )
    score = _score(parsed)
    return {
        "score": score,
        "grade": letter_grade(score),
        "counts": _counts(parsed),
        "total_checks": len(parsed),
        "skipped": skipped,
        "categories": categories,
        "issues": issues,
    }


def letter_grade(score: float) -> str:
    """Map a 0-100 ``score`` to a letter grade A-F."""
    for threshold, grade in GRADE_THRESHOLDS:
        if score >= threshold:
            return grade
    return "F"


def render_scorecard_markdown(scorecard: Mapping[str, Any]) -> str:
    """Render a scorecard from :func:`compute_repo_scorecard` as markdown."""
    counts = scorecard["counts"]
    lines = [
        "# Repository scorecard",
        "",
        f"**Overall: {scorecard['score']:.1f}/100 ({scorecard['grade']})**"
        f" - {counts['pass']} pass, {counts['warn']} warn, {counts['fail']} fail",
    ]
    if scorecard.get("skipped"):
        lines.append(f"\n_{scorecard['skipped']} malformed check result(s) skipped._")

    lines += ["", "## Categories", ""]
    if scorecard["categories"]:
        lines += [
            "| Category | Score | Grade | Pass | Warn | Fail |",
            "| --- | ---: | :---: | ---: | ---: | ---: |",
        ]
        for category in scorecard["categories"]:
            lines.append(
                f"| {_cell(category['name'])} | {category['score']:.1f} | {category['grade']}"
                f" | {category['pass']} | {category['warn']} | {category['fail']} |"
            )
    else:
        lines.append("No checks recorded.")

    lines += ["", "## Issues", ""]
    if scorecard["issues"]:
        lines += ["| Status | Category | Check |", "| --- | --- | --- |"]
        for issue in scorecard["issues"]:
            lines.append(
                f"| {issue['status'].upper()} | {_cell(issue['category'])} | {_cell(issue['name'])} |"
            )
    else:
        lines.append("No warnings or failures.")
    return "\n".join(lines) + "\n"


def _parse_check(result: object) -> tuple[str, str, str, float] | None:
    """Return ``(name, category, status, weight)`` for a valid result, else ``None``."""
    if not isinstance(result, Mapping):
        return None
    name = result.get("name")
    category = result.get("category")
    status = result.get("status")
    if not all(isinstance(value, str) and value.strip() for value in (name, category, status)):
        return None
    status = status.strip().lower()
    if status not in STATUS_CREDIT:
        return None
    weight = result.get("weight", 1)
    if isinstance(weight, bool) or not isinstance(weight, (int, float)):
        return None
    weight = float(weight)
    if not math.isfinite(weight) or weight <= 0:
        return None
    return name.strip(), category.strip(), status, weight


def _score(checks: list[tuple[str, str, str, float]]) -> float:
    """Weighted 0-100 score of ``checks`` rounded to one decimal (``0.0`` if empty)."""
    total = math.fsum(check[3] for check in checks)
    if total == 0:
        return 0.0
    earned = math.fsum(check[3] * STATUS_CREDIT[check[2]] for check in checks)
    return round(100.0 * earned / total, 1)


def _counts(checks: list[tuple[str, str, str, float]]) -> dict[str, int]:
    """Number of checks per status."""
    counts = dict.fromkeys(STATUS_CREDIT, 0)
    for check in checks:
        counts[check[2]] += 1
    return counts


def _cell(text: str) -> str:
    """Escape ``text`` for use inside a markdown table cell."""
    return text.replace("\\", "\\\\").replace("|", "\\|").replace("\n", " ")
