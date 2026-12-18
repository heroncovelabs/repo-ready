"""Self-contained HTML readiness scorecard renderer.

``render_repo_ready_html`` turns an audit report shaped like the output of
:func:`repo_ready.scorecard.compute_repo_scorecard` into a single responsive
HTML page: an inline SVG grade badge, one score bar per category and an
expandable ``<details>`` block per warn/fail issue listing its fix steps.

Issues may carry an optional ``message`` string and ``fix`` steps (a string
or a sequence of strings).  Every piece of report text is passed through
:func:`html.escape`; the page uses only inline CSS and no JavaScript, so it
loads no external resources.  Output is deterministic for a given input.
"""

from __future__ import annotations

import html
import math
from collections.abc import Mapping, Sequence
from typing import Any

from .scorecard import letter_grade

GRADE_COLORS = {
    "A": "#2e7d32",
    "B": "#558b2f",
    "C": "#f9a825",
    "D": "#ef6c00",
    "F": "#c62828",
}
DEFAULT_COLOR = "#616161"
STATUS_LABELS = {"fail": "FAIL", "warn": "WARN"}

_CSS = """\
*{box-sizing:border-box}
body{margin:0;font-family:system-ui,-apple-system,"Segoe UI",Roboto,sans-serif;\
color:#212121;background:#f5f5f5;line-height:1.5}
main{max-width:56rem;margin:0 auto;padding:1.5rem}
header{display:flex;flex-wrap:wrap;align-items:center;gap:1.5rem}
h1{margin:0;font-size:1.6rem;word-break:break-word}
h2{font-size:1.2rem;margin:2rem 0 .75rem}
section{background:#fff;border-radius:.5rem;padding:1rem 1.25rem;\
box-shadow:0 1px 3px rgba(0,0,0,.12)}
.summary{margin:.25rem 0 0;color:#555}
.category{display:grid;grid-template-columns:minmax(6rem,12rem) 1fr 4.5rem;\
gap:.75rem;align-items:center;margin:.5rem 0}
.bar{height:.9rem;background:#e0e0e0;border-radius:.45rem;overflow:hidden}
.fill{display:block;height:100%}
.score{text-align:right;font-variant-numeric:tabular-nums}
details{border-top:1px solid #eee;padding:.5rem 0}
summary{cursor:pointer;font-weight:600}
.status{display:inline-block;min-width:3.2rem;margin-right:.5rem;padding:0 .35rem;\
border-radius:.25rem;color:#fff;font-size:.75rem;text-align:center}
.status-fail{background:#c62828}
.status-warn{background:#ef6c00}
.muted{color:#757575}
@media (max-width:32rem){.category{grid-template-columns:1fr 3.5rem}\
.category .bar{grid-column:1 / -1;grid-row:2}}
"""


def render_repo_ready_html(audit_report: Mapping[str, Any], *, repo_name: str) -> str:
    """Render ``audit_report`` as a self-contained HTML scorecard page.

    ``audit_report`` needs an overall ``score`` (0-100) and may hold a
    ``grade``, status ``counts``, ``categories`` and ``issues`` as produced by
    :func:`repo_ready.scorecard.compute_repo_scorecard`.  A missing grade is
    derived from the score; scores are clamped to 0-100.

    Raises ``TypeError`` if ``audit_report`` is not a mapping or ``repo_name``
    is not a string.
    """
    if not isinstance(audit_report, Mapping):
        raise TypeError("audit_report must be a mapping")
    if not isinstance(repo_name, str):
        raise TypeError("repo_name must be a string")

    score = _score(audit_report.get("score"))
    grade = _grade(audit_report.get("grade"), score)
    name = _esc(repo_name.strip() or "repository")

    parts = [
        "<!DOCTYPE html>",
        '<html lang="en">',
        "<head>",
        '<meta charset="utf-8">',
        '<meta name="viewport" content="width=device-width, initial-scale=1">',
        f"<title>{name} - repo-ready scorecard</title>",
        f"<style>\n{_CSS}</style>",
        "</head>",
        "<body>",
        "<main>",
        "<header>",
        _badge_svg(grade, score),
        "<div>",
        f"<h1>{name}</h1>",
        f'<p class="summary">Readiness score <strong>{score:.1f}/100</strong>'
        f" (grade {_esc(grade)}){_counts_text(audit_report.get('counts'))}</p>",
        "</div>",
        "</header>",
        "<h2>Categories</h2>",
        '<section class="categories">',
        *_category_rows(audit_report.get("categories")),
        "</section>",
        "<h2>Fix steps</h2>",
        '<section class="issues">',
        *_issue_blocks(audit_report.get("issues")),
        "</section>",
        "</main>",
        "</body>",
        "</html>",
    ]
    return "\n".join(parts) + "\n"


def _badge_svg(grade: str, score: float) -> str:
    """Inline SVG circle badge showing ``grade`` with a score ring."""
    color = GRADE_COLORS.get(grade, DEFAULT_COLOR)
    circumference = 2 * math.pi * 42
    dash = circumference * score / 100
    label = _esc(f"Grade {grade}, score {score:.1f} out of 100")
    return (
        f'<svg class="badge" width="112" height="112" viewBox="0 0 100 100" role="img" aria-label="{label}">'
        f'<circle cx="50" cy="50" r="42" fill="none" stroke="#e0e0e0" stroke-width="8"/>'
        f'<circle cx="50" cy="50" r="42" fill="none" stroke="{color}" stroke-width="8"'
        f' stroke-dasharray="{dash:.2f} {circumference:.2f}" transform="rotate(-90 50 50)"/>'
        f'<text x="50" y="50" text-anchor="middle" dominant-baseline="central"'
        f' font-size="36" font-weight="700" fill="{color}">{_esc(grade)}</text>'
        "</svg>"
    )


def _category_rows(categories: object) -> list[str]:
    rows = []
    for category in _mappings(categories):
        score = _score(category.get("score"))
        grade = _grade(category.get("grade"), score)
        color = GRADE_COLORS.get(grade, DEFAULT_COLOR)
        name = _esc(_text(category.get("name")) or "uncategorized")
        rows.append(
            '<div class="category">'
            f"<span>{name}</span>"
            f'<span class="bar" role="meter" aria-valuemin="0" aria-valuemax="100"'
            f' aria-valuenow="{score:.1f}" aria-label="{name}">'
            f'<span class="fill" style="width:{score:.1f}%;background:{color}"></span></span>'
            f'<span class="score">{score:.1f} ({_esc(grade)})</span>'
            "</div>"
        )
    return rows or ['<p class="muted">No checks recorded.</p>']


def _issue_blocks(issues: object) -> list[str]:
    blocks = []
    for issue in _mappings(issues):
        status = _text(issue.get("status")).lower()
        if status not in STATUS_LABELS:
            status = "info"
        label = STATUS_LABELS.get(status, "INFO")
        category = _text(issue.get("category"))
        name = _text(issue.get("name")) or "unnamed check"
        title = f"{category} / {name}" if category else name
        lines = [
            "<details>",
            f'<summary><span class="status status-{status}">{label}</span>'
            f"{_esc(title)}</summary>",
        ]
        message = _text(issue.get("message"))
        if message:
            lines.append(f"<p>{_esc(message)}</p>")
        steps = _fix_steps(issue.get("fix"))
        if steps:
            lines.append("<ol>")
            lines += [f"<li>{_esc(step)}</li>" for step in steps]
            lines.append("</ol>")
        else:
            lines.append('<p class="muted">No fix steps provided.</p>')
        lines.append("</details>")
        blocks.append("\n".join(lines))
    return blocks or ['<p class="muted">No warnings or failures.</p>']


def _counts_text(counts: object) -> str:
    if not isinstance(counts, Mapping):
        return ""
    parts = [
        f"{value} {status}"
        for status in ("pass", "warn", "fail")
        if isinstance(value := counts.get(status), int) and not isinstance(value, bool)
    ]
    return " - " + ", ".join(parts) if parts else ""


def _fix_steps(fix: object) -> list[str]:
    """Normalize ``fix`` (string or sequence of strings) to non-empty steps."""
    if isinstance(fix, str):
        fix = [fix]
    if not isinstance(fix, Sequence):
        return []
    return [step.strip() for step in fix if isinstance(step, str) and step.strip()]


def _mappings(items: object) -> list[Mapping[str, Any]]:
    if isinstance(items, (str, bytes)) or not isinstance(items, Sequence):
        return []
    return [item for item in items if isinstance(item, Mapping)]


def _score(value: object) -> float:
    """Coerce ``value`` to a finite score clamped to 0-100 (``0.0`` if invalid)."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return 0.0
    if not math.isfinite(value):
        return 0.0
    return min(100.0, max(0.0, float(value)))


def _grade(value: object, score: float) -> str:
    grade = _text(value)
    return grade.upper() if grade else letter_grade(score)


def _text(value: object) -> str:
    return value.strip() if isinstance(value, str) else ""


def _esc(text: str) -> str:
    return html.escape(text, quote=True)
