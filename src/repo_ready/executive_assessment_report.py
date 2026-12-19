"""Executive modernization assessment brief for engineering directors.

Pure standard library.  :func:`build_assessment` condenses a repository
assessment into a JSON-serializable dict and :func:`render_markdown` /
:func:`render_html` turn it into a one-page brief for engineering directors.

The brief is deliberately plain-spoken and vendor neutral:

- a repository is a *public repo* or a *private repo*;
- review-backed jobs are *Graded*;
- no model names, vendor names or tool brands appear in the rendered output.

Input is a mapping with an optional ``repo_name``, ``visibility``
(``"public"``/``"private"``), ``graded`` flag, ``score`` (0-100), ``grade``,
``categories`` (``name``/``score``), ``findings`` (``title``/``severity``/
``impact``/``recommendation``) and ``next_steps`` (strings).  Unknown keys are
ignored, scores are clamped to 0-100 and ordering is deterministic, so the same
input always renders byte-identical Markdown and HTML.
"""

from __future__ import annotations

import html
import math
from collections.abc import Mapping, Sequence
from typing import Any

__all__ = [
    "BRIEF_TITLE",
    "SEVERITY_ORDER",
    "build_assessment",
    "render_html",
    "render_markdown",
    "write_reports",
]

BRIEF_TITLE = "Executive modernization assessment"
VISIBILITY_LABELS = {"public": "public repo", "private": "private repo"}
SEVERITY_ORDER = ("critical", "high", "medium", "low")
SEVERITY_LABELS = {
    "critical": "Critical",
    "high": "High",
    "medium": "Medium",
    "low": "Low",
}
GRADE_COLORS = {
    "A": "#2e7d32",
    "B": "#558b2f",
    "C": "#f9a825",
    "D": "#ef6c00",
    "F": "#c62828",
}
DEFAULT_COLOR = "#616161"
MARKDOWN_FILENAME = "EXECUTIVE_ASSESSMENT.md"
HTML_FILENAME = "EXECUTIVE_ASSESSMENT.html"

_CSS = """\
*{box-sizing:border-box}
body{margin:0;font-family:system-ui,-apple-system,"Segoe UI",Roboto,sans-serif;\
color:#212121;background:#f5f5f5;line-height:1.5}
main{max-width:56rem;margin:0 auto;padding:1.5rem}
header{display:flex;flex-wrap:wrap;align-items:center;gap:1.5rem}
h1{margin:0;font-size:1.6rem;word-break:break-word}
h2{font-size:1.15rem;margin:2rem 0 .75rem}
section{background:#fff;border-radius:.5rem;padding:1rem 1.25rem;\
box-shadow:0 1px 3px rgba(0,0,0,.12)}
.summary{margin:.25rem 0 0;color:#555}
table{width:100%;border-collapse:collapse}
th,td{text-align:left;padding:.4rem .5rem;border-bottom:1px solid #eee;\
vertical-align:top}
th{font-size:.8rem;text-transform:uppercase;letter-spacing:.04em;color:#616161}
td.num{text-align:right;font-variant-numeric:tabular-nums}
.bar{height:.9rem;background:#e0e0e0;border-radius:.45rem;overflow:hidden}
.fill{display:block;height:100%}
.sev{display:inline-block;min-width:4.5rem;padding:0 .35rem;border-radius:.25rem;\
color:#fff;font-size:.75rem;text-align:center}
.sev-critical{background:#b71c1c}
.sev-high{background:#c62828}
.sev-medium{background:#ef6c00}
.sev-low{background:#558b2f}
.muted{color:#757575}
ol,ul{margin:.25rem 0;padding-left:1.25rem}
"""


def _text(value: object) -> str:
    return value.strip() if isinstance(value, str) else ""


def _esc(text: str) -> str:
    return html.escape(text, quote=True)


def _score(value: object) -> float:
    """Coerce ``value`` to a finite score clamped to 0-100 (``0.0`` if invalid)."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return 0.0
    if not math.isfinite(value):
        return 0.0
    return min(100.0, max(0.0, float(value)))


def letter_grade(score: float) -> str:
    """Map a 0-100 score to a letter grade."""
    if score >= 90:
        return "A"
    if score >= 80:
        return "B"
    if score >= 70:
        return "C"
    if score >= 60:
        return "D"
    return "F"


def _grade(value: object, score: float) -> str:
    grade = _text(value).upper()
    return grade if grade else letter_grade(score)


def _mappings(items: object) -> list[Mapping[str, Any]]:
    if isinstance(items, (str, bytes)) or not isinstance(items, Sequence):
        return []
    return [item for item in items if isinstance(item, Mapping)]


def _strings(items: object) -> list[str]:
    if isinstance(items, str):
        items = [items]
    if isinstance(items, (bytes, bytearray)) or not isinstance(items, Sequence):
        return []
    return [text for item in items if (text := _text(item))]


def _severity(value: object) -> str:
    severity = _text(value).lower()
    return severity if severity in SEVERITY_LABELS else "medium"


def _categories(items: object) -> list[dict[str, Any]]:
    categories = []
    for item in _mappings(items):
        score = _score(item.get("score"))
        categories.append(
            {
                "name": _text(item.get("name")) or "uncategorized",
                "score": score,
                "grade": _grade(item.get("grade"), score),
            }
        )
    return categories


def _findings(items: object) -> list[dict[str, str]]:
    findings = []
    for item in _mappings(items):
        title = _text(item.get("title"))
        if not title:
            continue
        findings.append(
            {
                "title": title,
                "severity": _severity(item.get("severity")),
                "impact": _text(item.get("impact")),
                "recommendation": _text(item.get("recommendation")),
            }
        )
    return findings


def _severity_counts(findings: list[dict[str, str]]) -> dict[str, int]:
    counts = {severity: 0 for severity in SEVERITY_ORDER}
    for finding in findings:
        counts[finding["severity"]] += 1
    return counts


def _headline(score: float, grade: str, counts: Mapping[str, int]) -> str:
    blocking = counts["critical"] + counts["high"]
    if blocking:
        return (
            f"Grade {grade} ({score:.1f}/100) with {blocking} high-priority "
            "finding(s) to resolve before the next milestone."
        )
    if score >= 80:
        return f"Grade {grade} ({score:.1f}/100); the repository is in good shape."
    return (
        f"Grade {grade} ({score:.1f}/100); no blocking findings, "
        "but follow-up work remains."
    )


def build_assessment(
    assessment: Mapping[str, Any] | None = None, **overrides: Any
) -> dict[str, Any]:
    """Normalize an assessment mapping into a deterministic brief dict.

    ``overrides`` are applied on top of ``assessment`` so callers can pass
    individual fields directly.  Raises ``TypeError`` when ``assessment`` is
    not a mapping.
    """
    if assessment is None:
        data: dict[str, Any] = {}
    elif isinstance(assessment, Mapping):
        data = dict(assessment)
    else:
        raise TypeError("assessment must be a mapping")
    data.update(overrides)

    visibility = _text(data.get("visibility")).lower() or "public"
    if visibility not in VISIBILITY_LABELS:
        raise ValueError(
            f"visibility must be 'public' or 'private', got {visibility!r}"
        )

    score = _score(data.get("score"))
    grade = _grade(data.get("grade"), score)
    categories = _categories(data.get("categories"))
    findings = _findings(data.get("findings"))
    counts = _severity_counts(findings)

    return {
        "title": _text(data.get("title")) or BRIEF_TITLE,
        "repo_name": _text(data.get("repo_name")) or "repository",
        "visibility": VISIBILITY_LABELS[visibility],
        "graded": bool(data.get("graded")),
        "score": score,
        "grade": grade,
        "headline": _headline(score, grade, counts),
        "categories": categories,
        "findings": findings,
        "severity_counts": counts,
        "next_steps": _strings(data.get("next_steps")),
    }


def _mode(brief: Mapping[str, Any]) -> str:
    return "Graded" if brief["graded"] else "Not Graded"


def _bullets(items: Sequence[str], empty: str) -> list[str]:
    return [f"- {item}" for item in items] if items else [f"- {empty}"]


def render_markdown(brief: Mapping[str, Any]) -> str:
    """Render a brief from :func:`build_assessment` as Markdown."""
    lines = [
        f"# {brief['title']}",
        "",
        f"**Repository:** {brief['repo_name']} ({brief['visibility']})  ",
        f"**Mode:** {_mode(brief)}  ",
        f"**Grade:** {brief['grade']} ({brief['score']:.1f}/100)",
        "",
        f"> {brief['headline']}",
        "",
        "## Findings by severity",
        "",
        "| Severity | Count |",
        "| --- | ---: |",
    ]
    counts = brief["severity_counts"]
    for severity in SEVERITY_ORDER:
        lines.append(f"| {SEVERITY_LABELS[severity]} | {counts[severity]} |")

    lines += ["", "## Category scores", ""]
    if brief["categories"]:
        lines += ["| Category | Score | Grade |", "| --- | ---: | :---: |"]
        for category in brief["categories"]:
            lines.append(
                f"| {category['name']} | {category['score']:.1f} | {category['grade']} |"
            )
    else:
        lines.append("_No category scores recorded._")

    lines += ["", "## Key findings", ""]
    if brief["findings"]:
        for finding in brief["findings"]:
            lines.append(
                f"- **{SEVERITY_LABELS[finding['severity']]}** - {finding['title']}"
            )
            if finding["impact"]:
                lines.append(f"  - Impact: {finding['impact']}")
            if finding["recommendation"]:
                lines.append(f"  - Recommendation: {finding['recommendation']}")
    else:
        lines.append("- _No findings recorded._")

    lines += ["", "## Recommended next steps", ""]
    lines += _bullets(brief["next_steps"], "_None recorded._")
    return "\n".join(lines) + "\n"


def _badge_svg(grade: str, score: float) -> str:
    color = GRADE_COLORS.get(grade, DEFAULT_COLOR)
    label = _esc(f"Grade {grade}, score {score:.1f} out of 100")
    return (
        f'<svg class="badge" width="96" height="96" viewBox="0 0 100 100"'
        f' role="img" aria-label="{label}">'
        f'<circle cx="50" cy="50" r="42" fill="none" stroke="#e0e0e0" stroke-width="8"/>'
        f'<circle cx="50" cy="50" r="42" fill="none" stroke="{color}" stroke-width="8"'
        f' stroke-dasharray="{2 * math.pi * 42 * score / 100:.2f} {2 * math.pi * 42:.2f}"'
        f' transform="rotate(-90 50 50)"/>'
        f'<text x="50" y="50" text-anchor="middle" dominant-baseline="central"'
        f' font-size="36" font-weight="700" fill="{color}">{_esc(grade)}</text>'
        "</svg>"
    )


def _category_rows(categories: Sequence[Mapping[str, Any]]) -> list[str]:
    if not categories:
        return ['<p class="muted">No category scores recorded.</p>']
    rows = [
        "<table>",
        "<thead><tr><th>Category</th><th>Score</th><th>Grade</th></tr></thead>",
        "<tbody>",
    ]
    for category in categories:
        score = category["score"]
        color = GRADE_COLORS.get(category["grade"], DEFAULT_COLOR)
        name = _esc(category["name"])
        rows.append(
            "<tr>"
            f"<td>{name}</td>"
            f'<td class="num"><span class="bar" role="meter" aria-valuemin="0"'
            f' aria-valuemax="100" aria-valuenow="{score:.1f}" aria-label="{name}">'
            f'<span class="fill" style="width:{score:.1f}%;background:{color}"></span>'
            f"</span> {score:.1f}</td>"
            f"<td>{_esc(category['grade'])}</td>"
            "</tr>"
        )
    rows += ["</tbody>", "</table>"]
    return rows


def _finding_items(findings: Sequence[Mapping[str, str]]) -> list[str]:
    if not findings:
        return ['<p class="muted">No findings recorded.</p>']
    items = ["<ol>"]
    for finding in findings:
        severity = finding["severity"]
        parts = [
            f'<span class="sev sev-{severity}">{SEVERITY_LABELS[severity]}</span>',
            _esc(finding["title"]),
        ]
        if finding["impact"]:
            parts.append(f'<br><span class="muted">Impact:</span> {_esc(finding["impact"])}')
        if finding["recommendation"]:
            parts.append(
                f'<br><span class="muted">Recommendation:</span>'
                f" {_esc(finding['recommendation'])}"
            )
        items.append(f"<li>{''.join(parts)}</li>")
    items.append("</ol>")
    return items


def render_html(brief: Mapping[str, Any]) -> str:
    """Render a brief from :func:`build_assessment` as standalone HTML."""
    counts = brief["severity_counts"]
    severity_rows = [
        f"<tr><td>{SEVERITY_LABELS[severity]}</td>"
        f'<td class="num">{counts[severity]}</td></tr>'
        for severity in SEVERITY_ORDER
    ]
    steps = brief["next_steps"]
    step_items = (
        ["<ol>"] + [f"<li>{_esc(step)}</li>" for step in steps] + ["</ol>"]
        if steps
        else ['<p class="muted">None recorded.</p>']
    )
    title = _esc(brief["title"])
    parts = [
        "<!DOCTYPE html>",
        '<html lang="en">',
        "<head>",
        '<meta charset="utf-8">',
        '<meta name="viewport" content="width=device-width, initial-scale=1">',
        f"<title>{title} - {_esc(brief['repo_name'])}</title>",
        f"<style>\n{_CSS}</style>",
        "</head>",
        "<body>",
        "<main>",
        "<header>",
        _badge_svg(brief["grade"], brief["score"]),
        "<div>",
        f"<h1>{title}</h1>",
        f'<p class="summary">{_esc(brief["repo_name"])}'
        f" ({_esc(brief['visibility'])}) - {_esc(_mode(brief))} -"
        f" grade {_esc(brief['grade'])} ({brief['score']:.1f}/100)</p>",
        f'<p class="summary">{_esc(brief["headline"])}</p>',
        "</div>",
        "</header>",
        "<h2>Findings by severity</h2>",
        '<section class="severities">',
        "<table>",
        "<thead><tr><th>Severity</th><th>Count</th></tr></thead>",
        "<tbody>",
        *severity_rows,
        "</tbody>",
        "</table>",
        "</section>",
        "<h2>Category scores</h2>",
        '<section class="categories">',
        *_category_rows(brief["categories"]),
        "</section>",
        "<h2>Key findings</h2>",
        '<section class="findings">',
        *_finding_items(brief["findings"]),
        "</section>",
        "<h2>Recommended next steps</h2>",
        '<section class="next-steps">',
        *step_items,
        "</section>",
        "</main>",
        "</body>",
        "</html>",
    ]
    return "\n".join(parts) + "\n"


def write_reports(
    assessment: Mapping[str, Any] | None = None,
    *,
    directory: str | Any = ".",
    **overrides: Any,
) -> dict[str, Any]:
    """Build the brief and write Markdown and HTML files under ``directory``.

    Returns ``{"markdown": Path, "html": Path, "brief": dict}``.
    """
    from pathlib import Path

    brief = build_assessment(assessment, **overrides)
    base = Path(directory)
    base.mkdir(parents=True, exist_ok=True)
    markdown_path = base / MARKDOWN_FILENAME
    html_path = base / HTML_FILENAME
    markdown_path.write_text(render_markdown(brief), encoding="utf-8")
    html_path.write_text(render_html(brief), encoding="utf-8")
    return {"markdown": markdown_path, "html": html_path, "brief": brief}
