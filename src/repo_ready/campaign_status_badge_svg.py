"""Flat SVG status badges for modernization campaigns.

``render_status_badge_svg`` draws a crisp two-part badge (label on grey, value
on ``color``) for any label/value pair.  Three helpers cover the campaign
metrics shown on dashboards:

* ``merged_without_repair_badge`` -- share of deliveries merged without repair,
  e.g. ``merged without repair | 87.5%``;
* ``verified_tasks_badge`` -- verified tasks completed, e.g. ``verified tasks | 12/15``;
* ``repo_ready_grade_badge`` -- the repo-ready letter grade, e.g. ``repo-ready | A``.

All text is XML-escaped, colors are restricted to hex literals so they cannot
break out of the attribute, and the output references no external fonts,
stylesheets or scripts.  Widths come from a fixed per-character estimate, so
identical input always yields byte-identical output.  Only the standard
library is used.
"""

from __future__ import annotations

import re

from .badge_svg import xml_escape

__all__ = [
    "DEFAULT_COLOR",
    "GRADE_COLORS",
    "MAX_TEXT_LENGTH",
    "merged_without_repair_badge",
    "percent_color",
    "render_status_badge_svg",
    "repo_ready_grade_badge",
    "verified_tasks_badge",
]

DEFAULT_COLOR = "#2ea44f"
AMBER = "#dfb317"
RED = "#e05d44"
LABEL_COLOR = "#555"
CHAR_WIDTH = 7
PADDING = 10
HEIGHT = 20
MAX_TEXT_LENGTH = 64
GRADE_COLORS = {
    "A": DEFAULT_COLOR,
    "B": "#97ca00",
    "C": AMBER,
    "D": "#fe7d37",
    "F": RED,
}

_HEX_COLOR_RE = re.compile(r"#(?:[0-9a-fA-F]{3}|[0-9a-fA-F]{6})")


def render_status_badge_svg(label: str, value: str, *, color: str = DEFAULT_COLOR) -> str:
    """Render a flat SVG badge such as ``repo-ready | A``.

    ``label`` and ``value`` must be non-empty strings of at most
    :data:`MAX_TEXT_LENGTH` characters, and ``color`` a ``#rgb`` or
    ``#rrggbb`` hex literal; otherwise ``ValueError`` is raised.
    """
    _validate_text("label", label)
    _validate_text("value", value)
    if not isinstance(color, str) or not _HEX_COLOR_RE.fullmatch(color):
        raise ValueError("color must be a hex literal such as '#2ea44f'")
    label_width = _text_width(label)
    value_width = _text_width(value)
    total_width = label_width + value_width
    label_x = label_width / 2
    value_x = label_width + value_width / 2
    label_text = xml_escape(label)
    value_text = xml_escape(value)
    title = xml_escape(f"{label}: {value}")
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{total_width}" height="{HEIGHT}" '
        f'role="img" aria-label="{title}" shape-rendering="crispEdges">'
        f"<title>{title}</title>"
        f'<rect width="{label_width}" height="{HEIGHT}" fill="{LABEL_COLOR}"/>'
        f'<rect x="{label_width}" width="{value_width}" height="{HEIGHT}" fill="{color.lower()}"/>'
        '<g fill="#fff" text-anchor="middle" '
        'font-family="Verdana,Geneva,DejaVu Sans,sans-serif" font-size="11" '
        'text-rendering="geometricPrecision">'
        f'<text x="{label_x:g}" y="14">{label_text}</text>'
        f'<text x="{value_x:g}" y="14">{value_text}</text>'
        "</g></svg>\n"
    )


def percent_color(percent: float) -> str:
    """Return green for at least 80%, amber for at least 50%, red otherwise."""
    percent = _validate_percent(percent)
    if percent >= 80:
        return DEFAULT_COLOR
    if percent >= 50:
        return AMBER
    return RED


def merged_without_repair_badge(percent: float, *, label: str = "merged without repair") -> str:
    """Render the merged-without-repair share, e.g. ``87.5%``."""
    color = percent_color(percent)
    return render_status_badge_svg(label, f"{round(percent, 1):g}%", color=color)


def verified_tasks_badge(completed: int, total: int, *, label: str = "verified tasks") -> str:
    """Render verified tasks completed out of ``total``, e.g. ``12/15``."""
    for name, count in (("completed", completed), ("total", total)):
        if isinstance(count, bool) or not isinstance(count, int) or count < 0:
            raise ValueError(f"{name} must be a non-negative integer")
    if completed > total:
        raise ValueError("completed must not exceed total")
    color = percent_color(100 * completed / total) if total else LABEL_COLOR
    return render_status_badge_svg(label, f"{completed}/{total}", color=color)


def repo_ready_grade_badge(grade: str, *, label: str = "repo-ready") -> str:
    """Render the repo-ready letter grade (``A``-``D`` or ``F``, optional ``+``/``-``)."""
    if not isinstance(grade, str) or not re.fullmatch(r"[A-DFa-df][+-]?", grade):
        raise ValueError("grade must be a letter A-D or F, optionally followed by + or -")
    grade = grade.upper()
    return render_status_badge_svg(label, grade, color=GRADE_COLORS[grade[0]])


def _validate_text(name: str, text: str) -> None:
    if not isinstance(text, str) or not text.strip():
        raise ValueError(f"{name} must be a non-empty string")
    if len(text) > MAX_TEXT_LENGTH:
        raise ValueError(f"{name} must be at most {MAX_TEXT_LENGTH} characters")


def _validate_percent(percent: float) -> float:
    if isinstance(percent, bool) or not isinstance(percent, (int, float)):
        raise ValueError("percent must be a number")
    if not 0 <= percent <= 100:
        raise ValueError("percent must be between 0 and 100")
    return percent


def _text_width(text: str) -> int:
    return len(text) * CHAR_WIDTH + PADDING
