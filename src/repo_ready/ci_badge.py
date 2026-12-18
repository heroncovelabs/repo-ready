"""Deterministic CI status badges for scorecard results.

``render_scorecard_svg`` draws a flat two-part SVG badge (label on the left,
score and grade on the right) and ``render_shield_json`` builds the payload for
a shields.io endpoint badge.  Both color the message by letter grade, from
green for ``A`` to red for ``F``.  Text is XML-escaped and widths come from a
fixed per-character estimate, so identical input always yields identical
output.
"""

from __future__ import annotations

import math
from html import escape

# Letter grade -> (shields.io named color, hex color used in the SVG).
GRADE_COLORS = {
    "A": ("brightgreen", "#4c1"),
    "B": ("green", "#97ca00"),
    "C": ("yellow", "#dfb317"),
    "D": ("orange", "#fe7d37"),
    "F": ("red", "#e05d44"),
}
LABEL_COLOR = "#555"
CHAR_WIDTH = 7
PADDING = 10


def render_scorecard_svg(label: str, score: float, grade: str) -> str:
    """Render a flat SVG badge such as ``repo-ready | 87.5/100 (B)``."""
    label, message, grade = _validate(label, score, grade)
    color = GRADE_COLORS[grade][1]
    label_width = _text_width(label)
    message_width = _text_width(message)
    total_width = label_width + message_width
    label_x = label_width / 2
    message_x = label_width + message_width / 2
    label_text = escape(label)
    message_text = escape(message)
    title = escape(f"{label}: {message}")
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{total_width}" height="20" '
        f'role="img" aria-label="{title}">'
        f"<title>{title}</title>"
        f'<rect width="{label_width}" height="20" fill="{LABEL_COLOR}"/>'
        f'<rect x="{label_width}" width="{message_width}" height="20" fill="{color}"/>'
        '<g fill="#fff" text-anchor="middle" '
        'font-family="Verdana,Geneva,DejaVu Sans,sans-serif" font-size="11">'
        f'<text x="{label_x:g}" y="14">{label_text}</text>'
        f'<text x="{message_x:g}" y="14">{message_text}</text>'
        "</g></svg>\n"
    )


def render_shield_json(label: str, score: float, grade: str) -> dict:
    """Return a shields.io endpoint payload (``schemaVersion`` 1) for the score."""
    label, message, grade = _validate(label, score, grade)
    return {
        "schemaVersion": 1,
        "label": label,
        "message": message,
        "color": GRADE_COLORS[grade][0],
    }


def _validate(label: str, score: float, grade: str) -> tuple[str, str, str]:
    """Check the inputs and return ``(label, message, normalized grade)``."""
    if not isinstance(label, str) or not label.strip():
        raise ValueError("label must be a non-empty string")
    if isinstance(score, bool) or not isinstance(score, (int, float)):
        raise ValueError("score must be a number")
    if not math.isfinite(score) or not 0 <= score <= 100:
        raise ValueError("score must be between 0 and 100")
    normalized = grade.strip().upper() if isinstance(grade, str) else ""
    if normalized not in GRADE_COLORS:
        raise ValueError(f"grade must be one of {', '.join(GRADE_COLORS)}")
    return label, f"{score:.1f}/100 ({normalized})", normalized


def _text_width(text: str) -> int:
    return len(text) * CHAR_WIDTH + PADDING
