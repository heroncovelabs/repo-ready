"""Standalone shields-style SVG readiness badge such as ``Ormas Ready | 94/100``.

``render_readiness_badge`` draws a flat two-part badge: the label on a grey
background and the integer score on a colored background.  ``score_color``
picks the color from fixed thresholds: green for scores of at least
:data:`GREEN_MIN`, amber for at least :data:`AMBER_MIN`, red otherwise.

All text is strictly XML-escaped (``&``, ``<``, ``>``, ``"`` and ``'``), and
characters that XML 1.0 cannot represent at all are rejected instead of being
silently dropped.  Widths come from a fixed per-character estimate, so
identical input always yields byte-identical output.  Only the standard
library is used.
"""

from __future__ import annotations

import re

__all__ = [
    "AMBER",
    "AMBER_MIN",
    "DEFAULT_LABEL",
    "GREEN",
    "GREEN_MIN",
    "MAX_LABEL_LENGTH",
    "RED",
    "render_readiness_badge",
    "score_color",
    "xml_escape",
]

DEFAULT_LABEL = "Ormas Ready"
GREEN = "#4c1"
AMBER = "#dfb317"
RED = "#e05d44"
GREEN_MIN = 80
AMBER_MIN = 50
LABEL_COLOR = "#555"
CHAR_WIDTH = 7
PADDING = 10
MAX_LABEL_LENGTH = 64

_XML_ESCAPES = {"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&apos;"}
# Characters outside the XML 1.0 ``Char`` production (control characters other
# than tab/newline/carriage return, lone surrogates, U+FFFE and U+FFFF).
_INVALID_XML_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\ud800-\udfff\U0000FFFE\U0000FFFF]")


def xml_escape(text: str) -> str:
    """Escape ``text`` for XML element content and quoted attribute values.

    Raises ``ValueError`` when ``text`` holds a character XML cannot encode.
    """
    if _INVALID_XML_RE.search(text):
        raise ValueError("text contains characters that are not allowed in XML")
    return "".join(_XML_ESCAPES.get(char, char) for char in text)


def score_color(score: int) -> str:
    """Return the hex color for ``score``: green, amber or red."""
    score = _validate_score(score)
    if score >= GREEN_MIN:
        return GREEN
    if score >= AMBER_MIN:
        return AMBER
    return RED


def render_readiness_badge(score: int, label: str = DEFAULT_LABEL) -> str:
    """Render a flat SVG badge such as ``Ormas Ready | 94/100``.

    ``score`` must be an integer from 0 to 100 and ``label`` a non-empty
    string of at most :data:`MAX_LABEL_LENGTH` characters; otherwise
    ``ValueError`` is raised.
    """
    color = score_color(score)
    if not isinstance(label, str) or not label.strip():
        raise ValueError("label must be a non-empty string")
    if len(label) > MAX_LABEL_LENGTH:
        raise ValueError(f"label must be at most {MAX_LABEL_LENGTH} characters")
    message = f"{score}/100"
    label_width = _text_width(label)
    message_width = _text_width(message)
    total_width = label_width + message_width
    label_x = label_width / 2
    message_x = label_width + message_width / 2
    label_text = xml_escape(label)
    message_text = xml_escape(message)
    title = xml_escape(f"{label}: {message}")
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


def _validate_score(score: int) -> int:
    if isinstance(score, bool) or not isinstance(score, int):
        raise ValueError("score must be an integer")
    if not 0 <= score <= 100:
        raise ValueError("score must be between 0 and 100")
    return score


def _text_width(text: str) -> int:
    return len(text) * CHAR_WIDTH + PADDING
