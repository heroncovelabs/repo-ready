"""Deterministic classification and normalization of text line endings.

Three line-ending styles are recognised: ``LF`` (``\\n``), ``CRLF`` (``\\r\\n``)
and ``CR`` (``\\r``).  :func:`classify_line_endings` reports which style a text
uses, or ``MIXED`` when more than one style occurs, or ``NONE`` when the text
has no line breaks at all.  :func:`normalize_line_endings` rewrites every line
break to one requested target style.

Line breaks are matched greedily from left to right, so ``\\r\\n`` is always one
CRLF break and never a CR followed by an LF.  Both functions are pure and
deterministic; they use only the standard library.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

LF = "LF"
CRLF = "CRLF"
CR = "CR"
MIXED = "MIXED"
NONE = "NONE"

LINE_ENDING_STYLES: tuple[str, ...] = (LF, CRLF, CR)

_SEPARATOR_TEXT: dict[str, str] = {
    LF: "\n",
    CRLF: "\r\n",
    CR: "\r",
}

_LINE_BREAK_RE = re.compile(r"\r\n|\r|\n")


@dataclass(frozen=True)
class LineEndingCounts:
    """Number of each line-break style found in a text."""

    lf: int = 0
    crlf: int = 0
    cr: int = 0

    @property
    def total(self) -> int:
        return self.lf + self.crlf + self.cr


@dataclass(frozen=True)
class LineEndingReport:
    """Classification of a text's line endings.

    ``style`` is one of ``LF``, ``CRLF``, ``CR``, ``MIXED`` or ``NONE``.
    """

    style: str
    counts: LineEndingCounts


def _require_text(value: object, name: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a str, not {type(value).__name__}")
    return value


def _validate_style(style: object, name: str) -> str:
    if not isinstance(style, str):
        raise TypeError(f"{name} must be a str, not {type(style).__name__}")
    if style not in LINE_ENDING_STYLES:
        allowed = ", ".join(LINE_ENDING_STYLES)
        raise ValueError(f"{name} must be one of {allowed}; got {style!r}")
    return style


def count_line_endings(text: str) -> LineEndingCounts:
    """Count the LF, CRLF and CR line breaks in ``text``."""
    _require_text(text, "text")
    lf = crlf = cr = 0
    for match in _LINE_BREAK_RE.finditer(text):
        token = match.group(0)
        if token == "\r\n":
            crlf += 1
        elif token == "\r":
            cr += 1
        else:
            lf += 1
    return LineEndingCounts(lf=lf, crlf=crlf, cr=cr)


def classify_line_endings(text: str) -> LineEndingReport:
    """Classify the line endings used in ``text``.

    Returns ``NONE`` when there are no line breaks, the single style name when
    exactly one style is used, and ``MIXED`` when two or more styles occur.
    """
    counts = count_line_endings(text)
    present = [
        style
        for style, count in ((LF, counts.lf), (CRLF, counts.crlf), (CR, counts.cr))
        if count
    ]
    if not present:
        style = NONE
    elif len(present) == 1:
        style = present[0]
    else:
        style = MIXED
    return LineEndingReport(style=style, counts=counts)


def normalize_line_endings(text: str, target: str) -> str:
    """Return ``text`` with every line break rewritten to ``target``.

    ``target`` must be one of ``LF``, ``CRLF`` or ``CR``.  Text without line
    breaks is returned unchanged.  Raises :class:`TypeError` for non-string
    arguments and :class:`ValueError` for an unknown target style.
    """
    _require_text(text, "text")
    _validate_style(target, "target")
    replacement = _SEPARATOR_TEXT[target]
    return _LINE_BREAK_RE.sub(lambda _match: replacement, text)
