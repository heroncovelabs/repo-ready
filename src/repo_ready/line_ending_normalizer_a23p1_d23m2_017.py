"""Classify and normalize text line endings.

Three line-ending styles are recognised in ``str`` input:

* ``LF``   -- a bare line feed (``"\\n"``).
* ``CRLF`` -- a carriage return followed by a line feed (``"\\r\\n"``).
* ``CR``   -- a bare carriage return (``"\\r"``).

Scanning is left to right and a ``"\\r\\n"`` pair is always one ending, so a
carriage return is never counted twice.  Every function is pure and
deterministic: the same input always yields the same output.

Only the Python standard library is used.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Final, Literal, cast

__all__ = [
    "CLASSIFICATIONS",
    "LINE_ENDINGS",
    "LineEndingCounts",
    "LineEnding",
    "Classification",
    "count_line_endings",
    "classify_line_endings",
    "normalize_line_endings",
]

LineEnding = Literal["LF", "CRLF", "CR"]
Classification = Literal["LF", "CRLF", "CR", "MIXED", "NONE"]

LINE_ENDINGS: Final[tuple[str, ...]] = ("LF", "CRLF", "CR")
CLASSIFICATIONS: Final[tuple[str, ...]] = ("LF", "CRLF", "CR", "MIXED", "NONE")

_LINE_ENDING_TOKENS: Final[dict[str, str]] = {
    "LF": "\n",
    "CRLF": "\r\n",
    "CR": "\r",
}

# Alternation order matters: "\r\n" must be tried before a bare "\r".
_ENDING_RE: Final[re.Pattern[str]] = re.compile(r"\r\n|\r|\n")


@dataclass(frozen=True)
class LineEndingCounts:
    """Number of each line-ending kind found in a text."""

    lf: int
    crlf: int
    cr: int

    @property
    def total(self) -> int:
        return self.lf + self.crlf + self.cr


def _require_text(text: object) -> str:
    if not isinstance(text, str):
        raise TypeError(f"text must be str, not {type(text).__name__}")
    return text


def _require_target(target: object) -> str:
    if not isinstance(target, str):
        raise TypeError(f"target must be str, not {type(target).__name__}")
    normalized = target.upper()
    if normalized not in _LINE_ENDING_TOKENS:
        raise ValueError(
            f"unknown line ending {target!r}; expected one of {', '.join(LINE_ENDINGS)}"
        )
    return normalized


def count_line_endings(text: str) -> LineEndingCounts:
    """Count the LF, CRLF and bare CR line endings in ``text``.

    Raises ``TypeError`` when ``text`` is not a ``str``.
    """
    body = _require_text(text)
    lf = 0
    crlf = 0
    cr = 0
    for match in _ENDING_RE.finditer(body):
        token = match.group(0)
        if token == "\r\n":
            crlf += 1
        elif token == "\r":
            cr += 1
        else:
            lf += 1
    return LineEndingCounts(lf=lf, crlf=crlf, cr=cr)


def classify_line_endings(text: str) -> Classification:
    """Return the line-ending style used by ``text``.

    * ``"NONE"`` when the text has no line endings at all.
    * ``"LF"``, ``"CRLF"`` or ``"CR"`` when exactly one style is used.
    * ``"MIXED"`` when two or more styles are present.

    Raises ``TypeError`` when ``text`` is not a ``str``.
    """
    counts = count_line_endings(text)
    present = [
        style
        for style, n in (("LF", counts.lf), ("CRLF", counts.crlf), ("CR", counts.cr))
        if n
    ]
    if not present:
        return "NONE"
    if len(present) > 1:
        return "MIXED"
    return cast(Classification, present[0])


def normalize_line_endings(text: str, target: str) -> str:
    """Rewrite every line ending in ``text`` to the ``target`` style.

    ``target`` is one of ``"LF"``, ``"CRLF"`` or ``"CR"`` (case-insensitive).
    Text without line endings is returned unchanged.

    Raises ``TypeError`` when ``text`` or ``target`` is not a ``str``, and
    ``ValueError`` when ``target`` is not a known line-ending style.
    """
    body = _require_text(text)
    token = _LINE_ENDING_TOKENS[_require_target(target)]
    return _ENDING_RE.sub(lambda _match: token, body)
