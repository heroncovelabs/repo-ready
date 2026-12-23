"""Classify and normalize text line endings deterministically.

Three line-ending styles are recognised: ``"lf"`` (``\\n``), ``"crlf"``
(``\\r\\n``) and ``"cr"`` (``\\r``).  :func:`classify_line_endings` reports which
style a text uses, returning ``"mixed"`` when more than one style is present and
``"none"`` when the text contains no line endings at all.

:func:`normalize_line_endings` rewrites every line ending to one target style.
Matching is greedy and left to right, so ``\\r\\n`` is always read as a single
CRLF rather than a CR followed by an LF.  The function is pure and idempotent.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Final, Literal

LineEndingStyle = Literal["lf", "crlf", "cr"]
Classification = Literal["lf", "crlf", "cr", "mixed", "none"]

STYLES: Final[tuple[LineEndingStyle, ...]] = ("lf", "crlf", "cr")

_NEWLINE_RE: Final = re.compile(r"\r\n|\r|\n")
_SEQUENCE_BY_STYLE: Final[dict[LineEndingStyle, str]] = {
    "lf": "\n",
    "crlf": "\r\n",
    "cr": "\r",
}
_STYLE_BY_SEQUENCE: Final[dict[str, LineEndingStyle]] = {
    sequence: style for style, sequence in _SEQUENCE_BY_STYLE.items()
}


@dataclass(frozen=True)
class LineEndingCounts:
    """Number of line endings of each style found in a text."""

    lf: int = 0
    crlf: int = 0
    cr: int = 0

    @property
    def total(self) -> int:
        return self.lf + self.crlf + self.cr


def _require_str(value: object, name: str) -> None:
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a string, not {type(value).__name__}")


def count_line_endings(text: str) -> LineEndingCounts:
    """Count the line endings of each style in ``text``."""
    _require_str(text, "text")
    counts: dict[LineEndingStyle, int] = {style: 0 for style in STYLES}
    for match in _NEWLINE_RE.finditer(text):
        counts[_STYLE_BY_SEQUENCE[match.group()]] += 1
    return LineEndingCounts(lf=counts["lf"], crlf=counts["crlf"], cr=counts["cr"])


def classify_line_endings(text: str) -> Classification:
    """Return ``"lf"``, ``"crlf"``, ``"cr"``, ``"mixed"`` or ``"none"``.

    ``"none"`` means the text has no line endings.  ``"mixed"`` means two or
    more styles occur.
    """
    counts = count_line_endings(text)
    present = [style for style in STYLES if getattr(counts, style) > 0]
    if not present:
        return "none"
    if len(present) == 1:
        return present[0]
    return "mixed"


def normalize_line_endings(text: str, target: str) -> str:
    """Return ``text`` with every line ending rewritten to ``target``.

    ``target`` must be one of ``"lf"``, ``"crlf"`` or ``"cr"``.  Raises
    :class:`TypeError` for non-string arguments and :class:`ValueError` for an
    unsupported target style.
    """
    _require_str(text, "text")
    _require_str(target, "target")
    if target not in _SEQUENCE_BY_STYLE:
        raise ValueError(
            f"unsupported target line ending {target!r}; "
            f"expected one of {', '.join(STYLES)}"
        )
    replacement = _SEQUENCE_BY_STYLE[target]  # type: ignore[index]
    return _NEWLINE_RE.sub(replacement, text)
