"""Deterministic ASCII/Markdown table formatting with alignment and truncation.

``render_table`` lays out rows of cell values under a sequence of
:class:`Column` definitions as a GitHub-flavoured Markdown table.  Column
widths come from the rendered cell text, so identical input always produces
byte-identical output.

Cell text is escaped for Markdown: ``|`` becomes ``\\|``, backslashes are
doubled, and line breaks and tabs become single spaces.  Other non-printable
characters are rejected.  ``max_width`` truncates escaped text with ``...``
without ever splitting an escape sequence.

Validation is strict: wrong types raise :class:`TypeError`, bad values such as
short rows or out-of-range widths raise :class:`ValueError`.  Only the standard
library is used.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from enum import Enum

__all__ = [
    "Align",
    "Cell",
    "Column",
    "ELLIPSIS",
    "MIN_COLUMN_WIDTH",
    "format_cell",
    "render_table",
]

ELLIPSIS = "..."
MIN_COLUMN_WIDTH = 3

Cell = str | int | float | bool | None


class Align(Enum):
    """Horizontal alignment of a column."""

    LEFT = "left"
    RIGHT = "right"
    CENTER = "center"


def _check_width(value: object, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int")
    if value < 1:
        raise ValueError(f"{name} must be at least 1")


@dataclass(frozen=True)
class Column:
    """Definition of one table column.

    ``max_width`` caps the rendered width of every cell in the column,
    including the header.  When set it must be at least
    :data:`MIN_COLUMN_WIDTH` so that truncation with :data:`ELLIPSIS` fits.
    """

    header: str
    align: Align = Align.LEFT
    max_width: int | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.header, str):
            raise TypeError("header must be a str")
        if not isinstance(self.align, Align):
            raise TypeError("align must be an Align")
        if self.max_width is not None:
            if isinstance(self.max_width, bool) or not isinstance(self.max_width, int):
                raise TypeError("max_width must be an int or None")
            if self.max_width < MIN_COLUMN_WIDTH:
                raise ValueError(f"max_width must be at least {MIN_COLUMN_WIDTH}")


def _pieces(text: str) -> list[str]:
    """Escape ``text`` into indivisible pieces, one per rendered unit."""
    out: list[str] = []
    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    for ch in normalized:
        if ch == "|":
            out.append("\\|")
        elif ch == "\\":
            out.append("\\\\")
        elif ch in "\n\t":
            out.append(" ")
        elif ch.isprintable():
            out.append(ch)
        else:
            raise ValueError(f"non-printable character {ch!r} is not allowed")
    return out


def format_cell(value: str, max_width: int | None = None) -> str:
    """Escape ``value`` for Markdown and truncate it to ``max_width`` characters.

    Truncation keeps whole pieces only and appends :data:`ELLIPSIS` when the
    width allows it.  ``max_width`` of ``None`` means no truncation.
    """
    if not isinstance(value, str):
        raise TypeError("value must be a str")
    if max_width is not None:
        _check_width(max_width, "max_width")
    pieces = _pieces(value)
    text = "".join(pieces)
    if max_width is None or len(text) <= max_width:
        return text
    suffix = ELLIPSIS if max_width >= len(ELLIPSIS) else ""
    budget = max_width - len(suffix)
    kept: list[str] = []
    used = 0
    for piece in pieces:
        if used + len(piece) > budget:
            break
        kept.append(piece)
        used += len(piece)
    return "".join(kept) + suffix


def _to_text(value: Cell) -> str:
    if value is None:
        return ""
    if isinstance(value, (str, bool, int, float)):
        return str(value)
    raise TypeError(f"unsupported cell type: {type(value).__name__}")


def render_table(
    columns: Sequence[Column],
    rows: Sequence[Sequence[Cell]],
    sort_by: int | None = None,
) -> str:
    """Render ``rows`` as an aligned Markdown table.

    ``None`` cells render as empty text.  When ``sort_by`` is given, rows are
    stably sorted by the text of that column index before rendering.  The
    result has no trailing newline.
    """
    if isinstance(columns, (str, bytes)) or not isinstance(columns, Sequence):
        raise TypeError("columns must be a sequence of Column")
    if not columns:
        raise ValueError("at least one column is required")
    for column in columns:
        if not isinstance(column, Column):
            raise TypeError("columns must contain only Column instances")
    if isinstance(rows, (str, bytes)) or not isinstance(rows, Sequence):
        raise TypeError("rows must be a sequence of rows")

    texts: list[list[str]] = []
    for index, row in enumerate(rows):
        if isinstance(row, (str, bytes)) or not isinstance(row, Sequence):
            raise TypeError(f"row {index} must be a sequence of cells")
        if len(row) != len(columns):
            raise ValueError(
                f"row {index} has {len(row)} cells, expected {len(columns)}"
            )
        texts.append([_to_text(cell) for cell in row])

    if sort_by is not None:
        if isinstance(sort_by, bool) or not isinstance(sort_by, int):
            raise TypeError("sort_by must be an int or None")
        if not 0 <= sort_by < len(columns):
            raise ValueError(f"sort_by {sort_by} is out of range")
        texts.sort(key=lambda cells: cells[sort_by])

    headers = [format_cell(c.header, c.max_width) for c in columns]
    body = [
        [format_cell(text, c.max_width) for c, text in zip(columns, cells)]
        for cells in texts
    ]

    widths = []
    for i in range(len(columns)):
        widths.append(
            max([MIN_COLUMN_WIDTH, len(headers[i])] + [len(r[i]) for r in body])
        )

    def pad(text: str, column: Column, width: int) -> str:
        if column.align is Align.RIGHT:
            return text.rjust(width)
        if column.align is Align.CENTER:
            return text.center(width)
        return text.ljust(width)

    def separator(column: Column, width: int) -> str:
        if column.align is Align.RIGHT:
            return "-" * (width - 1) + ":"
        if column.align is Align.CENTER:
            return ":" + "-" * (width - 2) + ":"
        return ":" + "-" * (width - 1)

    def line(cells: list[str]) -> str:
        return "| " + " | ".join(cells) + " |"

    lines = [
        line([pad(headers[i], c, widths[i]) for i, c in enumerate(columns)]),
        line([separator(c, widths[i]) for i, c in enumerate(columns)]),
    ]
    for r in body:
        lines.append(
            line([pad(r[i], c, widths[i]) for i, c in enumerate(columns)])
        )
    return "\n".join(lines)
