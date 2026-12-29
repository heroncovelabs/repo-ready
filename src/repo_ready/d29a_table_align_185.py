"""Deterministic ASCII/Markdown table formatting with alignment and escaping.

``format_table`` renders a sequence of :class:`Column` definitions and rows of
scalar cells as either a GitHub-flavoured Markdown table (``style="markdown"``)
or a bordered plain-ASCII grid (``style="ascii"``).

* Column widths are the widest prepared cell, never narrower than
  :data:`MIN_COLUMN_WIDTH`.
* A column may set ``max_width``; longer source text is truncated with
  :data:`ELLIPSIS` (or hard-cut when the limit is smaller than the ellipsis).
* Line breaks and tabs are flattened to single spaces.  Other control
  characters are rejected.  Backslashes and pipes are escaped so a cell can
  never change the table structure.
* Rows keep their input order unless ``sort_by`` names a column, in which
  case a stable sort on the cell text is applied.

Only the standard library is used and identical input always yields
byte-identical output.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from enum import Enum

__all__ = [
    "ELLIPSIS",
    "MIN_COLUMN_WIDTH",
    "STYLES",
    "Alignment",
    "Column",
    "escape_cell",
    "format_table",
    "truncate_text",
]

ELLIPSIS = "..."
MIN_COLUMN_WIDTH = 3
STYLES = ("markdown", "ascii")


class Alignment(Enum):
    """Horizontal alignment of a column's cells."""

    LEFT = "left"
    CENTER = "center"
    RIGHT = "right"


@dataclass(frozen=True)
class Column:
    """Definition of one table column.

    ``max_width`` is the maximum number of source characters shown for a cell
    (``None`` means unlimited).
    """

    header: str
    align: Alignment = Alignment.LEFT
    max_width: int | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.header, str):
            raise TypeError("Column.header must be a str")
        if not isinstance(self.align, Alignment):
            raise TypeError("Column.align must be an Alignment")
        if self.max_width is not None:
            if isinstance(self.max_width, bool) or not isinstance(self.max_width, int):
                raise TypeError("Column.max_width must be an int or None")
            if self.max_width < 1:
                raise ValueError("Column.max_width must be at least 1")


def _cell_text(value: object) -> str:
    """Convert a scalar cell value to its source text."""
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return str(value)
    raise TypeError(f"unsupported cell type: {type(value).__name__}")


def _flatten(text: str) -> str:
    """Replace line breaks and tabs with spaces; reject other control characters."""
    flat = text.replace("\r\n", " ").replace("\r", " ").replace("\n", " ").replace("\t", " ")
    for ch in flat:
        if ord(ch) < 32 or ord(ch) == 127:
            raise ValueError(f"control character {ord(ch):#04x} is not allowed in cells")
    return flat


def truncate_text(text: str, max_width: int | None) -> str:
    """Return ``text`` shortened to at most ``max_width`` characters.

    Text that ends with :data:`ELLIPSIS` when cut.  If ``max_width`` is smaller
    than the ellipsis, the text is hard-cut without it.
    """
    if max_width is None or len(text) <= max_width:
        return text
    if max_width < len(ELLIPSIS):
        return text[:max_width]
    return text[: max_width - len(ELLIPSIS)] + ELLIPSIS


def escape_cell(text: str) -> str:
    """Escape backslashes and pipes so a cell cannot alter the table layout."""
    return text.replace("\\", "\\\\").replace("|", "\\|")


def _prepare(value: object, max_width: int | None) -> str:
    """Flatten, truncate and escape one cell."""
    return escape_cell(truncate_text(_flatten(_cell_text(value)), max_width))


def _pad(text: str, width: int, align: Alignment) -> str:
    gap = width - len(text)
    if align is Alignment.RIGHT:
        return " " * gap + text
    if align is Alignment.CENTER:
        left = gap // 2
        return " " * left + text + " " * (gap - left)
    return text + " " * gap


def _separator(width: int, align: Alignment) -> str:
    if align is Alignment.CENTER:
        return ":" + "-" * (width - 2) + ":"
    if align is Alignment.RIGHT:
        return "-" * (width - 1) + ":"
    return ":" + "-" * (width - 1)


def format_table(
    columns: Sequence[Column],
    rows: Sequence[Sequence[object]],
    *,
    style: str = "markdown",
    sort_by: int | None = None,
) -> str:
    """Render ``rows`` under ``columns`` as a Markdown or ASCII table.

    Args:
        columns: Non-empty sequence of :class:`Column` definitions.
        rows: Sequence of rows; each row must have exactly one cell per column.
            Cells may be ``str``, ``int``, ``float``, ``bool`` or ``None``
            (rendered as an empty cell).
        style: ``"markdown"`` or ``"ascii"``.
        sort_by: Optional column index to stably sort the body rows by.

    Returns:
        The table as a string with lines joined by ``"\\n"`` and no trailing
        newline.

    Raises:
        TypeError: On wrong container, column or cell types.
        ValueError: On empty columns, unknown style, bad ``sort_by``, row
            length mismatch or control characters in cells.
    """
    if isinstance(columns, (str, bytes)) or not isinstance(columns, Sequence):
        raise TypeError("columns must be a sequence of Column")
    if not columns:
        raise ValueError("at least one column is required")
    for column in columns:
        if not isinstance(column, Column):
            raise TypeError("columns must contain only Column instances")
    if style not in STYLES:
        raise ValueError(f"style must be one of {STYLES}, got {style!r}")
    if isinstance(rows, (str, bytes)) or not isinstance(rows, Sequence):
        raise TypeError("rows must be a sequence of rows")
    if sort_by is not None:
        if isinstance(sort_by, bool) or not isinstance(sort_by, int):
            raise TypeError("sort_by must be an int or None")
        if not 0 <= sort_by < len(columns):
            raise ValueError(f"sort_by {sort_by} is out of range for {len(columns)} columns")

    width_count = len(columns)
    raw_rows: list[Sequence[object]] = []
    for index, row in enumerate(rows):
        if isinstance(row, (str, bytes)) or not isinstance(row, Sequence):
            raise TypeError(f"row {index} must be a sequence of cells")
        if len(row) != width_count:
            raise ValueError(
                f"row {index} has {len(row)} cells, expected {width_count}"
            )
        raw_rows.append(row)

    if sort_by is not None:
        raw_rows = sorted(
            raw_rows,
            key=lambda r: _flatten(_cell_text(r[sort_by])),
        )

    headers = [
        _prepare(column.header, column.max_width) for column in columns
    ]
    body = [
        [_prepare(value, column.max_width) for value, column in zip(row, columns)]
        for row in raw_rows
    ]

    widths = [MIN_COLUMN_WIDTH] * width_count
    for line in [headers, *body]:
        for i, cell in enumerate(line):
            widths[i] = max(widths[i], len(cell))

    aligns = [column.align for column in columns]

    def render_row(cells: list[str]) -> str:
        padded = [_pad(c, widths[i], aligns[i]) for i, c in enumerate(cells)]
        return "| " + " | ".join(padded) + " |"

    lines: list[str] = []
    border = ""
    if style == "ascii":
        border = "+" + "+".join("-" * (w + 2) for w in widths) + "+"
        lines.append(border)
    lines.append(render_row(headers))
    if style == "markdown":
        separators = [_separator(widths[i], aligns[i]) for i in range(width_count)]
        lines.append("| " + " | ".join(separators) + " |")
    else:
        lines.append(border)
    lines.extend(render_row(row) for row in body)
    if style == "ascii":
        lines.append(border)
    return "\n".join(lines)
