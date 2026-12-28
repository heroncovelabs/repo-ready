"""Deterministic ASCII and Markdown table rendering (variant d28f-085).

``render_table`` turns a sequence of column definitions and rows of plain
cell values into a padded table.  Two styles are supported:

* :attr:`TableStyle.MARKDOWN` -- a GitHub-flavoured pipe table whose separator
  row encodes each column's :class:`Align`.
* :attr:`TableStyle.ASCII` -- a boxed table using ``+``, ``-``, ``=``, ``|``.
  Non-ASCII characters are replaced with ``?`` so the output is pure ASCII.

Cells may be ``str``, ``int``, ``float``, ``bool`` or ``None`` (rendered as an
empty cell).  Text is escaped so that a cell can never break the table:
control characters become visible escapes (``\\n``, ``\\t``, ``\\r``,
``\\xNN``), and Markdown tables also escape ``|`` and ``\\``.  A column may
set ``max_width``; longer cells are truncated to that many output characters,
ending in ``...`` when there is room for it, and escapes are never split.

Ordering is deterministic: rows keep their input order unless ``sort_by`` names
a column.  Sorting is stable and uses a type-ranked key (numbers, then booleans,
then strings, with ``None`` last) so mixed columns never raise.

Validation: wrong types raise :class:`TypeError`; wrong values (empty headers,
non-finite floats, surrogate code points, out-of-range indexes, ragged rows)
raise :class:`ValueError`.  Only the standard library is used.
"""

from __future__ import annotations

import enum
from dataclasses import dataclass
from typing import Any, Optional, Sequence, Union

__all__ = [
    "Align",
    "Cell",
    "Column",
    "MIN_COLUMN_WIDTH",
    "TableStyle",
    "format_cell",
    "render_table",
]

MIN_COLUMN_WIDTH = 3
"""Every column is at least this wide so Markdown alignment markers fit."""

ELLIPSIS = "..."

Cell = Union[str, int, float, bool, None]
_CELL_TYPES = (str, int, float, bool, type(None))


class Align(enum.Enum):
    """Horizontal alignment of a column's cells and header."""

    LEFT = "left"
    RIGHT = "right"
    CENTER = "center"


class TableStyle(enum.Enum):
    """Output dialect of :func:`render_table`."""

    MARKDOWN = "markdown"
    ASCII = "ascii"


@dataclass(frozen=True)
class Column:
    """A table column.

    ``header`` must be a non-empty string.  ``max_width`` is either ``None``
    (no truncation) or an ``int`` of at least 1 counting output characters.
    """

    header: str
    align: Align = Align.LEFT
    max_width: Optional[int] = None

    def __post_init__(self) -> None:
        _check_text(self.header, "header")
        if not self.header:
            raise ValueError("column header must not be empty")
        if not isinstance(self.align, Align):
            raise TypeError("align must be an Align member")
        if self.max_width is not None:
            _check_int(self.max_width, "max_width")
            if self.max_width < 1:
                raise ValueError("max_width must be at least 1")


def format_cell(
    value: Cell,
    *,
    style: TableStyle = TableStyle.MARKDOWN,
    max_width: Optional[int] = None,
) -> str:
    """Return the escaped, optionally truncated text for one cell value."""
    if not isinstance(style, TableStyle):
        raise TypeError("style must be a TableStyle member")
    if max_width is not None:
        _check_int(max_width, "max_width")
        if max_width < 1:
            raise ValueError("max_width must be at least 1")
    _validate_cell(value)
    return "".join(_cell_units(value, style, max_width))


def render_table(
    columns: Sequence[Column],
    rows: Sequence[Sequence[Cell]] = (),
    *,
    style: TableStyle = TableStyle.MARKDOWN,
    sort_by: Optional[int] = None,
    descending: bool = False,
) -> str:
    """Render ``rows`` under ``columns`` as a table string (no trailing newline).

    ``sort_by`` is the zero-based index of a column to sort rows by; ``None``
    keeps input order.  ``descending`` reverses the sort.  Empty ``rows`` give a
    header-only table.  Raises ``TypeError`` for wrong argument types and
    ``ValueError`` for empty column lists, ragged rows or bad values.
    """
    if not isinstance(columns, (list, tuple)):
        raise TypeError("columns must be a list or tuple of Column")
    if not columns:
        raise ValueError("at least one column is required")
    for column in columns:
        if not isinstance(column, Column):
            raise TypeError("every column must be a Column")
    if not isinstance(rows, (list, tuple)):
        raise TypeError("rows must be a list or tuple of rows")
    if not isinstance(style, TableStyle):
        raise TypeError("style must be a TableStyle member")
    if not isinstance(descending, bool):
        raise TypeError("descending must be a bool")
    if sort_by is not None:
        _check_int(sort_by, "sort_by")
        if not 0 <= sort_by < len(columns):
            raise ValueError("sort_by is out of range for the columns")

    checked: list[tuple[Cell, ...]] = []
    for index, row in enumerate(rows):
        if not isinstance(row, (list, tuple)):
            raise TypeError(f"row {index} must be a list or tuple")
        if len(row) != len(columns):
            raise ValueError(
                f"row {index} has {len(row)} cells, expected {len(columns)}"
            )
        for value in row:
            _validate_cell(value)
        checked.append(tuple(row))

    if sort_by is not None:
        checked.sort(key=lambda row: _sort_key(row[sort_by]), reverse=descending)

    headers = [_cell_units(c.header, style, c.max_width) for c in columns]
    body = [
        [_cell_units(value, style, column.max_width)
         for value, column in zip(row, columns)]
        for row in checked
    ]
    widths = [
        max([MIN_COLUMN_WIDTH, _units_len(headers[i])]
            + [_units_len(row[i]) for row in body])
        for i in range(len(columns))
    ]

    if style is TableStyle.MARKDOWN:
        return _render_markdown(columns, headers, body, widths)
    return _render_ascii(columns, headers, body, widths)


# ---------------------------------------------------------------- rendering

def _render_markdown(columns, headers, body, widths) -> str:
    def line(cells: list[list[str]]) -> str:
        parts = [
            _pad(cell, widths[i], columns[i].align)
            for i, cell in enumerate(cells)
        ]
        return "| " + " | ".join(parts) + " |"

    separator = []
    for column, width in zip(columns, widths):
        if column.align is Align.LEFT:
            marker = ":" + "-" * (width - 1)
        elif column.align is Align.RIGHT:
            marker = "-" * (width - 1) + ":"
        else:
            marker = ":" + "-" * (width - 2) + ":"
        separator.append(marker)

    lines = [line(headers), "| " + " | ".join(separator) + " |"]
    lines.extend(line(row) for row in body)
    return "\n".join(lines)


def _render_ascii(columns, headers, body, widths) -> str:
    def line(cells: list[list[str]]) -> str:
        parts = [
            " " + _pad(cell, widths[i], columns[i].align) + " "
            for i, cell in enumerate(cells)
        ]
        return "|" + "|".join(parts) + "|"

    def rule(char: str) -> str:
        return "+" + "+".join(char * (w + 2) for w in widths) + "+"

    lines = [rule("-"), line(headers), rule("=")]
    lines.extend(line(row) for row in body)
    lines.append(rule("-"))
    return "\n".join(lines)


def _pad(units: list[str], width: int, align: Align) -> str:
    text = "".join(units)
    space = width - _units_len(units)
    if align is Align.RIGHT:
        return " " * space + text
    if align is Align.CENTER:
        left = space // 2
        return " " * left + text + " " * (space - left)
    return text + " " * space


# ---------------------------------------------------------------- cell text

def _to_text(value: Cell) -> str:
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        return repr(value)
    return value


def _cell_units(value: Cell, style: TableStyle,
                max_width: Optional[int]) -> list[str]:
    return _truncate(_units(_to_text(value), style), max_width)


def _units(text: str, style: TableStyle) -> list[str]:
    """Split text into escaped output units; an escape is never split."""
    markdown = style is TableStyle.MARKDOWN
    units: list[str] = []
    for char in text:
        code = ord(char)
        if markdown and char == "|":
            units.append("\\|")
        elif markdown and char == "\\":
            units.append("\\\\")
        elif char == "\n":
            units.append("\\n")
        elif char == "\r":
            units.append("\\r")
        elif char == "\t":
            units.append("\\t")
        elif code < 0x20 or code == 0x7F:
            units.append("\\x%02x" % code)
        elif not markdown and code > 0x7E:
            units.append("?")
        else:
            units.append(char)
    return units


def _truncate(units: list[str], max_width: Optional[int]) -> list[str]:
    if max_width is None or _units_len(units) <= max_width:
        return units
    marker = ELLIPSIS if max_width > len(ELLIPSIS) else ""
    budget = max_width - len(marker)
    kept: list[str] = []
    used = 0
    for unit in units:
        if used + len(unit) > budget:
            break
        kept.append(unit)
        used += len(unit)
    if marker:
        kept.append(marker)
    return kept


def _units_len(units: list[str]) -> int:
    return sum(len(unit) for unit in units)


# ---------------------------------------------------------------- validation

def _validate_cell(value: Any) -> None:
    if not isinstance(value, _CELL_TYPES):
        raise TypeError(
            f"unsupported cell type: {type(value).__name__}"
        )
    if isinstance(value, str):
        _check_text(value, "cell")
    elif isinstance(value, float):
        if value != value or value in (float("inf"), float("-inf")):
            raise ValueError("float cells must be finite")
    elif isinstance(value, int) and not isinstance(value, bool):
        try:
            str(value)
        except ValueError as exc:  # int beyond the str() digit limit
            raise ValueError("integer cell is too large to render") from exc


def _check_text(value: Any, name: str) -> None:
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a str")
    for char in value:
        if 0xD800 <= ord(char) <= 0xDFFF:
            raise ValueError(f"{name} contains a surrogate code point")


def _check_int(value: Any, name: str) -> None:
    if not isinstance(value, int) or isinstance(value, bool):
        raise TypeError(f"{name} must be an int")


def _sort_key(value: Cell) -> tuple:
    if value is None:
        return (3, 0)
    if isinstance(value, bool):
        return (1, int(value))
    if isinstance(value, (int, float)):
        return (0, value)
    return (2, value)
