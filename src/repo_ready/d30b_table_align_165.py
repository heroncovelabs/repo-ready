"""Deterministic ASCII and Markdown tables from structured records (variant d30b-165).

``render_table`` turns a sequence of mappings into a table with one column per
:class:`Column`.  Each column picks its record key, an optional header, an
alignment (``left``, ``right`` or ``center``) and an optional ``max_width``
after which cells are truncated with :data:`ELLIPSIS`.

Rows keep their input order and columns keep the order they are given in; when
no columns are given, the record keys are used in sorted order.  Cell values
must be ``str``, ``int``, finite ``float``, ``bool`` or ``None``.

Cells are escaped so that every record stays on exactly one table line:
backslashes, tabs, carriage returns and newlines become backslash escapes, and
Markdown tables additionally escape ``|``.  Other control characters are
rejected instead of being silently dropped.  Truncation never splits an
escape sequence.  Widths count code points, so identical input always yields
byte-identical output.  Only the standard library is used.

Every invalid input raises :class:`TableError`, a ``ValueError`` subclass.
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

__all__ = [
    "ALIGNMENTS",
    "ELLIPSIS",
    "MIN_MAX_WIDTH",
    "STYLES",
    "Alignment",
    "Column",
    "Style",
    "TableError",
    "escape_cell",
    "format_value",
    "render_table",
]

Alignment = Literal["left", "right", "center"]
Style = Literal["ascii", "markdown"]

ALIGNMENTS: tuple[str, ...] = ("left", "right", "center")
STYLES: tuple[str, ...] = ("ascii", "markdown")
ELLIPSIS = "..."
MIN_MAX_WIDTH = len(ELLIPSIS)
# GitHub-flavoured Markdown needs at least three characters in a delimiter cell.
MARKDOWN_MIN_WIDTH = 3

_COMMON_ESCAPES = {"\\": "\\\\", "\t": "\\t", "\n": "\\n", "\r": "\\r"}
_STYLE_ESCAPES = {
    "ascii": _COMMON_ESCAPES,
    "markdown": {**_COMMON_ESCAPES, "|": "\\|"},
}
# Control characters without an escape (C0 other than tab/newline/carriage
# return, DEL, C1) and the Unicode line/paragraph separators.
_INVALID_CHAR_RE = re.compile(
    r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f\N{LINE SEPARATOR}\N{PARAGRAPH SEPARATOR}]"
)


class TableError(ValueError):
    """Raised for any invalid table input."""


def _validate_style(style: object) -> str:
    if not isinstance(style, str) or style not in STYLES:
        raise TableError(f"style must be one of {', '.join(STYLES)}")
    return style


def _validate_max_width(max_width: object) -> int | None:
    if max_width is None:
        return None
    if type(max_width) is not int or max_width < MIN_MAX_WIDTH:
        raise TableError(f"max_width must be an integer of at least {MIN_MAX_WIDTH}")
    return max_width


@dataclass(frozen=True)
class Column:
    """One table column: record ``key``, display ``header``, ``align`` and ``max_width``."""

    key: str
    header: str | None = None
    align: Alignment = "left"
    max_width: int | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.key, str) or not self.key:
            raise TableError("column key must be a non-empty string")
        if self.header is not None and (not isinstance(self.header, str) or not self.header):
            raise TableError("column header must be a non-empty string")
        if not isinstance(self.align, str) or self.align not in ALIGNMENTS:
            raise TableError(f"column align must be one of {', '.join(ALIGNMENTS)}")
        _validate_max_width(self.max_width)

    @property
    def label(self) -> str:
        """The header text: ``header`` when given, otherwise ``key``."""
        return self.key if self.header is None else self.header


def format_value(value: object) -> str:
    """Return the text shown for a cell ``value``.

    ``None`` becomes an empty string, booleans ``true``/``false``, integers and
    finite floats their ``repr``; strings are returned unchanged.
    """
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        if not math.isfinite(value):
            raise TableError("float cell values must be finite")
        return repr(value)
    if isinstance(value, str):
        return value
    raise TableError(f"unsupported cell value type: {type(value).__name__}")


def escape_cell(text: str, style: Style = "ascii", max_width: int | None = None) -> str:
    """Escape ``text`` for one cell of a ``style`` table, truncating to ``max_width``.

    A truncated cell ends with :data:`ELLIPSIS` and is never longer than
    ``max_width``; escape sequences are kept whole.
    """
    escapes = _STYLE_ESCAPES[_validate_style(style)]
    max_width = _validate_max_width(max_width)
    if not isinstance(text, str):
        raise TableError("cell text must be a string")
    if _INVALID_CHAR_RE.search(text):
        raise TableError("cell text contains unsupported control characters")
    pieces = [escapes.get(char, char) for char in text]
    if max_width is None or sum(len(piece) for piece in pieces) <= max_width:
        return "".join(pieces)
    budget = max_width - len(ELLIPSIS)
    kept: list[str] = []
    for piece in pieces:
        if len(piece) > budget:
            break
        kept.append(piece)
        budget -= len(piece)
    return "".join(kept) + ELLIPSIS


def _validate_records(records: object) -> list[Mapping[object, object]]:
    if not isinstance(records, Sequence) or isinstance(records, (str, bytes)):
        raise TableError("records must be a list or tuple of mappings")
    for index, record in enumerate(records):
        if not isinstance(record, Mapping):
            raise TableError(f"record {index} must be a mapping")
    return list(records)


def _resolve_columns(
    records: list[Mapping[object, object]], columns: Sequence[Column | str] | None
) -> list[Column]:
    if columns is None:
        if not records:
            raise TableError("columns are required when there are no records")
        keys = set(records[0])
        if not all(isinstance(key, str) for key in keys):
            raise TableError("record keys must be strings")
        for index, record in enumerate(records[1:], start=1):
            if set(record) != keys:
                raise TableError(f"record {index} has different keys than record 0")
        resolved = [Column(key) for key in sorted(keys)]
    else:
        if not isinstance(columns, Sequence) or isinstance(columns, (str, bytes)):
            raise TableError("columns must be a list or tuple")
        resolved = []
        for column in columns:
            if isinstance(column, str):
                column = Column(column)
            elif not isinstance(column, Column):
                raise TableError("each column must be a Column or a string key")
            resolved.append(column)
    if not resolved:
        raise TableError("at least one column is required")
    seen: set[str] = set()
    for column in resolved:
        if column.key in seen:
            raise TableError(f"duplicate column key: {column.key!r}")
        seen.add(column.key)
    return resolved


def _pad(text: str, width: int, align: str) -> str:
    gap = width - len(text)
    if align == "right":
        return " " * gap + text
    if align == "center":
        left = gap // 2
        return " " * left + text + " " * (gap - left)
    return text + " " * gap


def _markdown_delimiter(width: int, align: str) -> str:
    if align == "right":
        return "-" * (width - 1) + ":"
    if align == "center":
        return ":" + "-" * (width - 2) + ":"
    return ":" + "-" * (width - 1)


def render_table(
    records: Sequence[Mapping[str, object]],
    columns: Sequence[Column | str] | None = None,
    *,
    style: Style = "ascii",
) -> str:
    """Render ``records`` as an ``ascii`` grid or a ``markdown`` pipe table.

    ``columns`` lists :class:`Column` objects or plain keys; every record must
    contain every column key (extra keys are ignored).  Without ``columns`` all
    records must share the same string keys, which become columns in sorted
    order.  The result ends with a newline.
    """
    style = _validate_style(style)
    rows = _validate_records(records)
    cols = _resolve_columns(rows, columns)

    header = [escape_cell(col.label, style, col.max_width) for col in cols]
    body: list[list[str]] = []
    for index, row in enumerate(rows):
        cells = []
        for col in cols:
            if col.key not in row:
                raise TableError(f"record {index} is missing column {col.key!r}")
            cells.append(escape_cell(format_value(row[col.key]), style, col.max_width))
        body.append(cells)

    min_width = MARKDOWN_MIN_WIDTH if style == "markdown" else 1
    widths = [
        max([min_width, len(header[i]), *(len(cells[i]) for cells in body)])
        for i in range(len(cols))
    ]
    aligns = [col.align for col in cols]

    def line(cells: list[str]) -> str:
        padded = (_pad(cell, width, align) for cell, width, align in zip(cells, widths, aligns))
        return "| " + " | ".join(padded) + " |"

    if style == "markdown":
        delimiter = "| " + " | ".join(map(_markdown_delimiter, widths, aligns)) + " |"
        lines = [line(header), delimiter, *(line(cells) for cells in body)]
    else:
        border = "+" + "+".join("-" * (width + 2) for width in widths) + "+"
        lines = [border, line(header), border]
        if body:
            lines += [*(line(cells) for cells in body), border]
    return "\n".join(lines) + "\n"
