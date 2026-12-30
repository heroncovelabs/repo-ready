"""Deterministic ASCII and Markdown tables from structured records (variant d30a-225).

Each table is described by a sequence of :class:`Column` specs and a sequence of
records (mappings from column key to cell value).  ``render_ascii`` draws a
boxed ``+---+`` table; ``render_markdown`` draws a GitHub-flavored pipe table
whose separator row carries the column alignment.

Cell values may be ``str``, ``int``, finite ``float``, ``bool`` or ``None``.
Text is escaped so every cell stays on one line: backslashes are doubled,
``\\n``, ``\\r`` and ``\\t`` become two-character escapes, and any other
non-printable character becomes ``\\xNN``/``\\uNNNN``/``\\UNNNNNNNN``.  ASCII
tables also escape every non-ASCII character that way, so their output is pure
ASCII and widths are exact; Markdown tables additionally escape ``|``.

A column with ``max_width`` truncates longer cells (and its header) to at most
that many characters, ending in :data:`ELLIPSIS`.  Truncation never splits an
escape sequence.  Records keep their input order unless ``sort_by`` names
columns to sort on; that sort is stable and orders mixed types as
``None < bool < number < str``.  Identical input always yields byte-identical
output.  Only the standard library is used.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal, Union

__all__ = [
    "ALIGNMENTS",
    "ELLIPSIS",
    "MIN_MAX_WIDTH",
    "CellValue",
    "Column",
    "escape_cell",
    "format_value",
    "render_ascii",
    "render_markdown",
]

CellValue = Union[str, int, float, bool, None]
Alignment = Literal["left", "center", "right"]
TableFormat = Literal["ascii", "markdown"]

ALIGNMENTS: frozenset[str] = frozenset({"left", "center", "right"})
ELLIPSIS = "..."
MIN_MAX_WIDTH = len(ELLIPSIS) + 1
# A Markdown separator cell needs room for ``:-:``.
_MARKDOWN_MIN_WIDTH = 3
_NAMED_ESCAPES = {"\\": "\\\\", "\n": "\\n", "\r": "\\r", "\t": "\\t"}


@dataclass(frozen=True)
class Column:
    """One table column: the record ``key`` it shows and how to lay it out.

    ``header`` defaults to ``key``.  ``max_width`` (``None`` for unlimited)
    must be at least :data:`MIN_MAX_WIDTH`.
    """

    key: str
    header: str | None = None
    align: Alignment = "left"
    max_width: int | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.key, str):
            raise TypeError("column key must be a str")
        if not self.key:
            raise ValueError("column key must not be empty")
        if self.header is not None:
            if not isinstance(self.header, str):
                raise TypeError("column header must be a str or None")
            if not self.header:
                raise ValueError("column header must not be empty")
        if not isinstance(self.align, str) or self.align not in ALIGNMENTS:
            raise ValueError(f"column align must be one of {sorted(ALIGNMENTS)}, got {self.align!r}")
        if self.max_width is not None:
            if isinstance(self.max_width, bool) or not isinstance(self.max_width, int):
                raise TypeError("column max_width must be an int or None")
            if self.max_width < MIN_MAX_WIDTH:
                raise ValueError(f"column max_width must be at least {MIN_MAX_WIDTH}, got {self.max_width}")

    @property
    def title(self) -> str:
        """The header text shown for this column."""
        return self.key if self.header is None else self.header


def format_value(value: CellValue) -> str:
    """Return the unescaped text for one cell value.

    ``None`` is empty, booleans are ``true``/``false``, numbers use ``repr``.
    Raises ``TypeError`` for unsupported types and ``ValueError`` for NaN or
    infinite floats.
    """
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"cell value must be a finite number, got {value!r}")
        return repr(value)
    if isinstance(value, str):
        return value
    raise TypeError(f"unsupported cell value type: {type(value).__name__}")


def _escape_char(char: str, fmt: TableFormat) -> str:
    named = _NAMED_ESCAPES.get(char)
    if named is not None:
        return named
    if fmt == "markdown" and char == "|":
        return "\\|"
    if char.isprintable() and (fmt == "markdown" or char.isascii()):
        return char
    code = ord(char)
    if code <= 0xFF:
        return f"\\x{code:02x}"
    if code <= 0xFFFF:
        return f"\\u{code:04x}"
    return f"\\U{code:08x}"


def _check_format(fmt: str) -> None:
    if fmt not in ("ascii", "markdown"):
        raise ValueError(f"table format must be 'ascii' or 'markdown', got {fmt!r}")


def escape_cell(text: str, fmt: TableFormat, max_width: int | None = None) -> str:
    """Escape ``text`` for a ``fmt`` table and truncate it to ``max_width``.

    A truncated result ends in :data:`ELLIPSIS` and never ends mid-escape, so
    it may be shorter than ``max_width``.
    """
    if not isinstance(text, str):
        raise TypeError("text must be a str")
    _check_format(fmt)
    if max_width is not None and (isinstance(max_width, bool) or not isinstance(max_width, int)):
        raise TypeError("max_width must be an int or None")
    if max_width is not None and max_width < MIN_MAX_WIDTH:
        raise ValueError(f"max_width must be at least {MIN_MAX_WIDTH}, got {max_width}")
    pieces = [_escape_char(char, fmt) for char in text]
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


def _sort_key(value: CellValue) -> tuple[int, CellValue]:
    if value is None:
        return (0, 0)
    if isinstance(value, bool):
        return (1, value)
    if isinstance(value, (int, float)):
        return (2, value)
    return (3, value)


def _validate_columns(columns: Sequence[Column]) -> tuple[Column, ...]:
    if isinstance(columns, (str, bytes)) or not isinstance(columns, Sequence):
        raise TypeError("columns must be a sequence of Column")
    if not columns:
        raise ValueError("columns must not be empty")
    seen: set[str] = set()
    for column in columns:
        if not isinstance(column, Column):
            raise TypeError(f"columns must contain Column instances, got {type(column).__name__}")
        if column.key in seen:
            raise ValueError(f"duplicate column key {column.key!r}")
        seen.add(column.key)
    return tuple(columns)


def _validate_records(records: Sequence[Mapping[str, CellValue]], keys: tuple[str, ...]) -> list[Mapping[str, CellValue]]:
    if isinstance(records, (str, bytes)) or not isinstance(records, Sequence):
        raise TypeError("records must be a sequence of mappings")
    expected = set(keys)
    for index, record in enumerate(records):
        if not isinstance(record, Mapping):
            raise TypeError(f"record {index} must be a mapping, got {type(record).__name__}")
        for key in record:
            if not isinstance(key, str):
                raise TypeError(f"record {index} has a non-str key {key!r}")
            if key not in expected:
                raise ValueError(f"record {index} has unknown key {key!r}")
        missing = [key for key in keys if key not in record]
        if missing:
            raise ValueError(f"record {index} is missing key {missing[0]!r}")
        for key in keys:
            format_value(record[key])
    return list(records)


def _validate_sort_by(sort_by: Sequence[str], keys: tuple[str, ...]) -> tuple[str, ...]:
    if isinstance(sort_by, (str, bytes)) or not isinstance(sort_by, Sequence):
        raise TypeError("sort_by must be a sequence of column keys")
    seen: set[str] = set()
    for key in sort_by:
        if not isinstance(key, str):
            raise TypeError("sort_by must contain str column keys")
        if key not in keys:
            raise ValueError(f"sort_by names unknown column {key!r}")
        if key in seen:
            raise ValueError(f"sort_by names column {key!r} twice")
        seen.add(key)
    return tuple(sort_by)


def _pad(text: str, width: int, align: str) -> str:
    gap = width - len(text)
    if align == "right":
        return " " * gap + text
    if align == "center":
        left = gap // 2
        return " " * left + text + " " * (gap - left)
    return text + " " * gap


def _row(values: Sequence[str], widths: Sequence[int], columns: Sequence[Column]) -> str:
    padded = (_pad(value, width, column.align) for value, width, column in zip(values, widths, columns))
    return "| " + " | ".join(padded) + " |"


def _build(
    records: Sequence[Mapping[str, CellValue]],
    columns: Sequence[Column],
    sort_by: Sequence[str],
    fmt: TableFormat,
) -> tuple[tuple[Column, ...], list[str], list[list[str]], list[int]]:
    cols = _validate_columns(columns)
    keys = tuple(column.key for column in cols)
    rows = _validate_records(records, keys)
    order = _validate_sort_by(sort_by, keys)
    if order:
        rows.sort(key=lambda record: tuple(_sort_key(record[key]) for key in order))
    headers = [escape_cell(column.title, fmt, column.max_width) for column in cols]
    cells = [
        [escape_cell(format_value(record[column.key]), fmt, column.max_width) for column in cols]
        for record in rows
    ]
    minimum = _MARKDOWN_MIN_WIDTH if fmt == "markdown" else 1
    widths = [
        max([minimum, len(headers[index])] + [len(row[index]) for row in cells])
        for index in range(len(cols))
    ]
    return cols, headers, cells, widths


def render_ascii(
    records: Sequence[Mapping[str, CellValue]],
    columns: Sequence[Column],
    *,
    sort_by: Sequence[str] = (),
) -> str:
    """Render ``records`` as a boxed ASCII table ending in a newline.

    Every record must have exactly the column keys.  With no records the table
    still shows its header.
    """
    cols, headers, cells, widths = _build(records, columns, sort_by, "ascii")
    border = "+" + "+".join("-" * (width + 2) for width in widths) + "+"
    lines = [border, _row(headers, widths, cols), border]
    lines.extend(_row(row, widths, cols) for row in cells)
    if cells:
        lines.append(border)
    return "\n".join(lines) + "\n"


def _separator(width: int, align: str) -> str:
    if align == "right":
        return "-" * (width - 1) + ":"
    if align == "center":
        return ":" + "-" * (width - 2) + ":"
    return ":" + "-" * (width - 1)


def render_markdown(
    records: Sequence[Mapping[str, CellValue]],
    columns: Sequence[Column],
    *,
    sort_by: Sequence[str] = (),
) -> str:
    """Render ``records`` as a Markdown pipe table ending in a newline.

    Every record must have exactly the column keys.  With no records the table
    still shows its header and separator rows.
    """
    cols, headers, cells, widths = _build(records, columns, sort_by, "markdown")
    separators = [_separator(width, column.align) for width, column in zip(widths, cols)]
    lines = [_row(headers, widths, cols), _row(separators, widths, cols)]
    lines.extend(_row(row, widths, cols) for row in cells)
    return "\n".join(lines) + "\n"
