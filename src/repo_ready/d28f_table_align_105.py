"""Deterministic ASCII and Markdown tables from structured records (d28f-105).

``format_table`` renders a list of mappings using an explicit list of
:class:`Column` definitions, which fix the column order, alignment and optional
truncation width.  Every record must hold exactly the column keys, and every
value must be ``None`` (an empty cell), ``str``, ``bool``, ``int`` or a finite
``float``.  Anything else raises :class:`TableError`.

Rows keep their input order unless ``sort_by`` names columns.  Sorting is
stable and ascending: ``None``, then booleans, then numbers, then strings (by
code point).

Cell and header text is escaped so that it cannot break the table: backslashes
and pipes get a backslash, and control, format and line separator characters
become visible escapes such as ``\\n`` or ``\\u2028``.  Markdown output also
escapes inline markup characters.  ``max_width`` limits the escaped text,
never splits an escape, and marks cut text with :data:`ELLIPSIS`.  Widths count
code points, so wide or combining characters may look uneven in a terminal.
"""

from __future__ import annotations

import math
import unicodedata
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

__all__ = ["ALIGNMENTS", "ELLIPSIS", "STYLES", "Column", "TableError", "format_table"]

ALIGNMENTS = ("left", "center", "right")
STYLES = ("ascii", "markdown")
ELLIPSIS = "..."

_ASCII_SPECIAL = frozenset("\\|")
_MARKDOWN_SPECIAL = frozenset("\\|`*_[]<>&~")
_NAMED_ESCAPES = {"\n": "\\n", "\r": "\\r", "\t": "\\t"}

Value = str | int | float | bool | None


class TableError(ValueError):
    """Raised for an invalid column, record or table option."""


@dataclass(frozen=True)
class Column:
    """One table column: the record ``key`` and how to show it.

    ``header`` defaults to ``key``.  ``max_width`` is ``None`` (no limit) or an
    integer of at least ``len(ELLIPSIS)``.
    """

    key: str
    header: str | None = None
    align: str = "left"
    max_width: int | None = None

    def __post_init__(self) -> None:
        if type(self.key) is not str or not self.key:
            raise TableError("column key must be a non-empty string")
        if self.header is not None and (type(self.header) is not str or not self.header):
            raise TableError("column header must be None or a non-empty string")
        if type(self.align) is not str or self.align not in ALIGNMENTS:
            raise TableError(f"column align must be one of {ALIGNMENTS}")
        if self.max_width is not None and (
            type(self.max_width) is not int or self.max_width < len(ELLIPSIS)
        ):
            raise TableError(f"column max_width must be None or an integer >= {len(ELLIPSIS)}")


def format_table(
    records: Sequence[Mapping[str, Value]],
    columns: Sequence[Column],
    *,
    style: str = "ascii",
    sort_by: Sequence[str] = (),
) -> str:
    """Render ``records`` as a table ending in a newline.

    ``records`` and ``columns`` must be lists or tuples.  An empty ``records``
    gives a header-only table; ``columns`` must not be empty.  ``style`` is
    ``"ascii"`` or ``"markdown"``.  Raises :class:`TableError` on invalid input.
    """
    if type(style) is not str or style not in STYLES:
        raise TableError(f"style must be one of {STYLES}")
    keys = _validate_columns(columns)
    _validate_records(records, keys)
    if not isinstance(sort_by, (list, tuple)):
        raise TableError("sort_by must be a list or tuple of column keys")
    for key in sort_by:
        if type(key) is not str or key not in keys:
            raise TableError(f"sort_by names an unknown column: {key!r}")
    if len(set(sort_by)) != len(sort_by):
        raise TableError("sort_by must not repeat a column")

    rows = list(records)
    if sort_by:
        rows.sort(key=lambda record: tuple(_sort_key(record[key]) for key in sort_by))

    special = _MARKDOWN_SPECIAL if style == "markdown" else _ASCII_SPECIAL
    header = [
        _cell(column.key if column.header is None else column.header, column, special)
        for column in columns
    ]
    body = [
        [_cell(record[column.key], column, special) for column in columns] for record in rows
    ]
    # A Markdown separator cell such as ":-:" needs three characters.
    minimum = 3 if style == "markdown" else 1
    widths = [
        max(minimum, *(len(row[index]) for row in [header, *body]))
        for index in range(len(columns))
    ]

    def line(cells: list[str]) -> str:
        padded = (
            _pad(cell, width, column.align)
            for cell, width, column in zip(cells, widths, columns)
        )
        return "| " + " | ".join(padded) + " |"

    if style == "markdown":
        rule = "| " + " | ".join(
            _markdown_rule(width, column.align) for width, column in zip(widths, columns)
        ) + " |"
        lines = [line(header), rule, *map(line, body)]
    else:
        border = "+" + "+".join("-" * (width + 2) for width in widths) + "+"
        lines = [border, line(header), border]
        if body:
            lines += [*map(line, body), border]
    return "\n".join(lines) + "\n"


def _validate_columns(columns: Sequence[Column]) -> list[str]:
    if not isinstance(columns, (list, tuple)) or not columns:
        raise TableError("columns must be a non-empty list or tuple")
    if not all(isinstance(column, Column) for column in columns):
        raise TableError("every column must be a Column")
    keys = [column.key for column in columns]
    if len(set(keys)) != len(keys):
        raise TableError("column keys must be unique")
    return keys


def _validate_records(records: Sequence[Mapping[str, Value]], keys: list[str]) -> None:
    if not isinstance(records, (list, tuple)):
        raise TableError("records must be a list or tuple")
    expected = set(keys)
    for number, record in enumerate(records):
        if not isinstance(record, Mapping):
            raise TableError(f"record {number} must be a mapping")
        found = set(record)
        if found != expected:
            missing = sorted(expected - found)
            unknown = sorted(map(repr, found - expected))
            raise TableError(
                f"record {number} has missing keys {missing} and unknown keys {unknown}"
            )
        for key in keys:
            value = record[key]
            if value is not None and type(value) not in (str, bool, int, float):
                raise TableError(f"record {number} key {key!r} has an unsupported type")
            if type(value) is float and not math.isfinite(value):
                raise TableError(f"record {number} key {key!r} must be finite")


def _sort_key(value: Value) -> tuple[int, Value]:
    if value is None:
        return (0, 0)
    if type(value) is bool:
        return (1, value)
    if type(value) is str:
        return (3, value)
    return (2, value)


def _escape_char(char: str, special: frozenset[str]) -> str:
    if char in special:
        return "\\" + char
    if char in _NAMED_ESCAPES:
        return _NAMED_ESCAPES[char]
    category = unicodedata.category(char)
    if category.startswith("C") or category in ("Zl", "Zp"):
        code = ord(char)
        if code <= 0xFF:
            return f"\\x{code:02x}"
        return f"\\u{code:04x}" if code <= 0xFFFF else f"\\U{code:08x}"
    return char


def _cell(value: Value, column: Column, special: frozenset[str]) -> str:
    if value is None:
        return ""
    try:
        text = str(value)
    except ValueError as error:  # integers beyond the interpreter's digit limit
        raise TableError(f"column {column.key!r} has an integer too large to show") from error
    units = [_escape_char(char, special) for char in text]
    full = "".join(units)
    if column.max_width is None or len(full) <= column.max_width:
        return full
    kept = ""
    for unit in units:
        if len(kept) + len(unit) > column.max_width - len(ELLIPSIS):
            break
        kept += unit
    return kept + ELLIPSIS


def _pad(text: str, width: int, align: str) -> str:
    if align == "right":
        return text.rjust(width)
    if align == "center":
        left = (width - len(text)) // 2
        return " " * left + text + " " * (width - len(text) - left)
    return text.ljust(width)


def _markdown_rule(width: int, align: str) -> str:
    if align == "right":
        return "-" * (width - 1) + ":"
    if align == "center":
        return ":" + "-" * (width - 2) + ":"
    return ":" + "-" * (width - 1)
