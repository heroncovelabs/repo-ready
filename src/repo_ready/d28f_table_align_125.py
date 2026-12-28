"""Deterministic ASCII and Markdown tables from structured records (variant d28f-125).

``format_table`` renders a list of records (mappings) using a list of
:class:`Column` definitions, which fix the column order, headers, alignment and
optional maximum width.  Rows keep their input order unless ``sort_by`` is
given.

Validation is fail-closed: each record must hold exactly the column keys, and
each value must be ``None`` (an empty cell), ``str``, ``bool``, ``int`` or a
finite ``float``.  Anything else raises :class:`TableError`.

Cells are escaped in both styles: ``\\`` becomes ``\\\\``, ``|`` becomes
``\\|``, newline, carriage return and tab become ``\\n``, ``\\r`` and ``\\t``,
and other non-printable characters become ``\\xNN``, ``\\uNNNN`` or
``\\UNNNNNNNN``.  Widths are measured after escaping, counting East Asian wide
characters as two columns and combining marks as zero.  Truncated cells end in
``...`` and never split an escape sequence.  Only the standard library is used.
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
# Narrowest column that can hold every Markdown separator (``:-:``).
_MIN_WIDTH = 3

_ESCAPES = {"\\": "\\\\", "|": "\\|", "\n": "\\n", "\r": "\\r", "\t": "\\t"}

CellValue = str | int | float | bool | None


class TableError(ValueError):
    """Raised for any invalid column, record or option."""


@dataclass(frozen=True)
class Column:
    """One table column.

    ``key`` selects the record value and is the header when ``header`` is
    ``None``.  ``max_width`` limits the header and cells alike; it must be at
    least ``len(ELLIPSIS)``, and ``None`` means unlimited.
    """

    key: str
    header: str | None = None
    align: str = "left"
    max_width: int | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.key, str) or not self.key:
            raise TableError("column key must be a non-empty string")
        if self.header is not None and (not isinstance(self.header, str) or not self.header):
            raise TableError("column header must be a non-empty string or None")
        if not isinstance(self.align, str) or self.align not in ALIGNMENTS:
            raise TableError(f"column align must be one of {ALIGNMENTS}")
        if self.max_width is not None and (
            type(self.max_width) is not int or self.max_width < len(ELLIPSIS)
        ):
            raise TableError(f"column max_width must be None or an integer >= {len(ELLIPSIS)}")


def format_table(
    records: Sequence[Mapping[str, CellValue]],
    columns: Sequence[Column],
    *,
    style: str = "ascii",
    sort_by: Sequence[str] = (),
    descending: bool = False,
) -> str:
    """Render ``records`` as a table ending in a newline.

    ``records`` and ``columns`` must be lists or other sequences; with no
    records only the header is rendered.  ``sort_by`` lists column keys, most
    significant first.  Values sort as ``None``, then booleans, numbers and
    strings (by code point), using the original rather than the displayed
    value.  Ties keep their input order, also when ``descending``.

    Raises :class:`TableError` for invalid input.
    """
    _require_sequence(columns, "columns")
    _require_sequence(records, "records")
    if not columns:
        raise TableError("columns must not be empty")
    if not all(isinstance(column, Column) for column in columns):
        raise TableError("every column must be a Column")
    keys = [column.key for column in columns]
    if len(set(keys)) != len(keys):
        raise TableError("column keys must be unique")
    if not isinstance(style, str) or style not in STYLES:
        raise TableError(f"style must be one of {STYLES}")
    _require_sequence(sort_by, "sort_by")
    if not all(isinstance(key, str) and key in keys for key in sort_by):
        raise TableError("sort_by must only name column keys")
    if len(set(sort_by)) != len(sort_by):
        raise TableError("sort_by keys must be unique")
    if not isinstance(descending, bool):
        raise TableError("descending must be a bool")
    if descending and not sort_by:
        raise TableError("descending requires sort_by")

    rows = [_validate_record(record, keys, index) for index, record in enumerate(records)]
    if sort_by:
        rows.sort(key=lambda row: [_sort_key(row[key]) for key in sort_by], reverse=descending)

    header = [
        _cell(column.key if column.header is None else column.header, column.max_width)
        for column in columns
    ]
    body = [[_cell(row[column.key], column.max_width) for column in columns] for row in rows]
    widths = [
        max(_MIN_WIDTH, *(_width(line[i]) for line in (header, *body)))
        for i in range(len(columns))
    ]

    def render(cells: list[str]) -> str:
        padded = (
            _pad(cell, width, column.align)
            for cell, width, column in zip(cells, widths, columns)
        )
        return "| " + " | ".join(padded) + " |"

    if style == "markdown":
        rule = "| " + " | ".join(
            _markdown_rule(width, column.align) for width, column in zip(widths, columns)
        ) + " |"
        lines = [render(header), rule, *map(render, body)]
    else:
        border = "+" + "+".join("-" * (width + 2) for width in widths) + "+"
        lines = [border, render(header), border]
        if body:
            lines += [*map(render, body), border]
    return "\n".join(lines) + "\n"


def _require_sequence(value: object, name: str) -> None:
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes, bytearray)):
        raise TableError(f"{name} must be a list or tuple")


def _validate_record(record: object, keys: list[str], index: int) -> dict[str, CellValue]:
    if not isinstance(record, Mapping):
        raise TableError(f"record {index} must be a mapping")
    row = dict(record)
    if row.keys() != set(keys):
        missing = [key for key in keys if key not in row]
        unknown = sorted(repr(key) for key in row if key not in keys)
        raise TableError(f"record {index} has missing keys {missing} and unknown keys {unknown}")
    for key in keys:
        value = row[key]
        if value is not None and type(value) not in (str, bool, int, float):
            raise TableError(f"record {index} key {key!r} has unsupported type {type(value).__name__}")
        if type(value) is float and not math.isfinite(value):
            raise TableError(f"record {index} key {key!r} must be finite")
    return row


def _sort_key(value: CellValue) -> tuple[int, CellValue]:
    if value is None:
        return (0, 0)
    if isinstance(value, bool):
        return (1, value)
    if isinstance(value, str):
        return (3, value)
    return (2, value)


def _escape(char: str) -> str:
    if char in _ESCAPES:
        return _ESCAPES[char]
    if char.isprintable():
        return char
    code = ord(char)
    if code <= 0xFF:
        return f"\\x{code:02x}"
    if code <= 0xFFFF:
        return f"\\u{code:04x}"
    return f"\\U{code:08x}"


def _width(text: str) -> int:
    total = 0
    for char in text:
        if unicodedata.category(char) in ("Mn", "Me"):
            continue
        total += 2 if unicodedata.east_asian_width(char) in ("W", "F") else 1
    return total


def _cell(value: CellValue, max_width: int | None) -> str:
    try:
        text = "" if value is None else str(value)
    except ValueError as error:  # int beyond the interpreter's digit limit
        raise TableError("integer value is too large to render") from error
    parts = [_escape(char) for char in text]
    full = "".join(parts)
    if max_width is None or _width(full) <= max_width:
        return full
    room = max_width - len(ELLIPSIS)
    kept: list[str] = []
    for part in parts:
        room -= _width(part)
        if room < 0:
            break
        kept.append(part)
    return "".join(kept) + ELLIPSIS


def _pad(text: str, width: int, align: str) -> str:
    space = width - _width(text)
    left = {"left": 0, "center": space // 2, "right": space}[align]
    return " " * left + text + " " * (space - left)


def _markdown_rule(width: int, align: str) -> str:
    if align == "left":
        return ":" + "-" * (width - 1)
    if align == "right":
        return "-" * (width - 1) + ":"
    return ":" + "-" * (width - 2) + ":"
