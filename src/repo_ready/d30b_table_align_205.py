"""Deterministic ASCII and Markdown tables from structured records (d30b-205).

``format_table`` lays out a list or tuple of mappings according to a list or
tuple of :class:`Column` definitions.  Validation is fail-closed: every record
must hold exactly the column keys, and values must be ``str``, ``int``,
finite ``float``, ``bool`` or ``None`` (rendered as an empty cell).  Anything
else raises :class:`TableAlignError`.

In headers and cells a backslash and ``|`` are backslash-escaped, and control,
format, surrogate and line-separator characters are shown as ``\\n``, ``\\r``,
``\\t``, ``\\xNN``, ``\\uNNNN`` or ``\\UNNNNNNNN``.  Other Markdown or HTML
markup is left as written.

``max_width`` limits the escaped text; longer text ends in ``...`` and an
escape sequence is never cut in half.  Widths count code points, so wide or
combining characters may not line up visually.  Only the standard library is
used.
"""

from __future__ import annotations

import math
import unicodedata
from collections.abc import Mapping
from dataclasses import dataclass

__all__ = [
    "ALIGNMENTS",
    "STYLES",
    "TRUNCATION_MARKER",
    "Column",
    "TableAlignError",
    "format_table",
]

ALIGNMENTS = ("left", "center", "right")
STYLES = ("markdown", "ascii")
TRUNCATION_MARKER = "..."
# Narrowest column that still fits a Markdown delimiter such as ``:-:``.
_MIN_COLUMN_WIDTH = 3

_NAMED_ESCAPES = {"\\": "\\\\", "|": "\\|", "\n": "\\n", "\r": "\\r", "\t": "\\t"}
_HIDDEN_CATEGORIES = frozenset({"Cc", "Cf", "Cs", "Zl", "Zp"})
_VALUE_TYPES = (str, int, float, bool, type(None))


class TableAlignError(ValueError):
    """Raised for invalid columns, records or options."""


@dataclass(frozen=True)
class Column:
    """One table column: the record ``key`` and how to show it."""

    key: str
    header: str
    align: str = "left"
    max_width: int | None = None

    def __post_init__(self) -> None:
        for name in ("key", "header"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise TableAlignError(f"column {name} must be a non-empty string")
        if not isinstance(self.align, str) or self.align not in ALIGNMENTS:
            raise TableAlignError(f"align must be one of {', '.join(ALIGNMENTS)}")
        if self.max_width is not None and (
            type(self.max_width) is not int or self.max_width < len(TRUNCATION_MARKER)
        ):
            raise TableAlignError(
                f"max_width must be None or an integer >= {len(TRUNCATION_MARKER)}"
            )


def format_table(
    records: list[Mapping[str, object]] | tuple[Mapping[str, object], ...],
    columns: list[Column] | tuple[Column, ...],
    *,
    style: str = "markdown",
    sort_by: list[str] | tuple[str, ...] = (),
) -> str:
    """Return ``records`` as a table ending in a newline.

    Rows keep their input order unless ``sort_by`` names column keys.  Sorting
    uses the original values, ascending: ``None``, then booleans, then numbers,
    then strings (by code point).  Ties keep their input order.  With no
    records only the header is rendered.
    """
    if not isinstance(style, str) or style not in STYLES:
        raise TableAlignError(f"style must be one of {', '.join(STYLES)}")
    columns = _validate_columns(columns)
    keys = [column.key for column in columns]
    records = _validate_records(records, keys)
    sort_keys = _validate_sort_by(sort_by, keys)
    if sort_keys:
        records = sorted(
            records, key=lambda record: [_sort_value(record[key]) for key in sort_keys]
        )

    header = [_fit(column.header, column.max_width) for column in columns]
    rows = [
        [_fit(_text(record[column.key]), column.max_width) for column in columns]
        for record in records
    ]
    widths = [
        max(_MIN_COLUMN_WIDTH, *(len(row[index]) for row in [header, *rows]))
        for index in range(len(columns))
    ]

    def line(cells: list[str]) -> str:
        padded = (
            _pad(cell, width, column.align)
            for cell, width, column in zip(cells, widths, columns)
        )
        return "| " + " | ".join(padded) + " |"

    if style == "markdown":
        delimiters = [_delimiter(w, c.align) for w, c in zip(widths, columns)]
        lines = [line(header), line(delimiters), *map(line, rows)]
    else:
        border = "+" + "+".join("-" * (width + 2) for width in widths) + "+"
        lines = [border, line(header), border]
        if rows:
            lines += [*map(line, rows), border]
    return "\n".join(lines) + "\n"


def _validate_columns(columns: object) -> list[Column]:
    if not isinstance(columns, (list, tuple)) or not columns:
        raise TableAlignError("columns must be a non-empty list or tuple")
    if not all(isinstance(column, Column) for column in columns):
        raise TableAlignError("every column must be a Column")
    if len({column.key for column in columns}) != len(columns):
        raise TableAlignError("column keys must be unique")
    return list(columns)


def _validate_records(records: object, keys: list[str]) -> list[Mapping[str, object]]:
    if not isinstance(records, (list, tuple)):
        raise TableAlignError("records must be a list or tuple")
    for number, record in enumerate(records):
        if not isinstance(record, Mapping):
            raise TableAlignError(f"record {number} must be a mapping")
        if set(record) != set(keys):
            missing = [key for key in keys if key not in record]
            unknown = sorted(repr(key) for key in record if key not in keys)
            raise TableAlignError(
                f"record {number} has missing keys {missing} "
                f"and unknown keys [{', '.join(unknown)}]"
            )
        for key in keys:
            value = record[key]
            # Exact types: a subclass may override how it prints or compares.
            if type(value) not in _VALUE_TYPES:
                raise TableAlignError(
                    f"record {number} key {key!r} has unsupported type "
                    f"{type(value).__name__}"
                )
            if type(value) is float and not math.isfinite(value):
                raise TableAlignError(f"record {number} key {key!r} is not finite")
    return list(records)


def _validate_sort_by(sort_by: object, keys: list[str]) -> list[str]:
    if not isinstance(sort_by, (list, tuple)):
        raise TableAlignError("sort_by must be a list or tuple of column keys")
    for key in sort_by:
        if not isinstance(key, str) or key not in keys:
            raise TableAlignError(f"unknown sort_by key: {key!r}")
    if len(set(sort_by)) != len(sort_by):
        raise TableAlignError("sort_by keys must be unique")
    return list(sort_by)


def _sort_value(value: object) -> tuple[int, object]:
    if value is None:
        return (0, 0)
    if isinstance(value, bool):
        return (1, value)
    if isinstance(value, str):
        return (3, value)
    return (2, value)


def _text(value: object) -> str:
    if value is None:
        return ""
    try:
        return str(value)
    except ValueError as error:  # integer beyond the interpreter's digit limit
        raise TableAlignError("integer value is too large to render") from error


def _escape_char(char: str) -> str:
    if char in _NAMED_ESCAPES:
        return _NAMED_ESCAPES[char]
    if unicodedata.category(char) not in _HIDDEN_CATEGORIES:
        return char
    code = ord(char)
    if code <= 0xFF:
        return f"\\x{code:02x}"
    if code <= 0xFFFF:
        return f"\\u{code:04x}"
    return f"\\U{code:08x}"


def _fit(text: str, max_width: int | None) -> str:
    """Escape ``text`` and truncate it between escape sequences."""
    pieces = [_escape_char(char) for char in text]
    escaped = "".join(pieces)
    if max_width is None or len(escaped) <= max_width:
        return escaped
    room = max_width - len(TRUNCATION_MARKER)
    kept = ""
    for piece in pieces:
        if len(kept) + len(piece) > room:
            break
        kept += piece
    return kept + TRUNCATION_MARKER


def _pad(text: str, width: int, align: str) -> str:
    if align == "right":
        return text.rjust(width)
    if align == "center":
        left = (width - len(text)) // 2
        return (" " * left + text).ljust(width)
    return text.ljust(width)


def _delimiter(width: int, align: str) -> str:
    start = "" if align == "right" else ":"
    end = "" if align == "left" else ":"
    return start + "-" * (width - len(start) - len(end)) + end
