"""Deterministic ASCII and Markdown table rendering (variant d30b-105).

``render_table`` turns a sequence of mapping records into a fixed-width table.
Columns are described by :class:`Column` objects that give the record key,
header text, alignment and an optional maximum cell width.  Output depends only
on the input, so identical input always yields identical text.

Cell text is sanitized before layout: tabs and newlines and other control
characters become spaces.  In ``ASCII`` style any non-ASCII character becomes
``?``.  In ``MARKDOWN`` style backslash, pipe and backtick are backslash-escaped
so they cannot break the table.  Cells longer than their column's ``max_width``
are cut and end in ``...``.

Invalid arguments raise ``TypeError`` when the type is wrong and ``ValueError``
when the value is wrong.  Only the standard library is used.
"""

from __future__ import annotations

import math
import re
import unicodedata
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

__all__ = [
    "ASCII",
    "CENTER",
    "ELLIPSIS",
    "KEY_PATTERN",
    "LEFT",
    "MARKDOWN",
    "MIN_COLUMN_WIDTH",
    "RIGHT",
    "Column",
    "render_table",
]

LEFT = "left"
RIGHT = "right"
CENTER = "center"
_ALIGNMENTS = (LEFT, RIGHT, CENTER)

ASCII = "ascii"
MARKDOWN = "markdown"
_STYLES = (ASCII, MARKDOWN)

ELLIPSIS = "..."
MIN_COLUMN_WIDTH = 3
KEY_PATTERN = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")

_MARKDOWN_ESCAPES = {"\\": "\\\\", "|": "\\|", "`": "\\`"}


def _check_str(name: str, value: object) -> str:
    if type(value) is not str:
        raise TypeError(f"{name} must be a str, got {type(value).__name__}")
    return value


@dataclass(frozen=True)
class Column:
    """One table column: record ``key``, displayed ``header``, ``align`` and ``max_width``."""

    key: str
    header: str
    align: str = LEFT
    max_width: int | None = None

    def __post_init__(self) -> None:
        _check_str("key", self.key)
        if KEY_PATTERN.fullmatch(self.key) is None:
            raise ValueError(f"key must be an identifier like 'name', got {self.key!r}")
        _check_str("header", self.header)
        _check_str("align", self.align)
        if self.align not in _ALIGNMENTS:
            raise ValueError(f"align must be one of {_ALIGNMENTS}, got {self.align!r}")
        if self.max_width is not None:
            if type(self.max_width) is not int:
                raise TypeError(
                    f"max_width must be an int or None, got {type(self.max_width).__name__}"
                )
            if self.max_width < MIN_COLUMN_WIDTH:
                raise ValueError(f"max_width must be >= {MIN_COLUMN_WIDTH}, got {self.max_width}")


def _format_value(value: Any) -> str:
    """Return the raw text of one record value before sanitizing."""
    if value is None:
        return ""
    if type(value) is bool:
        return "true" if value else "false"
    if type(value) is int:
        try:
            return str(value)
        except ValueError as exc:  # integers with too many digits
            raise ValueError(f"integer value cannot be formatted: {exc}") from exc
    if type(value) is float:
        if not math.isfinite(value):
            raise ValueError(f"float value must be finite, got {value!r}")
        return repr(value)
    if type(value) is str:
        return value
    raise TypeError(f"unsupported cell value type: {type(value).__name__}")


def _sanitize_char(ch: str, style: str) -> str:
    category = unicodedata.category(ch)
    if category == "Cs":
        raise ValueError(f"lone surrogate U+{ord(ch):04X} cannot be rendered")
    if ch in "\r\n\t" or category == "Cc":
        return " "
    if style == ASCII:
        return ch if ord(ch) < 0x80 else "?"
    return _MARKDOWN_ESCAPES.get(ch, ch)


def _cell_text(raw: str, style: str, max_width: int | None) -> str:
    tokens = [_sanitize_char(ch, style) for ch in raw]
    full = "".join(tokens)
    if max_width is None or len(full) <= max_width:
        return full
    budget = max_width - len(ELLIPSIS)
    kept: list[str] = []
    used = 0
    for token in tokens:
        if used + len(token) > budget:
            break
        kept.append(token)
        used += len(token)
    return "".join(kept) + ELLIPSIS


def _pad(text: str, width: int, align: str) -> str:
    gap = width - len(text)
    if align == RIGHT:
        return " " * gap + text
    if align == CENTER:
        left = gap // 2
        return " " * left + text + " " * (gap - left)
    return text + " " * gap


def _separator(width: int, align: str) -> str:
    if align == RIGHT:
        return "-" * (width - 1) + ":"
    if align == CENTER:
        return ":" + "-" * (width - 2) + ":"
    return ":" + "-" * (width - 1)


def _validate_columns(columns: object) -> tuple[Column, ...]:
    if type(columns) not in (list, tuple):
        raise TypeError(f"columns must be a list or tuple, got {type(columns).__name__}")
    if not columns:
        raise ValueError("at least one column is required")
    seen: set[str] = set()
    for column in columns:
        if not isinstance(column, Column):
            raise TypeError(f"each column must be a Column, got {type(column).__name__}")
        if column.key in seen:
            raise ValueError(f"duplicate column key {column.key!r}")
        seen.add(column.key)
    return tuple(columns)


def _validate_rows(rows: object, columns: tuple[Column, ...]) -> list[dict[str, str]]:
    if type(rows) not in (list, tuple):
        raise TypeError(f"rows must be a list or tuple, got {type(rows).__name__}")
    expected = {column.key for column in columns}
    checked: list[dict[str, str]] = []
    for index, row in enumerate(rows):
        if not isinstance(row, Mapping):
            raise TypeError(f"row {index} must be a mapping, got {type(row).__name__}")
        for key in row:
            if type(key) is not str:
                raise TypeError(f"row {index} has a non-str key {key!r}")
        unknown = sorted(set(row) - expected)
        if unknown:
            raise ValueError(f"row {index} has unknown keys: {unknown}")
        missing = [column.key for column in columns if column.key not in row]
        if missing:
            raise ValueError(f"row {index} is missing keys: {missing}")
        checked.append({column.key: _format_value(row[column.key]) for column in columns})
    return checked


def render_table(
    columns: Sequence[Column],
    rows: Sequence[Mapping[str, Any]],
    *,
    style: str = ASCII,
    sort_by: str | None = None,
) -> str:
    """Render ``rows`` as a table with one line per row and no trailing newline.

    ``style`` is :data:`ASCII` (boxed table) or :data:`MARKDOWN` (pipe table).
    ``sort_by`` names a column key; rows are then ordered by that column's
    formatted text, ties keep input order.  Otherwise rows keep input order.
    """
    checked_columns = _validate_columns(columns)
    _check_str("style", style)
    if style not in _STYLES:
        raise ValueError(f"style must be one of {_STYLES}, got {style!r}")
    if sort_by is not None:
        _check_str("sort_by", sort_by)
        if sort_by not in {column.key for column in checked_columns}:
            raise ValueError(f"sort_by {sort_by!r} is not a column key")
    checked_rows = _validate_rows(rows, checked_columns)
    if sort_by is not None:
        checked_rows.sort(key=lambda record: record[sort_by])

    headers = [
        _cell_text(column.header, style, column.max_width) for column in checked_columns
    ]
    body = [
        [
            _cell_text(record[column.key], style, column.max_width)
            for column in checked_columns
        ]
        for record in checked_rows
    ]
    widths = [
        max([MIN_COLUMN_WIDTH, len(headers[i])] + [len(line[i]) for line in body])
        for i in range(len(checked_columns))
    ]
    aligns = [column.align for column in checked_columns]

    def row_line(cells: list[str], cell_aligns: list[str]) -> str:
        padded = [_pad(cells[i], widths[i], cell_aligns[i]) for i in range(len(cells))]
        return "| " + " | ".join(padded) + " |"

    if style == ASCII:
        border = "+" + "+".join("-" * (w + 2) for w in widths) + "+"
        lines = [border, row_line(headers, aligns), border]
        lines.extend(row_line(line, aligns) for line in body)
        lines.append(border)
    else:
        separators = [_separator(widths[i], aligns[i]) for i in range(len(widths))]
        lines = [
            row_line(headers, aligns),
            "| " + " | ".join(separators) + " |",
        ]
        lines.extend(row_line(line, aligns) for line in body)
    return "\n".join(lines)
