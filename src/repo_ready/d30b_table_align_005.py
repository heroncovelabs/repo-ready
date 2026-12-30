"""Deterministic ASCII and Markdown table rendering (variant d30b-005).

``render_table`` formats a sequence of records (mappings keyed by column key)
into a Markdown pipe table or an ASCII grid table.  Each column has an
alignment (``left``, ``right`` or ``center``) and an optional ``max_width``
that truncates over-long text with ``...``.  Cell text is escaped so that it
cannot break the table: Markdown escapes backslashes and pipes and turns line
breaks into ``<br>``; ASCII mode writes control characters and non-ASCII
characters as backslash escapes.  Rows keep their input order unless
``sort_by`` names a column, in which case a stable sort by the formatted cell
text is applied.

Errors: a value of the wrong type raises ``TypeError``; a right-typed value
that is out of range, malformed or inconsistent raises ``ValueError``.  Only
the standard library is used and output is byte-identical for identical input.
Widths count Unicode code points, not display columns.
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

__all__ = [
    "ALIGNMENTS",
    "ASCII",
    "ELLIPSIS",
    "MARKDOWN",
    "MIN_COLUMN_WIDTH",
    "STYLES",
    "Column",
    "escape_cell",
    "format_value",
    "render_table",
    "truncate_text",
]

MARKDOWN = "markdown"
ASCII = "ascii"
STYLES = (MARKDOWN, ASCII)
ALIGNMENTS = ("left", "right", "center")
ELLIPSIS = "..."
MIN_COLUMN_WIDTH = 3

_SURROGATE_RE = re.compile(r"[\ud800-\udfff]")
_LINE_BREAK_RE = re.compile(r"\r\n|\r|\n")
_MARKDOWN_CONTROL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_ASCII_ESCAPE_RE = re.compile(r"[\\\x00-\x1f\x7f-\U0010ffff]")
_ASCII_ESCAPES = {"\\": "\\\\", "\n": "\\n", "\r": "\\r", "\t": "\\t"}


def _check_text(value: object, name: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a str, not {type(value).__name__}")
    if _SURROGATE_RE.search(value):
        raise ValueError(f"{name} must not contain surrogate code points")
    return value


def _check_width(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, not {type(value).__name__}")
    if value < 1:
        raise ValueError(f"{name} must be at least 1")
    return value


def _check_style(style: object) -> str:
    if not isinstance(style, str):
        raise TypeError(f"style must be a str, not {type(style).__name__}")
    if style not in STYLES:
        raise ValueError(f"style must be one of {', '.join(STYLES)}")
    return style


@dataclass(frozen=True)
class Column:
    """One table column: record ``key``, displayed ``header``, alignment and width cap."""

    key: str
    header: str
    align: str = "left"
    max_width: int | None = None

    def __post_init__(self) -> None:
        _check_text(self.key, "key")
        if not self.key:
            raise ValueError("key must be a non-empty string")
        _check_text(self.header, "header")
        if not isinstance(self.align, str):
            raise TypeError(f"align must be a str, not {type(self.align).__name__}")
        if self.align not in ALIGNMENTS:
            raise ValueError(f"align must be one of {', '.join(ALIGNMENTS)}")
        if self.max_width is not None:
            _check_width(self.max_width, "max_width")


def format_value(value: Any) -> str:
    """Convert one record value to its plain text.

    ``None`` becomes an empty string, booleans ``true``/``false``, integers and
    strings their text, and finite floats their ``repr``.  Other types raise
    ``TypeError``; NaN and infinities raise ``ValueError``.
    """
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, str):
        return _check_text(value, "value")
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("float values must be finite")
        return repr(value)
    raise TypeError(f"unsupported value type: {type(value).__name__}")


def truncate_text(text: str, width: int) -> str:
    """Return ``text`` limited to ``width`` code points, ending in ``...`` when cut."""
    _check_text(text, "text")
    _check_width(width, "width")
    if len(text) <= width:
        return text
    if width <= len(ELLIPSIS):
        return text[:width]
    return text[: width - len(ELLIPSIS)] + ELLIPSIS


def escape_cell(text: str, style: str = MARKDOWN) -> str:
    """Escape ``text`` so it fits inside one cell of a ``style`` table."""
    _check_text(text, "text")
    _check_style(style)
    if style == MARKDOWN:
        escaped = text.replace("\\", "\\\\").replace("|", "\\|")
        escaped = _LINE_BREAK_RE.sub("<br>", escaped)
        return _MARKDOWN_CONTROL_RE.sub(lambda m: f"&#x{ord(m.group()):02X};", escaped)
    return _ASCII_ESCAPE_RE.sub(_ascii_escape, text)


def _ascii_escape(match: re.Match[str]) -> str:
    char = match.group()
    if char in _ASCII_ESCAPES:
        return _ASCII_ESCAPES[char]
    code = ord(char)
    if code <= 0xFF:
        return f"\\x{code:02x}"
    if code <= 0xFFFF:
        return f"\\u{code:04x}"
    return f"\\U{code:08x}"


def _pad(text: str, width: int, align: str) -> str:
    if align == "right":
        return text.rjust(width)
    if align == "center":
        return text.center(width)
    return text.ljust(width)


def _separator(width: int, align: str) -> str:
    if align == "right":
        return "-" * (width - 1) + ":"
    if align == "center":
        return ":" + "-" * (width - 2) + ":"
    return ":" + "-" * (width - 1)


def _validate_columns(columns: object) -> tuple[Column, ...]:
    if not isinstance(columns, (list, tuple)):
        raise TypeError(f"columns must be a list or tuple, not {type(columns).__name__}")
    if not columns:
        raise ValueError("at least one column is required")
    for column in columns:
        if not isinstance(column, Column):
            raise TypeError(f"columns must hold Column objects, not {type(column).__name__}")
    keys = [column.key for column in columns]
    if len(set(keys)) != len(keys):
        raise ValueError("column keys must be unique")
    return tuple(columns)


def _validate_records(records: object, columns: tuple[Column, ...]) -> list[dict[str, str]]:
    if not isinstance(records, (list, tuple)):
        raise TypeError(f"records must be a list or tuple, not {type(records).__name__}")
    expected = {column.key for column in columns}
    prepared: list[dict[str, str]] = []
    for index, record in enumerate(records):
        if not isinstance(record, Mapping):
            raise TypeError(f"record {index} must be a mapping, not {type(record).__name__}")
        for key in record:
            if not isinstance(key, str):
                raise TypeError(f"record {index} has a non-str key: {type(key).__name__}")
        present = set(record)
        missing = sorted(expected - present)
        if missing:
            raise ValueError(f"record {index} is missing keys: {', '.join(missing)}")
        unknown = sorted(present - expected)
        if unknown:
            raise ValueError(f"record {index} has unknown keys: {', '.join(unknown)}")
        prepared.append({key: format_value(record[key]) for key in expected})
    return prepared


def render_table(
    columns: Sequence[Column],
    records: Sequence[Mapping[str, Any]],
    *,
    style: str = MARKDOWN,
    sort_by: str | None = None,
) -> str:
    """Render ``records`` as a ``style`` table (``"markdown"`` or ``"ascii"``).

    Every record must have exactly the column keys.  Rows keep input order
    unless ``sort_by`` names a column key; then rows are stably sorted by that
    column's formatted text.  The result has no trailing newline.
    """
    checked_columns = _validate_columns(columns)
    checked_style = _check_style(style)
    if sort_by is not None:
        _check_text(sort_by, "sort_by")
        if sort_by not in {column.key for column in checked_columns}:
            raise ValueError(f"sort_by names an unknown column: {sort_by}")
    rows = _validate_records(records, checked_columns)
    if sort_by is not None:
        rows.sort(key=lambda row: row[sort_by])

    def shown(text: str, column: Column) -> str:
        if column.max_width is not None:
            text = truncate_text(text, column.max_width)
        return escape_cell(text, checked_style)

    headers = [shown(column.header, column) for column in checked_columns]
    body = [
        [shown(row[column.key], column) for column in checked_columns] for row in rows
    ]
    widths = [
        max([MIN_COLUMN_WIDTH, len(headers[i])] + [len(cells[i]) for cells in body])
        for i in range(len(checked_columns))
    ]
    aligns = [column.align for column in checked_columns]

    def line(cells: list[str]) -> str:
        padded = [_pad(cell, widths[i], aligns[i]) for i, cell in enumerate(cells)]
        return "| " + " | ".join(padded) + " |"

    if checked_style == MARKDOWN:
        separators = [_separator(widths[i], aligns[i]) for i in range(len(widths))]
        lines = [line(headers), "| " + " | ".join(separators) + " |"]
        lines.extend(line(cells) for cells in body)
    else:
        border = "+" + "+".join("-" * (width + 2) for width in widths) + "+"
        lines = [border, line(headers), border]
        lines.extend(line(cells) for cells in body)
        lines.append(border)
    return "\n".join(lines)
