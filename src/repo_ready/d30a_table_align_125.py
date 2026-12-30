"""Deterministic ASCII and Markdown tables from structured records (variant d30a-125).

``render_table`` turns a sequence of mappings into a table.  Each
:class:`Column` names the record key it reads, an optional header, an
:class:`Align` value and an optional ``max_width``.  When no columns are given
they are derived from the record keys in first-seen order, so identical input
always yields byte-identical output.

Cell text is escaped before it is measured: control characters become visible
escapes (``\\n``, ``\\t``, ``\\r``, ``\\xNN``), backslashes are doubled, and in
Markdown the ``|`` separator becomes ``\\|``.  Truncation never splits an
escape sequence and marks cut text with :data:`ELLIPSIS`.

Values must be ``str``, ``int``, ``float`` (finite), ``bool`` or ``None``;
anything else, unknown record keys, and invalid column definitions raise
:class:`TableAlignError`.  Only the standard library is used.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import Enum

__all__ = [
    "ELLIPSIS",
    "Align",
    "Column",
    "TableAlignError",
    "TableStyle",
    "escape_cell",
    "format_value",
    "render_table",
    "truncate_cell",
]

ELLIPSIS = "..."
_MARKDOWN_MIN_WIDTH = 3

Value = str | int | float | bool | None


class TableAlignError(ValueError):
    """Raised for malformed records, columns or rendering options."""


class Align(Enum):
    LEFT = "left"
    RIGHT = "right"
    CENTER = "center"


class TableStyle(Enum):
    ASCII = "ascii"
    MARKDOWN = "markdown"


@dataclass(frozen=True)
class Column:
    """One table column reading ``key`` from every record."""

    key: str
    header: str | None = None
    align: Align = Align.LEFT
    max_width: int | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.key, str) or not self.key:
            raise TableAlignError("column key must be a non-empty string")
        if self.header is not None and not isinstance(self.header, str):
            raise TableAlignError(f"header of column {self.key!r} must be a string or None")
        if not isinstance(self.align, Align):
            raise TableAlignError(f"align of column {self.key!r} must be an Align member")
        if not _is_valid_max_width(self.max_width):
            raise TableAlignError(f"max_width of column {self.key!r} must be a positive integer")

    @property
    def title(self) -> str:
        return self.key if self.header is None else self.header


def format_value(value: object) -> str:
    """Return the canonical text of a cell value."""
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, str):
        return value
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        if not math.isfinite(value):
            raise TableAlignError(f"float cell values must be finite, got {value!r}")
        return repr(value)
    raise TableAlignError(f"unsupported cell value type: {type(value).__name__}")


def _is_valid_max_width(max_width: object) -> bool:
    if max_width is None:
        return True
    return isinstance(max_width, int) and not isinstance(max_width, bool) and max_width >= 1


def _escape_tokens(text: str, style: TableStyle) -> list[str]:
    if not isinstance(text, str):
        raise TableAlignError(f"cell text must be a string, got {type(text).__name__}")
    tokens = []
    for char in text:
        if char == "\\":
            tokens.append("\\\\")
        elif char == "\n":
            tokens.append("\\n")
        elif char == "\t":
            tokens.append("\\t")
        elif char == "\r":
            tokens.append("\\r")
        elif ord(char) < 0x20 or ord(char) == 0x7F:
            tokens.append(f"\\x{ord(char):02x}")
        elif char == "|" and style is TableStyle.MARKDOWN:
            tokens.append("\\|")
        else:
            tokens.append(char)
    return tokens


def escape_cell(text: str, style: TableStyle = TableStyle.ASCII) -> str:
    """Escape ``text`` so it fits on one line of a ``style`` table."""
    return "".join(_escape_tokens(text, _check_style(style)))


def truncate_cell(text: str, max_width: int | None, style: TableStyle = TableStyle.ASCII) -> str:
    """Escape ``text`` and cut it to at most ``max_width`` characters.

    Cut text ends with :data:`ELLIPSIS` when ``max_width`` leaves room for it;
    escape sequences are kept whole, so the result may be shorter than the limit.
    """
    if not _is_valid_max_width(max_width):
        raise TableAlignError("max_width must be a positive integer or None")
    tokens = _escape_tokens(text, _check_style(style))
    escaped = "".join(tokens)
    if max_width is None or len(escaped) <= max_width:
        return escaped
    marker = ELLIPSIS if max_width > len(ELLIPSIS) else ""
    budget = max_width - len(marker)
    kept: list[str] = []
    used = 0
    for token in tokens:
        if used + len(token) > budget:
            break
        kept.append(token)
        used += len(token)
    return "".join(kept) + marker


def _check_style(style: object) -> TableStyle:
    if not isinstance(style, TableStyle):
        raise TableAlignError("style must be a TableStyle member")
    return style


def _check_records(records: object) -> list[Mapping[str, object]]:
    if isinstance(records, (str, bytes)) or not isinstance(records, Sequence):
        raise TableAlignError("records must be a sequence of mappings")
    for index, record in enumerate(records):
        if not isinstance(record, Mapping):
            raise TableAlignError(f"record {index} is not a mapping")
        for key in record:
            if not isinstance(key, str) or not key:
                raise TableAlignError(f"record {index} has a key that is not a non-empty string")
    return list(records)


def _check_columns(columns: object, records: list[Mapping[str, object]]) -> list[Column]:
    if columns is None:
        keys: dict[str, None] = {}
        for record in records:
            keys.update(dict.fromkeys(record))
        return [Column(key) for key in keys]
    if isinstance(columns, (str, bytes)) or not isinstance(columns, Sequence):
        raise TableAlignError("columns must be a sequence of Column objects")
    checked: list[Column] = []
    seen: set[str] = set()
    for column in columns:
        if not isinstance(column, Column):
            raise TableAlignError("columns must be a sequence of Column objects")
        if column.key in seen:
            raise TableAlignError(f"duplicate column key {column.key!r}")
        seen.add(column.key)
        checked.append(column)
    for index, record in enumerate(records):
        unknown = sorted(set(record) - seen)
        if unknown:
            raise TableAlignError(f"record {index} has unknown keys: {', '.join(unknown)}")
    return checked


def _pad(text: str, width: int, align: Align) -> str:
    gap = width - len(text)
    if align is Align.RIGHT:
        return " " * gap + text
    if align is Align.CENTER:
        left = gap // 2
        return " " * left + text + " " * (gap - left)
    return text + " " * gap


def _row(cells: list[str], widths: list[int], columns: list[Column]) -> str:
    padded = (_pad(cell, width, col.align) for cell, width, col in zip(cells, widths, columns))
    return "| " + " | ".join(padded) + " |"


def _markdown_rule(width: int, align: Align) -> str:
    if align is Align.RIGHT:
        return "-" * (width - 1) + ":"
    if align is Align.CENTER:
        return ":" + "-" * (width - 2) + ":"
    return ":" + "-" * (width - 1)


def render_table(
    records: Sequence[Mapping[str, Value]],
    columns: Sequence[Column] | None = None,
    *,
    style: TableStyle = TableStyle.ASCII,
    missing: str = "",
) -> str:
    """Render ``records`` as a ``style`` table and return it without a trailing newline.

    Keys absent from a record are rendered as ``missing``.  With no records and
    no columns the result is the empty string; with columns but no records only
    the header is rendered.
    """
    style = _check_style(style)
    if not isinstance(missing, str):
        raise TableAlignError("missing must be a string")
    rows = _check_records(records)
    cols = _check_columns(columns, rows)
    if not cols:
        return ""

    headers = [truncate_cell(col.title, col.max_width, style) for col in cols]
    body = [
        [
            truncate_cell(
                format_value(record[col.key]) if col.key in record else missing,
                col.max_width,
                style,
            )
            for col in cols
        ]
        for record in rows
    ]
    min_width = _MARKDOWN_MIN_WIDTH if style is TableStyle.MARKDOWN else 1
    widths = [
        max([min_width, len(headers[i])] + [len(row[i]) for row in body])
        for i in range(len(cols))
    ]

    if style is TableStyle.MARKDOWN:
        rule = "| " + " | ".join(_markdown_rule(w, c.align) for w, c in zip(widths, cols)) + " |"
        lines = [_row(headers, widths, cols), rule]
        lines.extend(_row(row, widths, cols) for row in body)
    else:
        border = "+" + "+".join("-" * (w + 2) for w in widths) + "+"
        lines = [border, _row(headers, widths, cols), border]
        lines.extend(_row(row, widths, cols) for row in body)
        if body:
            lines.append(border)
    return "\n".join(lines)
