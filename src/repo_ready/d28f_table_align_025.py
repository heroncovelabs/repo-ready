"""Deterministic ASCII/Markdown tables from structured records (variant d28f-025).

``format_table`` renders a sequence of mappings as either a boxed ASCII table
or a GitHub-flavoured Markdown table.  Each :class:`Column` selects a record
key and controls its header, alignment (``left``, ``right`` or ``center``)
and an optional maximum width; longer cells are truncated with
:data:`ELLIPSIS`.

Cell values may be ``None`` (rendered empty), ``bool`` (``true``/``false``),
``int``, finite ``float`` or ``str``; anything else is rejected with
:class:`TableFormatError`.  Newlines, carriage returns and tabs are escaped as
``\\n``, ``\\r`` and ``\\t``; other control characters are rejected.  In
Markdown output ``|`` is escaped as ``\\|`` after truncation, so it never
splits a cell.  Widths are measured in code points.

Output is fully deterministic: when no columns are given, the sorted union of
record keys is used, and ``sort_by`` orders rows stably with missing/``None``
values first, then numbers by value, then text.  Only the standard library is
used.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

__all__ = [
    "ALIGNMENTS",
    "ELLIPSIS",
    "STYLES",
    "Column",
    "TableFormatError",
    "format_cell",
    "format_table",
    "truncate",
]

ALIGNMENTS = ("left", "right", "center")
STYLES = ("ascii", "markdown")
ELLIPSIS = "..."
MARKDOWN_MIN_WIDTH = 3

_ESCAPES = {"\n": "\\n", "\r": "\\r", "\t": "\\t"}

Value = str | int | float | bool | None


class TableFormatError(ValueError):
    """Raised when columns, records or options are invalid."""


@dataclass(frozen=True)
class Column:
    """One table column: the record ``key`` to read and how to display it."""

    key: str
    header: str | None = None
    align: str = "left"
    max_width: int | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.key, str) or not self.key:
            raise TableFormatError("column key must be a non-empty string")
        if self.header is not None and not isinstance(self.header, str):
            raise TableFormatError(f"header for column {self.key!r} must be a string")
        if self.align not in ALIGNMENTS:
            raise TableFormatError(
                f"align for column {self.key!r} must be one of {ALIGNMENTS}, got {self.align!r}"
            )
        if self.max_width is not None and (
            isinstance(self.max_width, bool)
            or not isinstance(self.max_width, int)
            or self.max_width < 1
        ):
            raise TableFormatError(
                f"max_width for column {self.key!r} must be a positive integer or None"
            )

    @property
    def title(self) -> str:
        """The displayed header, defaulting to the key."""
        return self.key if self.header is None else self.header


def truncate(text: str, max_width: int | None) -> str:
    """Shorten ``text`` to at most ``max_width`` code points, ending in :data:`ELLIPSIS`.

    Widths too small to hold the ellipsis are hard-cut instead.
    """
    if max_width is None or len(text) <= max_width:
        return text
    if max_width <= len(ELLIPSIS):
        return text[:max_width]
    return text[: max_width - len(ELLIPSIS)] + ELLIPSIS


def _escape_text(text: str) -> str:
    out = []
    for char in text:
        if char in _ESCAPES:
            out.append(_ESCAPES[char])
        elif ord(char) < 0x20 or ord(char) == 0x7F:
            raise TableFormatError(f"unsupported control character {char!r}")
        else:
            out.append(char)
    return "".join(out)


def format_cell(value: Value) -> str:
    """Render one cell value as escaped single-line text."""
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        if not math.isfinite(value):
            raise TableFormatError(f"non-finite float {value!r} is not supported")
        return repr(value)
    if isinstance(value, str):
        return _escape_text(value)
    raise TableFormatError(f"unsupported cell value type {type(value).__name__}")


def _sort_key(value: Value) -> tuple[int, float | str]:
    if value is None:
        return (0, "")
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return (1, value)
    return (2, format_cell(value))


def _validate_records(records: Sequence[Mapping[str, Value]]) -> None:
    if isinstance(records, (str, bytes)) or not isinstance(records, Sequence):
        raise TableFormatError("records must be a sequence of mappings")
    for index, record in enumerate(records):
        if not isinstance(record, Mapping):
            raise TableFormatError(f"record {index} must be a mapping")
        for key in record:
            if not isinstance(key, str):
                raise TableFormatError(f"record {index} has non-string key {key!r}")


def _resolve_columns(
    columns: Sequence[Column | str] | None, records: Sequence[Mapping[str, Value]]
) -> list[Column]:
    if columns is None:
        return [Column(key) for key in sorted({key for record in records for key in record})]
    if isinstance(columns, (str, bytes)) or not isinstance(columns, Sequence):
        raise TableFormatError("columns must be a sequence of Column or str")
    if not columns:
        raise TableFormatError("at least one column is required")
    resolved = []
    for column in columns:
        if isinstance(column, str):
            column = Column(column)
        elif not isinstance(column, Column):
            raise TableFormatError("columns must be a sequence of Column or str")
        resolved.append(column)
    keys = [column.key for column in resolved]
    if len(set(keys)) != len(keys):
        raise TableFormatError("column keys must be unique")
    return resolved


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


def format_table(
    records: Sequence[Mapping[str, Value]],
    columns: Sequence[Column | str] | None = None,
    *,
    style: str = "ascii",
    sort_by: str | None = None,
) -> str:
    """Render ``records`` as an ASCII or Markdown table without a trailing newline.

    Missing keys render as empty cells and keys not selected by ``columns``
    are ignored.  When columns are inferred and the records have no keys the
    result is ``""``; with columns but no records only the header is rendered.
    """
    if style not in STYLES:
        raise TableFormatError(f"style must be one of {STYLES}, got {style!r}")
    _validate_records(records)
    resolved = _resolve_columns(columns, records)
    if not resolved:
        return ""

    rows = list(records)
    if sort_by is not None:
        if sort_by not in {column.key for column in resolved}:
            raise TableFormatError(f"sort_by {sort_by!r} is not a table column")
        rows.sort(key=lambda record: _sort_key(record.get(sort_by)))

    def render(text: str, column: Column) -> str:
        text = truncate(text, column.max_width)
        return text.replace("|", "\\|") if style == "markdown" else text

    header = [render(_escape_text(column.title), column) for column in resolved]
    body = [
        [render(format_cell(record.get(column.key)), column) for column in resolved]
        for record in rows
    ]
    min_width = MARKDOWN_MIN_WIDTH if style == "markdown" else 1
    widths = [
        max([min_width, len(header[i])] + [len(row[i]) for row in body])
        for i in range(len(resolved))
    ]

    def line(cells: list[str]) -> str:
        padded = (
            _pad(cell, width, column.align)
            for cell, width, column in zip(cells, widths, resolved)
        )
        return "| " + " | ".join(padded) + " |"

    if style == "markdown":
        rule = "| " + " | ".join(
            _markdown_rule(width, column.align) for width, column in zip(widths, resolved)
        ) + " |"
        lines = [line(header), rule] + [line(row) for row in body]
    else:
        border = "+" + "+".join("-" * (width + 2) for width in widths) + "+"
        lines = [border, line(header), border] + [line(row) for row in body] + [border]
    return "\n".join(lines)
