"""Deterministic ASCII/Markdown tables from structured records (variant d30b-065).

``render_table`` lays out a sequence of mapping records as either a GitHub
Markdown pipe table or a boxed ASCII grid.  Each :class:`Column` names the
record key to read, the header text, the alignment (``left``, ``right`` or
``center``) and an optional maximum width beyond which cells are truncated
with ``...``.

Cell values must be ``str``, ``int``, finite ``float``, ``bool`` or ``None``;
anything else is rejected rather than coerced.  Control characters are
escaped (``\\n``, ``\\t``, ``\\r``, ``\\xNN``) so every row stays on one line,
and in Markdown ``|`` and ``\\`` are backslash-escaped.  Truncation never
splits an escape sequence.  Widths are measured in code points, rows keep
their input order unless ``sort_by`` is given (a stable sort), and identical
input always yields identical output.  Only the standard library is used.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

__all__ = [
    "ALIGNMENTS",
    "ELLIPSIS",
    "MIN_WIDTH",
    "STYLES",
    "Column",
    "escape_cell",
    "format_value",
    "render_table",
]

Alignment = Literal["left", "right", "center"]
Style = Literal["markdown", "ascii"]
CellValue = str | int | float | bool | None

ALIGNMENTS: tuple[str, ...] = ("left", "right", "center")
STYLES: tuple[str, ...] = ("markdown", "ascii")
ELLIPSIS = "..."
# Narrowest column: fits a Markdown ``:-:`` separator and a bare ellipsis.
MIN_WIDTH = 3

_CONTROL_ESCAPES = {"\n": "\\n", "\t": "\\t", "\r": "\\r"}
_MARKDOWN_ESCAPES = {"|": "\\|", "\\": "\\\\"}


@dataclass(frozen=True)
class Column:
    """One table column: record ``key``, display ``header``, ``align`` and ``max_width``.

    ``header`` defaults to ``key``; ``max_width`` of ``None`` means no truncation.
    """

    key: str
    header: str | None = None
    align: Alignment = "left"
    max_width: int | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.key, str) or not self.key:
            raise ValueError("column key must be a non-empty string")
        if self.header is not None and not isinstance(self.header, str):
            raise TypeError(f"column {self.key!r}: header must be a string or None")
        if self.align not in ALIGNMENTS:
            raise ValueError(f"column {self.key!r}: align must be one of {ALIGNMENTS}, got {self.align!r}")
        if self.max_width is not None:
            if isinstance(self.max_width, bool) or not isinstance(self.max_width, int):
                raise TypeError(f"column {self.key!r}: max_width must be an int or None")
            if self.max_width < MIN_WIDTH:
                raise ValueError(f"column {self.key!r}: max_width must be at least {MIN_WIDTH}, got {self.max_width}")

    @property
    def title(self) -> str:
        """Header text shown for the column."""
        return self.key if self.header is None else self.header


def format_value(value: object) -> str:
    """Return the unescaped text for one cell ``value``.

    ``None`` becomes the empty string, booleans ``true``/``false``, floats their
    ``repr``.  Raises ``TypeError`` for unsupported types and ``ValueError``
    for NaN or infinite floats.
    """
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"non-finite float is not allowed: {value!r}")
        return repr(value)
    if isinstance(value, str):
        return value
    raise TypeError(f"unsupported cell type: {type(value).__name__}")


def _escape_tokens(text: str, style: str) -> list[str]:
    """Escape ``text`` one code point at a time so truncation keeps escapes whole."""
    tokens = []
    for char in text:
        if char in _CONTROL_ESCAPES:
            tokens.append(_CONTROL_ESCAPES[char])
        elif ord(char) < 0x20 or ord(char) == 0x7F:
            tokens.append(f"\\x{ord(char):02x}")
        elif style == "markdown" and char in _MARKDOWN_ESCAPES:
            tokens.append(_MARKDOWN_ESCAPES[char])
        else:
            tokens.append(char)
    return tokens


def _check_style(style: object) -> None:
    if style not in STYLES:
        raise ValueError(f"style must be one of {STYLES}, got {style!r}")


def escape_cell(text: str, style: Style = "markdown", max_width: int | None = None) -> str:
    """Escape ``text`` for ``style`` and truncate it to at most ``max_width`` characters."""
    if not isinstance(text, str):
        raise TypeError("text must be a string")
    _check_style(style)
    if max_width is not None and (isinstance(max_width, bool) or not isinstance(max_width, int)):
        raise TypeError("max_width must be an int or None")
    if max_width is not None and max_width < MIN_WIDTH:
        raise ValueError(f"max_width must be at least {MIN_WIDTH}, got {max_width}")
    tokens = _escape_tokens(text, style)
    if max_width is None or sum(len(token) for token in tokens) <= max_width:
        return "".join(tokens)
    budget = max_width - len(ELLIPSIS)
    kept = []
    for token in tokens:
        if len(token) > budget:
            break
        kept.append(token)
        budget -= len(token)
    return "".join(kept) + ELLIPSIS


def _sort_key(value: object) -> tuple[int, object]:
    """Order ``None`` < booleans < numbers < strings, then by value."""
    if value is None:
        return (0, 0)
    if isinstance(value, bool):
        return (1, value)
    if isinstance(value, (int, float)):
        return (2, value)
    return (3, value)


def _pad(text: str, width: int, align: str) -> str:
    gap = width - len(text)
    if align == "right":
        return " " * gap + text
    if align == "center":
        left = gap // 2
        return " " * left + text + " " * (gap - left)
    return text + " " * gap


def _validate_columns(columns: object) -> tuple[Column, ...]:
    if isinstance(columns, (str, bytes)) or not isinstance(columns, Sequence):
        raise TypeError("columns must be a sequence of Column")
    if not columns:
        raise ValueError("at least one column is required")
    seen: set[str] = set()
    for column in columns:
        if not isinstance(column, Column):
            raise TypeError(f"columns must contain Column instances, got {type(column).__name__}")
        if column.key in seen:
            raise ValueError(f"duplicate column key: {column.key!r}")
        seen.add(column.key)
    return tuple(columns)


def _validate_records(records: object, columns: tuple[Column, ...]) -> list[Mapping[str, CellValue]]:
    if isinstance(records, (str, bytes)) or not isinstance(records, Sequence):
        raise TypeError("records must be a sequence of mappings")
    validated = []
    for index, record in enumerate(records):
        if not isinstance(record, Mapping):
            raise TypeError(f"record {index} must be a mapping, got {type(record).__name__}")
        for key in record:
            if not isinstance(key, str):
                raise TypeError(f"record {index} has a non-string key: {key!r}")
        for column in columns:
            if column.key not in record:
                raise ValueError(f"record {index} is missing key {column.key!r}")
            try:
                format_value(record[column.key])
            except (TypeError, ValueError) as exc:
                raise type(exc)(f"record {index}, key {column.key!r}: {exc}") from None
        validated.append(record)
    return validated


def render_table(
    records: Sequence[Mapping[str, CellValue]],
    columns: Sequence[Column],
    *,
    style: Style = "markdown",
    sort_by: str | None = None,
    descending: bool = False,
) -> str:
    """Render ``records`` as a table with one row per record, without a trailing newline.

    Every record must provide every column key (extra keys are ignored).
    ``sort_by`` names a column key to stable-sort rows by; ``descending``
    reverses that order.  With no records only the header (and borders) is
    rendered.
    """
    _check_style(style)
    cols = _validate_columns(columns)
    rows = _validate_records(records, cols)
    if not isinstance(descending, bool):
        raise TypeError("descending must be a bool")
    if sort_by is not None:
        if not isinstance(sort_by, str):
            raise TypeError("sort_by must be a string or None")
        if sort_by not in {column.key for column in cols}:
            raise ValueError(f"sort_by must name a column key, got {sort_by!r}")
        rows.sort(key=lambda record: _sort_key(record[sort_by]), reverse=descending)
    elif descending:
        raise ValueError("descending requires sort_by")

    header = [escape_cell(column.title, style, column.max_width) for column in cols]
    body = [
        [escape_cell(format_value(record[column.key]), style, column.max_width) for column in cols]
        for record in rows
    ]
    widths = [
        max([MIN_WIDTH, len(header[i])] + [len(row[i]) for row in body]) for i in range(len(cols))
    ]

    def line(cells: list[str]) -> str:
        padded = (_pad(cell, widths[i], cols[i].align) for i, cell in enumerate(cells))
        return "| " + " | ".join(padded) + " |"

    if style == "markdown":
        separators = []
        for column, width in zip(cols, widths):
            if column.align == "right":
                separators.append("-" * (width - 1) + ":")
            elif column.align == "center":
                separators.append(":" + "-" * (width - 2) + ":")
            else:
                separators.append(":" + "-" * (width - 1))
        lines = [line(header), "| " + " | ".join(separators) + " |"]
        lines.extend(line(row) for row in body)
    else:
        border = "+" + "+".join("-" * (width + 2) for width in widths) + "+"
        lines = [border, line(header), border]
        if body:
            lines.extend(line(row) for row in body)
            lines.append(border)
    return "\n".join(lines)
