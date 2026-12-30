"""Format structured records into deterministic ASCII or Markdown tables.

Pure standard library (variant d30b-215).  :func:`render_table` takes a
sequence of mappings and renders one row per record, in input order, using
the given :class:`Column` definitions.  When no columns are given they are
derived from the sorted union of all record keys, so the output never depends
on dict insertion order.

Cell values may be ``str``, ``int``, finite ``float``, ``bool`` or ``None``:

- ``None`` and absent keys render as an empty cell;
- booleans render as ``true`` / ``false``;
- line breaks, tabs and other whitespace control characters become a single
  space, and remaining control characters are escaped as ``\\xNN`` so every
  row stays on one line;
- in Markdown, ``\\`` and ``|`` are backslash-escaped.

A column's ``max_width`` truncates its header and cells to at most that many
characters, ending in ``...`` when there is room for it.  Truncation happens
before Markdown escaping, so escapes may widen a cell.  Widths are counted
in code points; East Asian wide characters are not special-cased.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

__all__ = [
    "ALIGNMENTS",
    "STYLES",
    "Alignment",
    "CellValue",
    "Column",
    "TableStyle",
    "format_cell",
    "render_table",
    "truncate",
]

Alignment = Literal["left", "right", "center"]
TableStyle = Literal["markdown", "ascii"]
CellValue = str | int | float | bool | None

ALIGNMENTS: tuple[str, ...] = ("left", "right", "center")
STYLES: tuple[str, ...] = ("markdown", "ascii")

ELLIPSIS = "..."
# Markdown separators need room for ``:-:``.
_MIN_WIDTH = {"markdown": 3, "ascii": 1}
_WHITESPACE_CONTROLS = "\t\n\r\v\f"


@dataclass(frozen=True)
class Column:
    """One table column; ``header`` defaults to ``key``."""

    key: str
    header: str | None = None
    align: Alignment = "left"
    max_width: int | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.key, str) or not self.key:
            raise ValueError(f"column key must be a non-empty string, got {self.key!r}")
        if self.header is not None and not isinstance(self.header, str):
            raise ValueError(f"column header must be a string, got {self.header!r}")
        if self.align not in ALIGNMENTS:
            raise ValueError(f"column align must be one of {ALIGNMENTS}, got {self.align!r}")
        if self.max_width is not None and (
            isinstance(self.max_width, bool)
            or not isinstance(self.max_width, int)
            or self.max_width < 1
        ):
            raise ValueError(f"column max_width must be a positive integer, got {self.max_width!r}")

    @property
    def title(self) -> str:
        return self.key if self.header is None else self.header


def truncate(text: str, max_width: int | None) -> str:
    """Shorten ``text`` to ``max_width`` characters, marking the cut with ``...``."""
    if max_width is None or len(text) <= max_width:
        return text
    if max_width <= len(ELLIPSIS):
        return text[:max_width]
    return text[: max_width - len(ELLIPSIS)] + ELLIPSIS


def format_cell(value: object) -> str:
    """Return the plain single-line text for a cell value."""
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
        return _single_line(value)
    raise TypeError(f"unsupported cell value type {type(value).__name__}: {value!r}")


def _single_line(text: str) -> str:
    text = text.replace("\r\n", "\n")
    parts = []
    for char in text:
        if char in _WHITESPACE_CONTROLS:
            parts.append(" ")
        elif ord(char) < 0x20 or 0x7F <= ord(char) < 0xA0:
            parts.append(f"\\x{ord(char):02x}")
        else:
            parts.append(char)
    return "".join(parts)


def _escape(text: str, style: str) -> str:
    if style == "markdown":
        return text.replace("\\", "\\\\").replace("|", "\\|")
    return text


def _pad(text: str, width: int, align: str) -> str:
    gap = width - len(text)
    if align == "right":
        return " " * gap + text
    if align == "center":
        left = gap // 2
        return " " * left + text + " " * (gap - left)
    return text + " " * gap


def _normalize_columns(
    columns: Sequence[Column | str] | None, records: Sequence[Mapping[str, object]]
) -> list[Column]:
    if columns is None:
        return [Column(key) for key in sorted({key for record in records for key in record})]
    if isinstance(columns, (str, bytes)) or not isinstance(columns, Sequence):
        raise TypeError("columns must be a sequence of Column or str")
    if not columns:
        raise ValueError("columns must not be empty")
    normalized = []
    for column in columns:
        if isinstance(column, str):
            column = Column(column)
        elif not isinstance(column, Column):
            raise TypeError(f"column must be a Column or str, got {column!r}")
        normalized.append(column)
    keys = [column.key for column in normalized]
    duplicates = sorted({key for key in keys if keys.count(key) > 1})
    if duplicates:
        raise ValueError(f"duplicate column keys: {duplicates}")
    return normalized


def _validate_records(records: object) -> Sequence[Mapping[str, object]]:
    if isinstance(records, (str, bytes)) or not isinstance(records, Sequence):
        raise TypeError("records must be a sequence of mappings")
    for index, record in enumerate(records):
        if not isinstance(record, Mapping):
            raise TypeError(f"record {index} must be a mapping, got {type(record).__name__}")
        for key in record:
            if not isinstance(key, str):
                raise TypeError(f"record {index} has a non-string key: {key!r}")
    return records


def render_table(
    records: Sequence[Mapping[str, CellValue]],
    columns: Sequence[Column | str] | None = None,
    *,
    style: TableStyle = "markdown",
) -> str:
    """Render ``records`` as a table without a trailing newline.

    Returns ``""`` when there are neither records nor columns; with columns
    but no records only the header is rendered.
    """
    if style not in STYLES:
        raise ValueError(f"style must be one of {STYLES}, got {style!r}")
    rows_in = _validate_records(records)
    cols = _normalize_columns(columns, rows_in)
    if not cols:
        return ""

    def cell(text: str, column: Column) -> str:
        return _escape(truncate(text, column.max_width), style)

    header = [cell(_single_line(column.title), column) for column in cols]
    body = []
    for index, record in enumerate(rows_in):
        row = []
        for column in cols:
            try:
                text = format_cell(record.get(column.key))
            except (TypeError, ValueError) as exc:
                raise type(exc)(f"record {index}, column {column.key!r}: {exc}") from None
            row.append(cell(text, column))
        body.append(row)

    widths = [
        max([_MIN_WIDTH[style], len(header[i])] + [len(row[i]) for row in body])
        for i in range(len(cols))
    ]

    def line(cells: list[str]) -> str:
        padded = (_pad(text, width, col.align) for text, width, col in zip(cells, widths, cols))
        return "| " + " | ".join(padded) + " |"

    if style == "markdown":
        lines = [line(header), line([_separator(w, c.align) for w, c in zip(widths, cols)])]
        lines.extend(line(row) for row in body)
    else:
        border = "+" + "+".join("-" * (width + 2) for width in widths) + "+"
        lines = [border, line(header), border.replace("-", "=")]
        lines.extend(line(row) for row in body)
        lines.append(border)
    return "\n".join(lines)


def _separator(width: int, align: str) -> str:
    if align == "right":
        return "-" * (width - 1) + ":"
    if align == "center":
        return ":" + "-" * (width - 2) + ":"
    return ":" + "-" * (width - 1)
