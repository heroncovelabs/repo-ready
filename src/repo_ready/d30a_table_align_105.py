"""Deterministic ASCII and Markdown tables from structured records (variant d30a-105).

``render_table`` turns a sequence of mappings into a table whose column order,
alignment and width limits come from :class:`Column` definitions.  When no
columns are given they are inferred from the records' keys in sorted order, so
the output never depends on dictionary insertion order.

Cell values may be ``str``, ``int``, ``float``, ``bool`` or ``None``.  Tabs,
newlines and carriage returns are escaped as ``\\t``, ``\\n`` and ``\\r``;
any other control character, and the Unicode line and paragraph
separators, are rejected.  Markdown output additionally escapes
backslashes and pipes.  Cells wider than a column's ``max_width`` are truncated
with :data:`ELLIPSIS`, never splitting an escape sequence.  Widths are counted
in code points.  Only the standard library is used.
"""

from __future__ import annotations

import math
import unicodedata
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import Enum

__all__ = [
    "ELLIPSIS",
    "MIN_MAX_WIDTH",
    "Align",
    "CellValue",
    "Column",
    "TableStyle",
    "format_cell",
    "render_table",
]

CellValue = str | int | float | bool | None

ELLIPSIS = "..."
# A truncated cell keeps at least one character before the ellipsis.
MIN_MAX_WIDTH = len(ELLIPSIS) + 1
# Markdown needs three characters for a ``:-:`` alignment marker.
_MARKDOWN_MIN_WIDTH = 3

_CONTROL_ESCAPES = {"\t": "\\t", "\n": "\\n", "\r": "\\r"}
_MARKDOWN_ESCAPES = {"\\": "\\\\", "|": "\\|"}
# Control characters plus the Unicode line and paragraph separators.
_REJECTED_CATEGORIES = frozenset({"Cc", "Zl", "Zp"})


class Align(Enum):
    """Horizontal alignment of a column."""

    LEFT = "left"
    RIGHT = "right"
    CENTER = "center"


class TableStyle(Enum):
    """Output format of :func:`render_table`."""

    ASCII = "ascii"
    MARKDOWN = "markdown"


@dataclass(frozen=True)
class Column:
    """One table column: the record ``key`` it reads and how it is displayed.

    ``header`` defaults to ``key``.  ``max_width`` (at least
    :data:`MIN_MAX_WIDTH`) caps the displayed width of the header and cells.
    """

    key: str
    header: str | None = None
    align: Align = Align.LEFT
    max_width: int | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.key, str):
            raise TypeError("column key must be a str")
        if not self.key:
            raise ValueError("column key must not be empty")
        if self.header is not None and not isinstance(self.header, str):
            raise TypeError("column header must be a str or None")
        if not isinstance(self.align, Align):
            raise TypeError("column align must be an Align member")
        if self.max_width is not None:
            if isinstance(self.max_width, bool) or not isinstance(self.max_width, int):
                raise TypeError("column max_width must be an int or None")
            if self.max_width < MIN_MAX_WIDTH:
                raise ValueError(f"column max_width must be at least {MIN_MAX_WIDTH}")

    @property
    def title(self) -> str:
        """The header text shown for this column."""
        return self.key if self.header is None else self.header


def format_cell(value: CellValue) -> str:
    """Return the unescaped text for a cell ``value``.

    ``None`` becomes an empty string and booleans become ``true``/``false``.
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
            raise ValueError("cell value must be a finite float")
        return repr(value)
    if isinstance(value, str):
        return value
    raise TypeError(f"unsupported cell value type: {type(value).__name__}")


def _escape_tokens(text: str, style: TableStyle) -> list[str]:
    """Split ``text`` into escaped tokens, one per source character."""
    tokens = []
    for char in text:
        if char in _CONTROL_ESCAPES:
            tokens.append(_CONTROL_ESCAPES[char])
        elif unicodedata.category(char) in _REJECTED_CATEGORIES:
            raise ValueError(f"text contains disallowed character {char!r}")
        elif style is TableStyle.MARKDOWN and char in _MARKDOWN_ESCAPES:
            tokens.append(_MARKDOWN_ESCAPES[char])
        else:
            tokens.append(char)
    return tokens


def _fit(text: str, style: TableStyle, max_width: int | None) -> str:
    """Escape ``text`` and truncate it to ``max_width`` with :data:`ELLIPSIS`."""
    tokens = _escape_tokens(text, style)
    escaped = "".join(tokens)
    if max_width is None or len(escaped) <= max_width:
        return escaped
    budget = max_width - len(ELLIPSIS)
    kept: list[str] = []
    used = 0
    for token in tokens:
        if used + len(token) > budget:
            break
        kept.append(token)
        used += len(token)
    return "".join(kept) + ELLIPSIS


def _pad(text: str, width: int, align: Align) -> str:
    gap = width - len(text)
    if align is Align.RIGHT:
        return " " * gap + text
    if align is Align.CENTER:
        left = gap // 2
        return " " * left + text + " " * (gap - left)
    return text + " " * gap


def _normalize_columns(
    columns: Sequence[Column | str] | None, records: Sequence[Mapping[str, CellValue]]
) -> list[Column]:
    if columns is None:
        if not records:
            raise ValueError("columns are required when there are no records")
        return [Column(key) for key in sorted({key for record in records for key in record})]
    if isinstance(columns, str) or not isinstance(columns, Sequence):
        raise TypeError("columns must be a sequence of Column or str")
    normalized = []
    for column in columns:
        if isinstance(column, str):
            column = Column(column)
        elif not isinstance(column, Column):
            raise TypeError("each column must be a Column or str")
        normalized.append(column)
    if not normalized:
        raise ValueError("at least one column is required")
    keys = [column.key for column in normalized]
    if len(set(keys)) != len(keys):
        raise ValueError("column keys must be unique")
    return normalized


def _validate_records(records: object) -> Sequence[Mapping[str, CellValue]]:
    if isinstance(records, (str, bytes)) or not isinstance(records, Sequence):
        raise TypeError("records must be a sequence of mappings")
    for index, record in enumerate(records):
        if not isinstance(record, Mapping):
            raise TypeError(f"record {index} must be a mapping")
        for key in record:
            if not isinstance(key, str):
                raise TypeError(f"record {index} has a non-str key: {key!r}")
    return records


def _sort_key(value: CellValue) -> tuple[int, object]:
    """Order ``None`` first, then numbers, then strings."""
    if value is None:
        return (0, 0)
    if isinstance(value, (int, float)):
        return (1, value)
    return (2, value)


def render_table(
    records: Sequence[Mapping[str, CellValue]],
    columns: Sequence[Column | str] | None = None,
    *,
    style: TableStyle = TableStyle.ASCII,
    sort_by: str | None = None,
    descending: bool = False,
) -> str:
    """Render ``records`` as an ASCII or Markdown table without a trailing newline.

    Every record must provide every column key; extra keys are ignored.  Rows
    keep their input order unless ``sort_by`` names a column, in which case
    they are stably sorted by that column's value.  An empty ``records``
    sequence yields a header-only table.
    """
    records = _validate_records(records)
    cols = _normalize_columns(columns, records)
    if not isinstance(style, TableStyle):
        raise TypeError("style must be a TableStyle member")
    if not isinstance(descending, bool):
        raise TypeError("descending must be a bool")
    if sort_by is not None and sort_by not in {column.key for column in cols}:
        raise ValueError(f"sort_by {sort_by!r} is not a column key")

    rows: list[list[CellValue]] = []
    for index, record in enumerate(records):
        missing = [column.key for column in cols if column.key not in record]
        if missing:
            raise ValueError(f"record {index} is missing keys: {', '.join(missing)}")
        rows.append([record[column.key] for column in cols])
    texts = [[format_cell(value) for value in row] for row in rows]

    if sort_by is not None:
        position = [column.key for column in cols].index(sort_by)
        order = sorted(
            range(len(rows)), key=lambda i: _sort_key(rows[i][position]), reverse=descending
        )
        texts = [texts[i] for i in order]

    headers = [_fit(column.title, style, column.max_width) for column in cols]
    cells = [
        [_fit(text, style, column.max_width) for text, column in zip(row, cols)]
        for row in texts
    ]
    minimum = _MARKDOWN_MIN_WIDTH if style is TableStyle.MARKDOWN else 1
    widths = [
        max([minimum, len(header), *(len(row[i]) for row in cells)])
        for i, header in enumerate(headers)
    ]

    def line(values: list[str], aligns: list[Align]) -> str:
        padded = (_pad(v, w, a) for v, w, a in zip(values, widths, aligns))
        return "| " + " | ".join(padded) + " |"

    aligns = [column.align for column in cols]
    header_line = line(headers, aligns)
    body = [line(row, aligns) for row in cells]
    if style is TableStyle.MARKDOWN:
        return "\n".join([header_line, _markdown_rule(widths, aligns), *body])
    border = "+" + "+".join("-" * (width + 2) for width in widths) + "+"
    return "\n".join([border, header_line, border, *body, border])


def _markdown_rule(widths: list[int], aligns: list[Align]) -> str:
    parts = []
    for width, align in zip(widths, aligns):
        if align is Align.LEFT:
            parts.append(":" + "-" * (width - 1))
        elif align is Align.RIGHT:
            parts.append("-" * (width - 1) + ":")
        else:
            parts.append(":" + "-" * (width - 2) + ":")
    return "| " + " | ".join(parts) + " |"
