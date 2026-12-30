"""Deterministic ASCII/Markdown table rendering (table_align, variant d30a-245).

Records are mappings from column keys to scalar values (``str``, ``int``,
``float``, ``bool`` or ``None``). Each cell is escaped so it always stays on
one line and can never break the table structure, optionally truncated to a
column's ``max_width``, and padded according to the column's alignment.

Output is fully deterministic: the same records, columns and options always
produce byte-identical text.
"""

from __future__ import annotations

import enum
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

__all__ = [
    "Alignment",
    "Column",
    "TableStyle",
    "TRUNCATION_MARKER",
    "MIN_MAX_WIDTH",
    "render_table",
]

TRUNCATION_MARKER = "..."
MIN_MAX_WIDTH = len(TRUNCATION_MARKER) + 1
# A Markdown delimiter cell needs at least three characters (``:-:``).
_MARKDOWN_MIN_WIDTH = 3

_ESCAPES = {"\\": "\\\\", "\n": "\\n", "\r": "\\r", "\t": "\\t"}


class Alignment(enum.Enum):
    LEFT = "left"
    RIGHT = "right"
    CENTER = "center"


class TableStyle(enum.Enum):
    ASCII = "ascii"
    MARKDOWN = "markdown"


@dataclass(frozen=True)
class Column:
    """A table column: which record key to show, and how."""

    key: str
    header: str | None = None
    align: Alignment = Alignment.LEFT
    max_width: int | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.key, str) or not self.key:
            raise ValueError("column key must be a non-empty string")
        if self.header is not None and (not isinstance(self.header, str) or not self.header):
            raise ValueError(f"column {self.key!r}: header must be a non-empty string or None")
        if not isinstance(self.align, Alignment):
            raise TypeError(f"column {self.key!r}: align must be an Alignment")
        if self.max_width is not None:
            if isinstance(self.max_width, bool) or not isinstance(self.max_width, int):
                raise TypeError(f"column {self.key!r}: max_width must be an int or None")
            if self.max_width < MIN_MAX_WIDTH:
                raise ValueError(f"column {self.key!r}: max_width must be >= {MIN_MAX_WIDTH}")

    @property
    def title(self) -> str:
        return self.key if self.header is None else self.header


def _escape_tokens(text: str, style: TableStyle) -> list[str]:
    """Split ``text`` into escaped tokens, one per source character."""
    tokens = []
    for char in text:
        if char in _ESCAPES:
            tokens.append(_ESCAPES[char])
        elif ord(char) < 0x20 or ord(char) == 0x7F:
            tokens.append(f"\\x{ord(char):02x}")
        elif char == "|" and style is TableStyle.MARKDOWN:
            tokens.append("\\|")
        else:
            tokens.append(char)
    return tokens


def _format_cell(text: str, style: TableStyle, max_width: int | None) -> str:
    """Escape ``text`` and truncate it to ``max_width`` without splitting an escape."""
    tokens = _escape_tokens(text, style)
    escaped = "".join(tokens)
    if max_width is None or len(escaped) <= max_width:
        return escaped
    budget = max_width - len(TRUNCATION_MARKER)
    kept: list[str] = []
    used = 0
    for token in tokens:
        if used + len(token) > budget:
            break
        kept.append(token)
        used += len(token)
    return "".join(kept) + TRUNCATION_MARKER


def _stringify(value: object, key: str) -> str:
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"field {key!r}: non-finite float {value!r} is not allowed")
        return repr(value)
    if isinstance(value, str):
        return value
    raise TypeError(f"field {key!r}: unsupported value type {type(value).__name__}")


def _sort_key(value: object) -> tuple[int, object]:
    # None < numbers < strings, so mixed-type columns still sort deterministically.
    if value is None:
        return (0, 0)
    if isinstance(value, (bool, int, float)):
        return (1, value)
    return (2, value)


def _pad(text: str, width: int, align: Alignment) -> str:
    gap = width - len(text)
    if align is Alignment.RIGHT:
        return " " * gap + text
    if align is Alignment.CENTER:
        left = gap // 2
        return " " * left + text + " " * (gap - left)
    return text + " " * gap


def _markdown_delimiter(width: int, align: Alignment) -> str:
    if align is Alignment.RIGHT:
        return "-" * (width - 1) + ":"
    if align is Alignment.CENTER:
        return ":" + "-" * (width - 2) + ":"
    return ":" + "-" * (width - 1)


def _validate_columns(columns: Sequence[Column]) -> None:
    if isinstance(columns, (str, bytes)) or not isinstance(columns, Sequence):
        raise TypeError("columns must be a sequence of Column")
    if not columns:
        raise ValueError("at least one column is required")
    seen: set[str] = set()
    for column in columns:
        if not isinstance(column, Column):
            raise TypeError(f"columns must contain Column instances, got {type(column).__name__}")
        if column.key in seen:
            raise ValueError(f"duplicate column key {column.key!r}")
        seen.add(column.key)


def _validate_records(
    records: Sequence[Mapping[str, object]],
    columns: Sequence[Column],
    missing: str | None,
) -> list[dict[str, object]]:
    if isinstance(records, (str, bytes)) or not isinstance(records, Sequence):
        raise TypeError("records must be a sequence of mappings")
    rows = []
    for index, record in enumerate(records):
        if not isinstance(record, Mapping):
            raise TypeError(f"record {index} must be a mapping, got {type(record).__name__}")
        for key in record:
            if not isinstance(key, str):
                raise TypeError(f"record {index} has non-string key {key!r}")
        row: dict[str, object] = {}
        for column in columns:
            if column.key in record:
                row[column.key] = record[column.key]
            elif missing is None:
                raise ValueError(f"record {index} is missing field {column.key!r}")
            else:
                row[column.key] = missing
        rows.append(row)
    return rows


def render_table(
    records: Sequence[Mapping[str, object]],
    columns: Sequence[Column],
    *,
    style: TableStyle = TableStyle.ASCII,
    sort_by: str | None = None,
    descending: bool = False,
    missing: str | None = None,
) -> str:
    """Render ``records`` as a table with one line per row.

    ``missing`` is the text used for absent fields; when it is ``None`` an
    absent field is an error. ``sort_by`` names a column key to sort on
    (stable, ``None`` < numbers < strings); otherwise input order is kept.
    Extra record keys not named by a column are ignored. The returned text
    has no trailing newline.
    """
    if not isinstance(style, TableStyle):
        raise TypeError("style must be a TableStyle")
    if not isinstance(descending, bool):
        raise TypeError("descending must be a bool")
    if missing is not None and not isinstance(missing, str):
        raise TypeError("missing must be a string or None")
    if sort_by is not None and not isinstance(sort_by, str):
        raise TypeError("sort_by must be a string or None")
    _validate_columns(columns)
    if sort_by is not None and sort_by not in {column.key for column in columns}:
        raise ValueError(f"sort_by {sort_by!r} is not a column key")

    rows = _validate_records(records, columns, missing)
    # Stringify first so unsupported values are rejected before they reach the sort.
    cells = [[_stringify(row[column.key], column.key) for column in columns] for row in rows]
    if sort_by is not None:
        order = sorted(
            range(len(rows)), key=lambda i: _sort_key(rows[i][sort_by]), reverse=descending
        )
        cells = [cells[i] for i in order]

    header = [_format_cell(column.title, style, column.max_width) for column in columns]
    body = [
        [_format_cell(text, style, column.max_width) for text, column in zip(line, columns)]
        for line in cells
    ]
    min_width = _MARKDOWN_MIN_WIDTH if style is TableStyle.MARKDOWN else 1
    widths = [
        max([min_width, len(header[i])] + [len(line[i]) for line in body])
        for i in range(len(columns))
    ]

    def format_row(values: list[str]) -> str:
        padded = (_pad(v, w, c.align) for v, w, c in zip(values, widths, columns))
        return "| " + " | ".join(padded) + " |"

    if style is TableStyle.MARKDOWN:
        delimiter = "| " + " | ".join(
            _markdown_delimiter(w, c.align) for w, c in zip(widths, columns)
        ) + " |"
        lines = [format_row(header), delimiter, *(format_row(line) for line in body)]
    else:
        border = "+" + "+".join("-" * (w + 2) for w in widths) + "+"
        lines = [border, format_row(header), border]
        if body:
            lines.extend(format_row(line) for line in body)
            lines.append(border)
    return "\n".join(lines)
