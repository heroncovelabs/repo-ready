"""Deterministic ASCII/Markdown table formatting (variant d30b-245).

Records are mappings of column key to a scalar value (``str``, ``int``,
``float``, ``bool`` or ``None``). Cells are escaped so that control
characters can never break the table layout, optionally truncated to a
per-column maximum width, and padded according to the column alignment.

Output is fully deterministic: rows keep their input order (or a stable
sort on ``sort_by``), inferred columns are ordered by key, and lines are
joined with ``"\\n"`` without a trailing newline.
"""

from __future__ import annotations

import enum
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

__all__ = [
    "ELLIPSIS",
    "Align",
    "Column",
    "TableError",
    "TableStyle",
    "escape_cell",
    "format_table",
    "truncate",
]

ELLIPSIS = "..."
_MARKDOWN_MIN_WIDTH = 3
_CONTROL_ESCAPES = {"\n": "\\n", "\r": "\\r", "\t": "\\t"}

Scalar = str | int | float | bool | None


class TableError(ValueError):
    """Raised when columns, records or options are malformed."""


class Align(enum.Enum):
    LEFT = "left"
    RIGHT = "right"
    CENTER = "center"


class TableStyle(enum.Enum):
    ASCII = "ascii"
    MARKDOWN = "markdown"


@dataclass(frozen=True)
class Column:
    """A table column: record ``key``, display ``header``, alignment and width cap."""

    key: str
    header: str | None = None
    align: Align = Align.LEFT
    max_width: int | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.key, str) or not self.key:
            raise TableError(f"column key must be a non-empty string, got {self.key!r}")
        if self.header is not None and not isinstance(self.header, str):
            raise TableError(f"column {self.key!r}: header must be a string or None")
        if not isinstance(self.align, Align):
            raise TableError(f"column {self.key!r}: align must be an Align member")
        if self.max_width is not None and (
            isinstance(self.max_width, bool)
            or not isinstance(self.max_width, int)
            or self.max_width < 1
        ):
            raise TableError(
                f"column {self.key!r}: max_width must be a positive integer or None, "
                f"got {self.max_width!r}"
            )

    @property
    def title(self) -> str:
        return self.key if self.header is None else self.header


def escape_cell(text: str, style: TableStyle) -> str:
    """Escape ``text`` so it fits on one line and cannot break ``style`` syntax."""
    if not isinstance(text, str):
        raise TableError(f"cell text must be a string, got {type(text).__name__}")
    if not isinstance(style, TableStyle):
        raise TableError("style must be a TableStyle member")
    escaped = _escape_control(text)
    if style is TableStyle.MARKDOWN:
        escaped = _escape_markdown(escaped)
    return escaped


def _escape_control(text: str) -> str:
    return "".join(_escape_char(char) for char in text)


def _escape_markdown(text: str) -> str:
    return text.replace("\\", "\\\\").replace("|", "\\|")


def _escape_char(char: str) -> str:
    if char in _CONTROL_ESCAPES:
        return _CONTROL_ESCAPES[char]
    code = ord(char)
    if code < 0x20 or code == 0x7F:
        return f"\\x{code:02x}"
    return char


def truncate(text: str, max_width: int) -> str:
    """Shorten ``text`` to at most ``max_width`` characters, marking cuts with ``ELLIPSIS``.

    When ``max_width`` leaves no room for the marker the text is cut hard.
    """
    if not isinstance(text, str):
        raise TableError(f"text must be a string, got {type(text).__name__}")
    if isinstance(max_width, bool) or not isinstance(max_width, int) or max_width < 1:
        raise TableError(f"max_width must be a positive integer, got {max_width!r}")
    if len(text) <= max_width:
        return text
    if max_width <= len(ELLIPSIS):
        return text[:max_width]
    return text[: max_width - len(ELLIPSIS)] + ELLIPSIS


def format_table(
    records: Sequence[Mapping[str, Scalar]],
    columns: Sequence[Column] | None = None,
    *,
    style: TableStyle = TableStyle.ASCII,
    sort_by: str | None = None,
) -> str:
    """Render ``records`` as an ASCII or Markdown table.

    When ``columns`` is omitted they are inferred from the record keys, sorted
    alphabetically. Records may omit a column (rendered as an empty cell) but
    must not contain keys outside ``columns``. With no columns and no records
    the result is the empty string.
    """
    if not isinstance(style, TableStyle):
        raise TableError("style must be a TableStyle member")
    rows = _validate_records(records)
    cols = _resolve_columns(columns, rows)
    if not cols:
        return ""
    keys = [col.key for col in cols]
    for index, row in enumerate(rows):
        unknown = sorted(set(row) - set(keys))
        if unknown:
            raise TableError(f"record {index} has unknown keys: {', '.join(unknown)}")
    if sort_by is not None:
        if sort_by not in keys:
            raise TableError(f"sort_by {sort_by!r} is not a column key")
        rows = sorted(rows, key=lambda row: _sort_key(row.get(sort_by)))

    header = [_render(col.title, col, style) for col in cols]
    body = [[_render(_stringify(row.get(col.key)), col, style) for col in cols] for row in rows]
    min_width = _MARKDOWN_MIN_WIDTH if style is TableStyle.MARKDOWN else 1
    widths = [
        max([min_width, len(header[i])] + [len(line[i]) for line in body])
        for i in range(len(cols))
    ]
    aligns = [col.align for col in cols]

    def row_line(cells: list[str]) -> str:
        padded = (_pad(cell, width, align) for cell, width, align in zip(cells, widths, aligns))
        return "| " + " | ".join(padded) + " |"

    if style is TableStyle.MARKDOWN:
        lines = [row_line(header), _markdown_rule(widths, aligns)]
        lines.extend(row_line(line) for line in body)
    else:
        rule = "+" + "+".join("-" * (width + 2) for width in widths) + "+"
        lines = [rule, row_line(header), rule]
        lines.extend(row_line(line) for line in body)
        if body:
            lines.append(rule)
    return "\n".join(lines)


def _validate_records(records: object) -> list[Mapping[str, Scalar]]:
    if isinstance(records, (str, bytes)) or not isinstance(records, Sequence):
        raise TableError("records must be a sequence of mappings")
    for index, record in enumerate(records):
        if not isinstance(record, Mapping):
            raise TableError(f"record {index} must be a mapping, got {type(record).__name__}")
        for key, value in record.items():
            if not isinstance(key, str) or not key:
                raise TableError(f"record {index} has a non-string or empty key: {key!r}")
            _validate_value(value, index, key)
    return list(records)


def _validate_value(value: object, index: int, key: str) -> None:
    if value is None or isinstance(value, (str, int)):
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise TableError(f"record {index} field {key!r}: non-finite float {value!r}")
        return
    raise TableError(
        f"record {index} field {key!r}: unsupported value type {type(value).__name__}"
    )


def _resolve_columns(
    columns: Sequence[Column] | None, rows: list[Mapping[str, Scalar]]
) -> list[Column]:
    if columns is None:
        return [Column(key) for key in sorted({key for row in rows for key in row})]
    if isinstance(columns, (str, bytes)) or not isinstance(columns, Sequence):
        raise TableError("columns must be a sequence of Column")
    if not columns:
        raise TableError("columns must not be empty")
    seen: set[str] = set()
    for col in columns:
        if not isinstance(col, Column):
            raise TableError(f"columns must contain Column instances, got {type(col).__name__}")
        if col.key in seen:
            raise TableError(f"duplicate column key {col.key!r}")
        seen.add(col.key)
    return list(columns)


def _stringify(value: Scalar) -> str:
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    return str(value)


def _render(text: str, col: Column, style: TableStyle) -> str:
    # Control characters are escaped before truncation so the width cap applies
    # to what is displayed; Markdown syntax escapes are added afterwards so a
    # cut can never split an escape sequence.
    text = _escape_control(text)
    if col.max_width is not None:
        text = truncate(text, col.max_width)
    if style is TableStyle.MARKDOWN:
        text = _escape_markdown(text)
    return text


def _sort_key(value: Scalar) -> tuple[int, int | float | str]:
    if value is None:
        return (0, 0)
    if isinstance(value, (int, float)):
        return (1, value)
    return (2, value)


def _pad(text: str, width: int, align: Align) -> str:
    gap = width - len(text)
    if align is Align.RIGHT:
        return " " * gap + text
    if align is Align.CENTER:
        left = gap // 2
        return " " * left + text + " " * (gap - left)
    return text + " " * gap


def _markdown_rule(widths: list[int], aligns: list[Align]) -> str:
    cells = []
    for width, align in zip(widths, aligns):
        if align is Align.LEFT:
            cells.append(":" + "-" * (width - 1))
        elif align is Align.RIGHT:
            cells.append("-" * (width - 1) + ":")
        else:
            cells.append(":" + "-" * (width - 2) + ":")
    return "| " + " | ".join(cells) + " |"
