"""Deterministic ASCII and Markdown tables from structured records (d29a-225).

``render_table`` turns a sequence of mapping records into a fixed-width table.
Each :class:`Column` names the record key it reads, the header text, the
alignment and an optional maximum width.  Cells are formatted as follows:

* ``None`` becomes an empty cell; ``bool``, ``int`` and ``str`` use ``str()``;
  ``float`` must be finite and uses ``repr()``.  Any other type is rejected.
* Tabs and newlines become single spaces; other control characters and
  surrogates are rejected with ``ValueError``.
* In ``"markdown"`` style, ``\\`` and ``|`` are backslash-escaped so they cannot
  break the table.

Widths are measured in code points of the rendered text.  A cell wider than
its column's ``max_width`` is cut and ends with ``"..."``.  Rows keep their
input order unless ``sort_by`` names a column, in which case a stable sort by
that column's formatted text is applied.  Every record must have exactly the
keys of the columns.  Only the standard library is used.
"""

from __future__ import annotations

import math
import unicodedata
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import Enum
from typing import Any

__all__ = [
    "ASCII",
    "MARKDOWN",
    "MAX_TRUNCATION_WIDTH_MIN",
    "Align",
    "Column",
    "render_table",
]

ASCII = "ascii"
MARKDOWN = "markdown"
MAX_TRUNCATION_WIDTH_MIN = 3
_ELLIPSIS = "..."
_MARKDOWN_MIN_WIDTH = 3
_STYLES = (ASCII, MARKDOWN)
_WHITESPACE_CONTROLS = {"\t", "\n", "\r"}


class Align(Enum):
    """Horizontal alignment of a column's cells and header."""

    LEFT = "left"
    RIGHT = "right"
    CENTER = "center"


@dataclass(frozen=True)
class Column:
    """One table column.

    ``key`` is the record key read for each row, ``header`` the heading text,
    ``align`` the alignment and ``max_width`` an optional cap (an ``int`` of at
    least :data:`MAX_TRUNCATION_WIDTH_MIN`, or ``None`` for no cap).
    """

    key: str
    header: str
    align: Align = Align.LEFT
    max_width: int | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.key, str) or not self.key:
            raise ValueError("column key must be a non-empty string")
        if not isinstance(self.header, str) or not self.header:
            raise ValueError("column header must be a non-empty string")
        if not isinstance(self.align, Align):
            raise TypeError("column align must be an Align")
        if self.max_width is not None:
            if isinstance(self.max_width, bool) or not isinstance(self.max_width, int):
                raise TypeError("column max_width must be an int or None")
            if self.max_width < MAX_TRUNCATION_WIDTH_MIN:
                raise ValueError(
                    f"column max_width must be at least {MAX_TRUNCATION_WIDTH_MIN}"
                )


def render_table(
    rows: Sequence[Mapping[str, Any]],
    columns: Sequence[Column],
    *,
    style: str = ASCII,
    sort_by: str | None = None,
) -> str:
    """Render ``rows`` as a table with one line per row (no trailing newline).

    ``rows`` may be empty, in which case only the header is rendered.
    ``style`` is ``"ascii"`` (boxed grid) or ``"markdown"`` (pipe table).
    ``sort_by`` optionally names a column key to sort the rows by.
    Raises ``TypeError`` for wrong types and ``ValueError`` for wrong values.
    """
    columns = _validate_columns(columns)
    style = _validate_style(style)
    records = _validate_rows(rows, columns)
    if sort_by is not None:
        if not isinstance(sort_by, str):
            raise TypeError("sort_by must be a string or None")
        if sort_by not in {column.key for column in columns}:
            raise ValueError(f"sort_by names an unknown column: {sort_by!r}")
        records = sorted(records, key=lambda record: _format_value(record[sort_by]))

    markdown = style == MARKDOWN
    grid = [[_cell_tokens(column.header, markdown) for column in columns]]
    for record in records:
        grid.append([_cell_tokens(record[column.key], markdown) for column in columns])

    widths = []
    for index, column in enumerate(columns):
        natural = max(sum(len(token) for token in line[index]) for line in grid)
        width = max(natural, _MARKDOWN_MIN_WIDTH) if markdown else max(natural, 1)
        if column.max_width is not None:
            width = min(width, column.max_width)
        widths.append(width)

    rendered = [
        _format_line([_fit(line[i], widths[i]) for i in range(len(columns))], columns, widths)
        for line in grid
    ]
    if markdown:
        separators = [_markdown_separator(column.align, widths[i]) for i, column in enumerate(columns)]
        lines = [rendered[0], "| " + " | ".join(separators) + " |"] + rendered[1:]
        return "\n".join(lines)

    border = "+" + "+".join("-" * (width + 2) for width in widths) + "+"
    lines = [border, rendered[0], border]
    lines.extend(rendered[1:])
    lines.append(border)
    return "\n".join(lines)


def _validate_columns(columns: object) -> tuple[Column, ...]:
    if isinstance(columns, (str, bytes)) or not isinstance(columns, Sequence):
        raise TypeError("columns must be a sequence of Column")
    if not columns:
        raise ValueError("at least one column is required")
    for column in columns:
        if not isinstance(column, Column):
            raise TypeError("every column must be a Column")
    keys = [column.key for column in columns]
    if len(set(keys)) != len(keys):
        raise ValueError("column keys must be unique")
    return tuple(columns)


def _validate_style(style: object) -> str:
    if not isinstance(style, str):
        raise TypeError("style must be a string")
    if style not in _STYLES:
        raise ValueError(f"style must be one of {_STYLES!r}")
    return style


def _validate_rows(rows: object, columns: tuple[Column, ...]) -> list[Mapping[str, Any]]:
    if isinstance(rows, (str, bytes)) or not isinstance(rows, Sequence):
        raise TypeError("rows must be a sequence of mappings")
    expected = {column.key for column in columns}
    records = []
    for position, record in enumerate(rows):
        if not isinstance(record, Mapping):
            raise TypeError(f"row {position} must be a mapping")
        if set(record.keys()) != expected:
            missing = sorted(expected - set(record.keys()), key=repr)
            extra = sorted(set(record.keys()) - expected, key=repr)
            raise ValueError(
                f"row {position} keys do not match columns "
                f"(missing={missing!r}, unexpected={extra!r})"
            )
        records.append(record)
    return records


def _format_value(value: object) -> str:
    """Return the plain (unescaped) text of one record value."""
    if value is None:
        return ""
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("float cell values must be finite")
        return repr(value)
    if isinstance(value, (bool, int)):
        return str(value)
    if isinstance(value, str):
        return value
    raise TypeError(f"unsupported cell value type: {type(value).__name__}")


def _cell_tokens(value: object, markdown: bool) -> list[str]:
    """Split a value into display tokens; each token is one rendered character."""
    text = _format_value(value)
    tokens: list[str] = []
    for char in text:
        if char in _WHITESPACE_CONTROLS:
            tokens.append(" ")
            continue
        category = unicodedata.category(char)
        if category in ("Cc", "Cs"):
            raise ValueError(f"cell contains disallowed character U+{ord(char):04X}")
        if markdown and char == "\\":
            tokens.append("\\\\")
        elif markdown and char == "|":
            tokens.append("\\|")
        else:
            tokens.append(char)
    return tokens


def _fit(tokens: list[str], width: int) -> str:
    """Join tokens, truncating with an ellipsis when they exceed ``width``."""
    total = sum(len(token) for token in tokens)
    if total <= width:
        return "".join(tokens)
    budget = width - len(_ELLIPSIS)
    kept: list[str] = []
    used = 0
    for token in tokens:
        if used + len(token) > budget:
            break
        kept.append(token)
        used += len(token)
    return "".join(kept) + _ELLIPSIS


def _pad(text: str, width: int, align: Align) -> str:
    gap = width - len(text)
    if gap <= 0:
        return text
    if align is Align.RIGHT:
        return " " * gap + text
    if align is Align.CENTER:
        left = gap // 2
        return " " * left + text + " " * (gap - left)
    return text + " " * gap


def _format_line(cells: list[str], columns: tuple[Column, ...], widths: list[int]) -> str:
    padded = [_pad(cells[i], widths[i], columns[i].align) for i in range(len(columns))]
    return "| " + " | ".join(padded) + " |"


def _markdown_separator(align: Align, width: int) -> str:
    if align is Align.LEFT:
        return ":" + "-" * (width - 1)
    if align is Align.RIGHT:
        return "-" * (width - 1) + ":"
    return ":" + "-" * (width - 2) + ":"
