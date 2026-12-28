"""Deterministic ASCII/Markdown tables from structured records (variant d28f-165).

``render_table`` turns a sequence of mappings into a plain-text table.  Each
:class:`Column` names the record key to read, an optional header, an
alignment (``left``, ``right`` or ``center``) and an optional maximum width.
Cells wider than their column's ``max_width`` are truncated with ``...``.

Two styles are supported:

* ``markdown`` -- a GitHub-flavoured pipe table whose separator row encodes
  the alignment; ``|`` inside cells is escaped as ``\\|``.
* ``ascii`` -- a ``+---+`` boxed table.

Newlines and tabs in cell text collapse to single spaces; any other control
character is rejected.  When no columns are given they are inferred from the
sorted union of record keys, and rows can be stably sorted by column keys, so
identical input always yields identical output.  Only the standard library is
used.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

__all__ = [
    "ALIGNMENTS",
    "ELLIPSIS",
    "STYLES",
    "Column",
    "escape_cell",
    "format_value",
    "render_table",
    "truncate",
]

ALIGNMENTS = ("left", "right", "center")
STYLES = ("markdown", "ascii")
ELLIPSIS = "..."

_WHITESPACE_RE = re.compile(r"\r\n|[\r\n\t]")
_CONTROL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")

CellValue = str | int | float | bool | None


@dataclass(frozen=True)
class Column:
    """One table column: the record ``key`` to read and how to display it."""

    key: str
    header: str | None = None
    align: str = "left"
    max_width: int | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.key, str):
            raise TypeError("column key must be a string")
        if not self.key:
            raise ValueError("column key must be a non-empty string")
        if self.header is not None and not isinstance(self.header, str):
            raise TypeError("column header must be a string or None")
        if self.align not in ALIGNMENTS:
            raise ValueError(f"column align must be one of {ALIGNMENTS}, got {self.align!r}")
        if self.max_width is not None:
            if isinstance(self.max_width, bool) or not isinstance(self.max_width, int):
                raise TypeError("column max_width must be an int or None")
            if self.max_width < 1:
                raise ValueError("column max_width must be at least 1")

    @property
    def title(self) -> str:
        """The header text: ``header`` when set, otherwise ``key``."""
        return self.key if self.header is None else self.header


def format_value(value: CellValue) -> str:
    """Render a record value as cell text.

    ``None`` becomes an empty string and booleans become ``true``/``false``.
    Raises ``TypeError`` for any other non-string, non-numeric value.
    """
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (str, int, float)):
        return str(value)
    raise TypeError(f"unsupported cell value type: {type(value).__name__}")


def truncate(text: str, max_width: int | None) -> str:
    """Shorten ``text`` to at most ``max_width`` characters, marking the cut.

    The :data:`ELLIPSIS` marker is used when it fits within ``max_width``;
    otherwise the text is simply cut.  ``None`` means no limit.
    """
    if max_width is None or len(text) <= max_width:
        return text
    if max_width < 1:
        raise ValueError("max_width must be at least 1")
    if max_width <= len(ELLIPSIS):
        return text[:max_width]
    return text[: max_width - len(ELLIPSIS)] + ELLIPSIS


def escape_cell(text: str, style: str) -> str:
    """Normalise whitespace in ``text`` and escape it for ``style``.

    Raises ``ValueError`` for control characters other than newline, carriage
    return and tab, which collapse to a single space.
    """
    _check_style(style)
    text = _normalize(text)
    if style == "markdown":
        text = text.replace("|", "\\|")
    return text


def render_table(
    records: Sequence[Mapping[str, CellValue]],
    columns: Sequence[Column] | None = None,
    *,
    style: str = "markdown",
    sort_by: Sequence[str] = (),
) -> str:
    """Render ``records`` as a table in ``style`` and return it.

    Missing keys render as empty cells.  When ``columns`` is ``None`` they are
    inferred from the sorted union of record keys.  ``sort_by`` lists column
    keys whose cell text orders the rows (stable, ascending).  The result ends
    with a newline; an empty table (no columns) renders as an empty string.
    """
    _check_style(style)
    if isinstance(records, (str, bytes)) or not isinstance(records, Sequence):
        raise TypeError("records must be a sequence of mappings")
    for index, record in enumerate(records):
        _check_record(index, record)

    if columns is None:
        columns = [Column(key) for key in sorted({key for record in records for key in record})]
    else:
        columns = _check_columns(columns)
    if not columns:
        return ""

    keys = [column.key for column in columns]
    if isinstance(sort_by, str):
        raise TypeError("sort_by must be a sequence of column keys, not a string")
    for key in sort_by:
        if key not in keys:
            raise ValueError(f"sort_by key {key!r} is not a column")

    rows = [[format_value(record.get(column.key)) for column in columns] for record in records]
    if sort_by:
        positions = [keys.index(key) for key in sort_by]
        rows.sort(key=lambda row: [row[position] for position in positions])

    header = [_cell(column.title, column, style) for column in columns]
    body = [[_cell(text, column, style) for text, column in zip(row, columns)] for row in rows]
    widths = [max(len(cell) for cell in cells) for cells in zip(header, *body)]
    if style == "markdown":
        widths = [max(width, 3) for width in widths]
        lines = [_row_line(header, columns, widths), _markdown_separator(columns, widths)]
        lines += [_row_line(row, columns, widths) for row in body]
    else:
        border = "+" + "+".join("-" * (width + 2) for width in widths) + "+"
        lines = [border, _row_line(header, columns, widths), border]
        lines += [_row_line(row, columns, widths) for row in body]
        if body:
            lines.append(border)
    return "\n".join(lines) + "\n"


def _normalize(text: str) -> str:
    text = _WHITESPACE_RE.sub(" ", text)
    if _CONTROL_RE.search(text):
        raise ValueError("cell text contains control characters")
    return text


def _cell(text: str, column: Column, style: str) -> str:
    # Truncate the normalised text so the limit counts visible characters,
    # then escape; a markdown ``\|`` may therefore exceed ``max_width``.
    return escape_cell(truncate(_normalize(text), column.max_width), style)


def _check_style(style: str) -> None:
    if style not in STYLES:
        raise ValueError(f"style must be one of {STYLES}, got {style!r}")


def _check_record(index: int, record: object) -> None:
    if not isinstance(record, Mapping):
        raise TypeError(f"record {index} must be a mapping, got {type(record).__name__}")
    for key in record:
        if not isinstance(key, str):
            raise TypeError(f"record {index} has a non-string key: {key!r}")


def _check_columns(columns: Sequence[Column]) -> list[Column]:
    if isinstance(columns, (str, bytes)) or not isinstance(columns, Sequence):
        raise TypeError("columns must be a sequence of Column")
    seen: set[str] = set()
    for column in columns:
        if not isinstance(column, Column):
            raise TypeError(f"columns must contain Column instances, got {type(column).__name__}")
        if column.key in seen:
            raise ValueError(f"duplicate column key: {column.key!r}")
        seen.add(column.key)
    return list(columns)


def _align(text: str, width: int, align: str) -> str:
    if align == "right":
        return text.rjust(width)
    if align == "center":
        # Odd padding puts the extra space on the right, unlike ``str.center``.
        left = (width - len(text)) // 2
        return (" " * left + text).ljust(width)
    return text.ljust(width)


def _row_line(cells: Sequence[str], columns: Sequence[Column], widths: Sequence[int]) -> str:
    padded = [_align(cell, width, column.align) for cell, column, width in zip(cells, columns, widths)]
    return "| " + " | ".join(padded) + " |"


def _markdown_separator(columns: Sequence[Column], widths: Sequence[int]) -> str:
    parts = []
    for column, width in zip(columns, widths):
        if column.align == "right":
            parts.append("-" * (width - 1) + ":")
        elif column.align == "center":
            parts.append(":" + "-" * (width - 2) + ":")
        else:
            parts.append("-" * width)
    return "| " + " | ".join(parts) + " |"
