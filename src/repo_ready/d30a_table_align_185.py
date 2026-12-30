"""Deterministic ASCII and Markdown tables from structured records (variant d30a-185).

``format_table`` turns a sequence of mappings into a table such as::

    +------+-----+
    | name | age |
    +------+-----+
    | ada  |  36 |
    +------+-----+

or the Markdown equivalent with an alignment row (``:---``, ``---:``,
``:---:``).  Columns are described by :class:`Column` (key, header, alignment
and an optional maximum width); when no columns are given they are inferred as
the sorted union of all record keys, so the output never depends on dict
insertion order.

Cell values may be ``None`` (rendered empty), ``bool`` (``true``/``false``),
``int``, finite ``float`` or ``str``.  Backslash, tab, newline and carriage
return are escaped as ``\\\\``, ``\\t``, ``\\n`` and ``\\r`` so every record stays
on one line; Markdown output also escapes ``|`` as ``\\|``.  Other control
characters and lone surrogates are rejected.  Cells longer than their
column's ``max_width`` are cut at an escape boundary and end with
:data:`TRUNCATION_MARKER`.  Widths are counted in code points.  Invalid input
raises ``ValueError``.  Only the standard library is used.
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

__all__ = [
    "ALIGNMENTS",
    "MIN_MAX_WIDTH",
    "STYLES",
    "TRUNCATION_MARKER",
    "Column",
    "format_cell",
    "format_table",
]

Alignment = Literal["left", "right", "center"]
Style = Literal["ascii", "markdown"]
CellValue = str | int | float | bool | None

ALIGNMENTS: tuple[str, ...] = ("left", "right", "center")
STYLES: tuple[str, ...] = ("ascii", "markdown")
TRUNCATION_MARKER = "..."
MIN_MAX_WIDTH = len(TRUNCATION_MARKER) + 1
# Markdown alignment cells need room for ``:-:``.
_MARKDOWN_MIN_WIDTH = 3

_ESCAPES = {"\\": "\\\\", "\t": "\\t", "\n": "\\n", "\r": "\\r"}
_MARKDOWN_ESCAPES = {**_ESCAPES, "|": "\\|"}
_FORBIDDEN_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f\ud800-\udfff]")


@dataclass(frozen=True)
class Column:
    """A table column: record ``key``, display ``header``, ``align`` and ``max_width``.

    ``header`` defaults to ``key``.  ``max_width``, when set, must be an
    integer of at least :data:`MIN_MAX_WIDTH` and applies to the escaped text.
    """

    key: str
    header: str | None = None
    align: Alignment = "left"
    max_width: int | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.key, str) or not self.key.strip():
            raise ValueError("column key must be a non-empty string")
        if self.header is not None and not isinstance(self.header, str):
            raise ValueError(f"header of column {self.key!r} must be a string")
        if _FORBIDDEN_RE.search(self.title):
            raise ValueError(f"header of column {self.key!r} contains control characters")
        if self.align not in ALIGNMENTS:
            raise ValueError(f"align of column {self.key!r} must be one of {ALIGNMENTS}")
        _validate_max_width(self.max_width)

    @property
    def title(self) -> str:
        """The header text shown for this column."""
        return self.key if self.header is None else self.header


def format_cell(value: CellValue, style: Style = "ascii", max_width: int | None = None) -> str:
    """Render one cell value as escaped, optionally truncated, single-line text."""
    _validate_style(style)
    _validate_max_width(max_width)
    return _render_text(_value_to_text(value), style, max_width)


def format_table(
    records: Sequence[Mapping[str, CellValue]],
    columns: Sequence[Column | str] | None = None,
    *,
    style: Style = "ascii",
    sort_by: str | None = None,
    descending: bool = False,
) -> str:
    """Render ``records`` as an ASCII or Markdown table ending with a newline.

    ``columns`` lists :class:`Column` objects or plain keys; when omitted the
    sorted union of record keys is used.  With explicit columns a record key
    that is not a column is an error.  Missing keys render as empty cells.
    ``sort_by`` names a column to stably sort rows by (``None`` values last);
    otherwise input order is kept.  Returns ``""`` when there are no columns.
    """
    _validate_style(style)
    if not isinstance(descending, bool):
        raise ValueError("descending must be a bool")
    rows = _validate_records(records)
    cols = _resolve_columns(columns, rows)
    keys = {col.key for col in cols}
    if columns is not None:
        for index, row in enumerate(rows):
            unknown = sorted(set(row) - keys)
            if unknown:
                raise ValueError(f"record {index} has unknown keys: {unknown}")
    if sort_by is not None:
        if sort_by not in keys:
            raise ValueError(f"sort_by {sort_by!r} is not a column key")
        rows = _sort_rows(rows, sort_by, descending)
    if not cols:
        return ""

    header = [_render_text(col.title, style, col.max_width) for col in cols]
    body = [
        [_render_text(_value_to_text(row.get(col.key)), style, col.max_width) for col in cols]
        for row in rows
    ]
    minimum = _MARKDOWN_MIN_WIDTH if style == "markdown" else 1
    widths = [
        max([minimum, len(header[i])] + [len(line[i]) for line in body]) for i in range(len(cols))
    ]

    def render_row(cells: list[str]) -> str:
        padded = (_pad(cell, width, col.align) for cell, width, col in zip(cells, widths, cols))
        return "| " + " | ".join(padded) + " |"

    if style == "markdown":
        lines = [render_row(header), render_row([_markdown_rule(c.align, w) for c, w in zip(cols, widths)])]
        lines.extend(render_row(line) for line in body)
    else:
        border = "+" + "+".join("-" * (width + 2) for width in widths) + "+"
        lines = [border, render_row(header), border]
        lines.extend(render_row(line) for line in body)
        if body:
            lines.append(border)
    return "\n".join(lines) + "\n"


def _validate_style(style: object) -> None:
    if style not in STYLES:
        raise ValueError(f"style must be one of {STYLES}")


def _validate_max_width(max_width: object) -> None:
    if max_width is None:
        return
    if isinstance(max_width, bool) or not isinstance(max_width, int):
        raise ValueError("max_width must be an integer")
    if max_width < MIN_MAX_WIDTH:
        raise ValueError(f"max_width must be at least {MIN_MAX_WIDTH}")


def _validate_records(records: object) -> list[Mapping[str, CellValue]]:
    if isinstance(records, (str, bytes)) or not isinstance(records, Sequence):
        raise ValueError("records must be a sequence of mappings")
    rows = list(records)
    for index, row in enumerate(rows):
        if not isinstance(row, Mapping):
            raise ValueError(f"record {index} must be a mapping")
        for key in row:
            if not isinstance(key, str) or not key.strip():
                raise ValueError(f"record {index} has a key that is not a non-empty string")
    return rows


def _resolve_columns(
    columns: Sequence[Column | str] | None, rows: list[Mapping[str, CellValue]]
) -> list[Column]:
    if columns is None:
        return [Column(key) for key in sorted({key for row in rows for key in row})]
    if isinstance(columns, (str, bytes)) or not isinstance(columns, Sequence):
        raise ValueError("columns must be a sequence of Column objects or keys")
    resolved: list[Column] = []
    seen: set[str] = set()
    for item in columns:
        if isinstance(item, str):
            item = Column(item)
        elif not isinstance(item, Column):
            raise ValueError("columns must be Column objects or string keys")
        if item.key in seen:
            raise ValueError(f"duplicate column key {item.key!r}")
        seen.add(item.key)
        resolved.append(item)
    return resolved


def _sort_rows(
    rows: list[Mapping[str, CellValue]], key: str, descending: bool
) -> list[Mapping[str, CellValue]]:
    present = [row for row in rows if row.get(key) is not None]
    absent = [row for row in rows if row.get(key) is None]
    try:
        present.sort(key=lambda row: row[key], reverse=descending)
    except TypeError:
        raise ValueError(f"values of column {key!r} cannot be compared for sorting") from None
    return present + absent


def _value_to_text(value: object) -> str:
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("float cell values must be finite")
        return repr(value)
    if isinstance(value, str):
        return value
    raise ValueError(f"unsupported cell value type: {type(value).__name__}")


def _render_text(text: str, style: Style, max_width: int | None) -> str:
    if _FORBIDDEN_RE.search(text):
        raise ValueError("text contains control characters or lone surrogates")
    escapes = _MARKDOWN_ESCAPES if style == "markdown" else _ESCAPES
    tokens = [escapes.get(char, char) for char in text]
    if max_width is None or sum(len(token) for token in tokens) <= max_width:
        return "".join(tokens)
    budget = max_width - len(TRUNCATION_MARKER)
    kept: list[str] = []
    for token in tokens:
        if len(token) > budget:
            break
        kept.append(token)
        budget -= len(token)
    return "".join(kept) + TRUNCATION_MARKER


def _pad(text: str, width: int, align: str) -> str:
    gap = width - len(text)
    if align == "right":
        return " " * gap + text
    if align == "center":
        left = gap // 2
        return " " * left + text + " " * (gap - left)
    return text + " " * gap


def _markdown_rule(align: str, width: int) -> str:
    if align == "right":
        return "-" * (width - 1) + ":"
    if align == "center":
        return ":" + "-" * (width - 2) + ":"
    return ":" + "-" * (width - 1)
