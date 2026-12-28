"""Deterministic ASCII/Markdown table formatting (variant d28f-205).

``render_table`` turns a sequence of flat records (mappings from column key to
a scalar value) into a text table.  Two styles are supported:

* ``"markdown"`` -- a GitHub-flavoured pipe table whose delimiter row encodes
  each column's alignment (``:---``, ``---:``, ``:---:``).
* ``"ascii"`` -- a boxed grid drawn with ``+``, ``-`` and ``|``.

Cell text is normalised before layout: line breaks and tabs become single
spaces, values longer than a column's ``max_width`` are cut and end with
:data:`ELLIPSIS`, and in Markdown output ``\\`` and ``|`` are backslash-escaped
so cells can never break the table structure.  Truncation is applied before
escaping, so an escape sequence is never split.

Output is fully deterministic: rows keep their input order unless
``sort_by`` is given (a stable sort), and inferred columns are ordered by key.
Malformed input raises :class:`TableAlignError`.  Only the standard library is
used.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal, Union

__all__ = [
    "ALIGNMENTS",
    "ELLIPSIS",
    "STYLES",
    "Alignment",
    "CellValue",
    "Column",
    "Style",
    "TableAlignError",
    "escape_markdown",
    "format_cell",
    "render_table",
    "truncate",
]

Alignment = Literal["left", "right", "center"]
Style = Literal["markdown", "ascii"]
CellValue = Union[str, int, float, bool, None]

ALIGNMENTS: tuple[str, ...] = ("left", "right", "center")
STYLES: tuple[str, ...] = ("markdown", "ascii")
ELLIPSIS = "..."
MARKDOWN_MIN_WIDTH = 3

_WHITESPACE_TRANSLATION = str.maketrans({"\r": " ", "\n": " ", "\t": " "})


class TableAlignError(ValueError):
    """Raised when columns, records or options are malformed."""


@dataclass(frozen=True)
class Column:
    """Describes one output column.

    ``key`` selects the record field, ``header`` is the displayed title
    (defaults to ``key``), ``align`` is one of :data:`ALIGNMENTS` and
    ``max_width`` optionally caps the column width in characters.
    """

    key: str
    header: str | None = None
    align: Alignment = "left"
    max_width: int | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.key, str) or not self.key:
            raise TableAlignError("column key must be a non-empty string")
        if self.header is not None and not isinstance(self.header, str):
            raise TableAlignError(f"column {self.key!r}: header must be a string or None")
        if self.align not in ALIGNMENTS:
            raise TableAlignError(
                f"column {self.key!r}: align must be one of {ALIGNMENTS}, got {self.align!r}"
            )
        if self.max_width is not None:
            if isinstance(self.max_width, bool) or not isinstance(self.max_width, int):
                raise TableAlignError(f"column {self.key!r}: max_width must be an int or None")
            if self.max_width < 1:
                raise TableAlignError(f"column {self.key!r}: max_width must be at least 1")

    @property
    def title(self) -> str:
        """The header text shown for this column."""
        return self.key if self.header is None else self.header


def format_cell(value: CellValue) -> str:
    """Convert a scalar cell value to single-line text.

    ``None`` becomes an empty string and booleans become ``true``/``false``.
    Non-finite floats and non-scalar values are rejected.
    """
    if value is None:
        text = ""
    elif isinstance(value, bool):
        text = "true" if value else "false"
    elif isinstance(value, float):
        if not math.isfinite(value):
            raise TableAlignError(f"non-finite float is not allowed: {value!r}")
        text = repr(value)
    elif isinstance(value, (int, str)):
        text = str(value)
    else:
        raise TableAlignError(f"unsupported cell value type: {type(value).__name__}")
    return text.translate(_WHITESPACE_TRANSLATION)


def truncate(text: str, max_width: int | None) -> str:
    """Shorten ``text`` to at most ``max_width`` characters.

    When room allows, the cut text ends with :data:`ELLIPSIS`; widths too
    small to hold it are hard-cut instead.
    """
    if max_width is None or len(text) <= max_width:
        return text
    if max_width <= len(ELLIPSIS):
        return text[:max_width]
    return text[: max_width - len(ELLIPSIS)] + ELLIPSIS


def escape_markdown(text: str) -> str:
    """Backslash-escape characters that would break a Markdown table cell."""
    return text.replace("\\", "\\\\").replace("|", "\\|")


def _normalize_columns(columns: Sequence[Column | str]) -> list[Column]:
    if isinstance(columns, (str, bytes)) or not isinstance(columns, Sequence):
        raise TableAlignError("columns must be a sequence of Column objects or keys")
    normalized: list[Column] = []
    seen: set[str] = set()
    for column in columns:
        if isinstance(column, str):
            column = Column(column)
        elif not isinstance(column, Column):
            raise TableAlignError(
                f"columns must contain Column objects or keys, got {type(column).__name__}"
            )
        if column.key in seen:
            raise TableAlignError(f"duplicate column key: {column.key!r}")
        seen.add(column.key)
        normalized.append(column)
    return normalized


def _validate_records(records: Sequence[Mapping[str, CellValue]]) -> None:
    if isinstance(records, (str, bytes)) or not isinstance(records, Sequence):
        raise TableAlignError("records must be a sequence of mappings")
    for index, record in enumerate(records):
        if not isinstance(record, Mapping):
            raise TableAlignError(f"record {index} must be a mapping, got {type(record).__name__}")
        for key in record:
            if not isinstance(key, str):
                raise TableAlignError(f"record {index} has a non-string key: {key!r}")


def _sort_key(value: CellValue) -> tuple[int, float, str]:
    # Numbers first (numerically), then text, then missing values; booleans
    # sort as text so they never compare equal to 0/1.
    if value is None:
        return (2, 0.0, "")
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return (0, float(value), "")
    return (1, 0.0, format_cell(value))


def _pad(text: str, width: int, align: str) -> str:
    if align == "right":
        return text.rjust(width)
    if align == "center":
        gap = width - len(text)
        left = gap // 2
        return " " * left + text + " " * (gap - left)
    return text.ljust(width)


def _delimiter(width: int, align: str) -> str:
    if align == "right":
        return "-" * (width - 1) + ":"
    if align == "center":
        return ":" + "-" * (width - 2) + ":"
    return ":" + "-" * (width - 1)


def render_table(
    records: Sequence[Mapping[str, CellValue]],
    columns: Sequence[Column | str] | None = None,
    *,
    style: Style = "markdown",
    sort_by: str | None = None,
    descending: bool = False,
) -> str:
    """Render ``records`` as a table and return it without a trailing newline.

    ``columns`` defaults to the sorted union of all record keys.  Missing
    fields render as empty cells and fields not named by a column are ignored.
    With no columns (and therefore no records) the result is ``""``; with
    columns but no records only the header is emitted.  ``sort_by`` names a
    column key to stably sort rows by; ``descending`` reverses that order.
    """
    if style not in STYLES:
        raise TableAlignError(f"style must be one of {STYLES}, got {style!r}")
    if not isinstance(descending, bool):
        raise TableAlignError("descending must be a bool")
    _validate_records(records)
    if columns is None:
        columns = sorted({key for record in records for key in record})
    cols = _normalize_columns(columns)
    if not cols:
        return ""

    rows: list[Mapping[str, CellValue]] = list(records)
    if sort_by is not None:
        if sort_by not in {col.key for col in cols}:
            raise TableAlignError(f"sort_by must name a column key, got {sort_by!r}")
        rows.sort(key=lambda record: _sort_key(record.get(sort_by)), reverse=descending)

    escape = escape_markdown if style == "markdown" else (lambda text: text)

    def cell_text(col: Column, raw: str) -> str:
        return escape(truncate(raw, col.max_width))

    header = [cell_text(col, format_cell(col.title)) for col in cols]
    body = [[cell_text(col, format_cell(row.get(col.key))) for col in cols] for row in rows]

    min_width = MARKDOWN_MIN_WIDTH if style == "markdown" else 1
    widths = [
        max([min_width, len(header[i])] + [len(line[i]) for line in body])
        for i in range(len(cols))
    ]

    def render_row(cells: list[str]) -> str:
        padded = [_pad(cell, widths[i], cols[i].align) for i, cell in enumerate(cells)]
        return "| " + " | ".join(padded) + " |"

    if style == "markdown":
        delimiter = "| " + " | ".join(_delimiter(w, c.align) for w, c in zip(widths, cols)) + " |"
        lines = [render_row(header), delimiter] + [render_row(line) for line in body]
    else:
        border = "+" + "+".join("-" * (w + 2) for w in widths) + "+"
        lines = [border, render_row(header), border]
        if body:
            lines.extend(render_row(line) for line in body)
            lines.append(border)
    return "\n".join(lines)
