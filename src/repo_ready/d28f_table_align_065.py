"""Deterministic ASCII and Markdown tables from structured records (variant d28f-065).

``render_table`` turns a sequence of mappings into a text table.  Columns are
described by :class:`Column` (key, optional header, alignment and maximum
width) and appear exactly in the order given; rows keep their input order
unless ``sort_by`` names a column, in which case a stable sort is applied.

Cell values must be ``str``, ``int``, ``float``, ``bool`` or ``None`` (rendered
as an empty cell).  Tabs and line breaks collapse to single spaces, other
control characters are rejected, and Markdown output escapes ``\\`` and ``|``.
Cells longer than a column's ``max_width`` are truncated with an ellipsis.
Widths are measured in code points, so identical input always yields
byte-identical output.  Only the standard library is used.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal, Union

__all__ = [
    "ALIGNMENTS",
    "ELLIPSIS",
    "FORMATS",
    "CellValue",
    "Column",
    "render_table",
]

Alignment = Literal["left", "right", "center"]
TableFormat = Literal["ascii", "markdown"]
CellValue = Union[str, int, float, bool, None]

ALIGNMENTS: tuple[str, ...] = ("left", "right", "center")
FORMATS: tuple[str, ...] = ("ascii", "markdown")
ELLIPSIS = "..."
# Markdown requires at least three characters in each delimiter cell.
_MARKDOWN_MIN_WIDTH = 3

_LINE_BREAK_RE = re.compile(r"\r\n|[\r\n\t]")
_CONTROL_RE = re.compile(r"[\x00-\x1f\x7f]")


@dataclass(frozen=True)
class Column:
    """One table column: record ``key``, display ``header``, ``align`` and ``max_width``."""

    key: str
    header: str | None = None
    align: Alignment = "left"
    max_width: int | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.key, str) or not self.key:
            raise ValueError("column key must be a non-empty string")
        if self.header is not None and not isinstance(self.header, str):
            raise TypeError(f"header for column {self.key!r} must be a string or None")
        if self.align not in ALIGNMENTS:
            raise ValueError(f"align for column {self.key!r} must be one of {ALIGNMENTS}, got {self.align!r}")
        if self.max_width is not None:
            if isinstance(self.max_width, bool) or not isinstance(self.max_width, int):
                raise TypeError(f"max_width for column {self.key!r} must be an int or None")
            if self.max_width < 1:
                raise ValueError(f"max_width for column {self.key!r} must be at least 1")

    @property
    def title(self) -> str:
        """The header text, defaulting to the key."""
        return self.key if self.header is None else self.header


def _cell_text(value: object, *, where: str) -> str:
    if value is None:
        return ""
    if isinstance(value, (str, int, float)):
        text = str(value)
    else:
        raise TypeError(f"{where} has unsupported type {type(value).__name__}")
    text = _LINE_BREAK_RE.sub(" ", text)
    if _CONTROL_RE.search(text):
        raise ValueError(f"{where} contains control characters")
    return text


def _truncate(text: str, max_width: int | None) -> str:
    if max_width is None or len(text) <= max_width:
        return text
    if max_width <= len(ELLIPSIS):
        return text[:max_width]
    return text[: max_width - len(ELLIPSIS)] + ELLIPSIS


def _escape_markdown(text: str) -> str:
    return text.replace("\\", "\\\\").replace("|", "\\|")


def _pad(text: str, width: int, align: str) -> str:
    if align == "right":
        return text.rjust(width)
    if align == "center":
        return text.center(width)
    return text.ljust(width)


def _sort_key(value: object) -> tuple[int, object]:
    # Numbers first, then strings, then empty cells, so mixed columns never compare across types.
    if value is None:
        return (2, 0)
    if isinstance(value, str):
        return (1, value)
    return (0, value)


def _normalize_columns(columns: Sequence[Column | str]) -> list[Column]:
    if isinstance(columns, (str, bytes)) or not isinstance(columns, Sequence):
        raise TypeError("columns must be a sequence of Column objects or keys")
    if not columns:
        raise ValueError("at least one column is required")
    normalized: list[Column] = []
    seen: set[str] = set()
    for column in columns:
        if isinstance(column, str):
            column = Column(column)
        elif not isinstance(column, Column):
            raise TypeError(f"column must be a Column or str, got {type(column).__name__}")
        if column.key in seen:
            raise ValueError(f"duplicate column key {column.key!r}")
        seen.add(column.key)
        normalized.append(column)
    return normalized


def _validate_records(records: Sequence[Mapping[str, CellValue]], columns: list[Column]) -> None:
    if isinstance(records, (str, bytes)) or not isinstance(records, Sequence):
        raise TypeError("records must be a sequence of mappings")
    for index, record in enumerate(records):
        if not isinstance(record, Mapping):
            raise TypeError(f"record {index} must be a mapping, got {type(record).__name__}")
        missing = [column.key for column in columns if column.key not in record]
        if missing:
            raise ValueError(f"record {index} is missing keys: {', '.join(missing)}")


def render_table(
    records: Sequence[Mapping[str, CellValue]],
    columns: Sequence[Column | str],
    *,
    fmt: TableFormat = "ascii",
    sort_by: str | None = None,
) -> str:
    """Render ``records`` as an ASCII (``+---+``) or Markdown table.

    Extra record keys are ignored; a record missing a column key raises
    ``ValueError``.  An empty ``records`` sequence yields a header-only table.
    The result ends with a newline.
    """
    if fmt not in FORMATS:
        raise ValueError(f"fmt must be one of {FORMATS}, got {fmt!r}")
    cols = _normalize_columns(columns)
    _validate_records(records, cols)

    rows = list(records)
    if sort_by is not None:
        if sort_by not in {column.key for column in cols}:
            raise ValueError(f"sort_by {sort_by!r} is not a column key")
        for index, record in enumerate(rows):
            _cell_text(record[sort_by], where=f"record {index} key {sort_by!r}")
        rows.sort(key=lambda record: _sort_key(record[sort_by]))

    markdown = fmt == "markdown"

    def prepare(text: str, column: Column) -> str:
        text = _truncate(text, column.max_width)
        return _escape_markdown(text) if markdown else text

    header = [prepare(_cell_text(column.title, where=f"header {column.key!r}"), column) for column in cols]
    body = [
        [
            prepare(_cell_text(record[column.key], where=f"record {index} key {column.key!r}"), column)
            for column in cols
        ]
        for index, record in enumerate(rows)
    ]

    min_width = _MARKDOWN_MIN_WIDTH if markdown else 0
    widths = [max([min_width, len(header[i])] + [len(row[i]) for row in body]) for i in range(len(cols))]

    def line(cells: list[str]) -> str:
        padded = (_pad(cell, widths[i], cols[i].align) for i, cell in enumerate(cells))
        return "| " + " | ".join(padded) + " |"

    if markdown:
        delimiters = []
        for column, width in zip(cols, widths):
            if column.align == "right":
                delimiters.append("-" * (width - 1) + ":")
            elif column.align == "center":
                delimiters.append(":" + "-" * (width - 2) + ":")
            else:
                delimiters.append(":" + "-" * (width - 1))
        lines = [line(header), "| " + " | ".join(delimiters) + " |"]
        lines.extend(line(row) for row in body)
    else:
        border = "+" + "+".join("-" * (width + 2) for width in widths) + "+"
        lines = [border, line(header), border]
        if body:
            lines.extend(line(row) for row in body)
            lines.append(border)
    return "\n".join(lines) + "\n"
