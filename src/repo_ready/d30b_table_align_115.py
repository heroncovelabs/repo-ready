"""Render structured records as deterministic ASCII or Markdown tables.

Pure standard library (variant d30b-115).  :func:`render_table` takes a list
or tuple of mapping records and a list or tuple of :class:`Column` definitions
and returns the table as a single string without a trailing newline.

Rules:

- Cell values may be ``str``, ``int``, ``float`` (must be finite), ``bool`` or
  ``None`` (rendered as an empty cell).  Any other type raises ``TypeError``.
- A record that is not a mapping, or that lacks a column key, raises
  ``TypeError`` or ``ValueError``.
- Control characters (including line breaks and tabs) become single spaces so
  every cell stays on one line.
- A column ``max_width`` truncates the source text to that many characters,
  ending in ``...`` when there is room for it.  Truncation happens before
  Markdown escaping, so an escape sequence is never split.
- Markdown escaping turns ``\\`` into ``\\\\`` and ``|`` into ``\\|``.
- Records are kept in input order unless ``sort_by`` names a column; the
  sort is stable on the cell text, so the output is deterministic.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Literal

__all__ = [
    "ALIGNMENTS",
    "FORMATS",
    "Column",
    "escape_markdown_cell",
    "format_cell",
    "render_table",
    "truncate_text",
]

Alignment = Literal["left", "right", "center"]
ALIGNMENTS: tuple[str, ...] = ("left", "right", "center")
FORMATS: tuple[str, ...] = ("ascii", "markdown")

_ELLIPSIS = "..."
_MIN_MARKDOWN_RULE = 3


@dataclass(frozen=True)
class Column:
    """One output column: the record ``key`` it reads and how it is shown."""

    key: str
    header: str
    align: Alignment = "left"
    max_width: int | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.key, str):
            raise TypeError(f"Column.key must be str, not {type(self.key).__name__}")
        if not self.key:
            raise ValueError("Column.key must not be empty")
        if not isinstance(self.header, str):
            raise TypeError(f"Column.header must be str, not {type(self.header).__name__}")
        if not isinstance(self.align, str):
            raise TypeError(f"Column.align must be str, not {type(self.align).__name__}")
        if self.align not in ALIGNMENTS:
            raise ValueError(f"Column.align must be one of {ALIGNMENTS}, not {self.align!r}")
        if self.max_width is not None:
            if isinstance(self.max_width, bool) or not isinstance(self.max_width, int):
                raise TypeError(
                    f"Column.max_width must be int or None, not {type(self.max_width).__name__}"
                )
            if self.max_width < 1:
                raise ValueError(f"Column.max_width must be >= 1, not {self.max_width}")


def format_cell(value: Any) -> str:
    """Return the plain text of one cell value, with control characters flattened."""
    if value is None:
        text = ""
    elif isinstance(value, bool):
        text = "true" if value else "false"
    elif isinstance(value, int):
        text = str(value)
    elif isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"cell value must be finite, not {value!r}")
        text = repr(value)
    elif isinstance(value, str):
        text = value
    else:
        raise TypeError(f"unsupported cell value type: {type(value).__name__}")
    return "".join(" " if (ord(ch) < 32 or ord(ch) == 127) else ch for ch in text)


def truncate_text(text: str, max_width: int | None) -> str:
    """Cut ``text`` to ``max_width`` characters, ending with ``...`` when it fits."""
    if not isinstance(text, str):
        raise TypeError(f"text must be str, not {type(text).__name__}")
    if max_width is None:
        return text
    if isinstance(max_width, bool) or not isinstance(max_width, int):
        raise TypeError(f"max_width must be int or None, not {type(max_width).__name__}")
    if max_width < 1:
        raise ValueError(f"max_width must be >= 1, not {max_width}")
    if len(text) <= max_width:
        return text
    if max_width > len(_ELLIPSIS):
        return text[: max_width - len(_ELLIPSIS)] + _ELLIPSIS
    return text[:max_width]


def escape_markdown_cell(text: str) -> str:
    """Escape a cell's text for a Markdown table row."""
    if not isinstance(text, str):
        raise TypeError(f"text must be str, not {type(text).__name__}")
    return text.replace("\\", "\\\\").replace("|", "\\|")


def _pad(text: str, width: int, align: str) -> str:
    gap = width - len(text)
    if align == "right":
        return " " * gap + text
    if align == "center":
        left = gap // 2
        return " " * left + text + " " * (gap - left)
    return text + " " * gap


def _markdown_rule(width: int, align: str) -> str:
    width = max(width, _MIN_MARKDOWN_RULE)
    if align == "right":
        return "-" * (width - 1) + ":"
    if align == "center":
        return ":" + "-" * (width - 2) + ":"
    return ":" + "-" * (width - 1)


def _validate(records: Any, columns: Any, fmt: Any, sort_by: Any) -> None:
    if not isinstance(records, (list, tuple)):
        raise TypeError(f"records must be a list or tuple, not {type(records).__name__}")
    if not isinstance(columns, (list, tuple)):
        raise TypeError(f"columns must be a list or tuple, not {type(columns).__name__}")
    if not columns:
        raise ValueError("at least one column is required")
    seen: set[str] = set()
    for column in columns:
        if not isinstance(column, Column):
            raise TypeError(f"columns must hold Column instances, not {type(column).__name__}")
        if column.key in seen:
            raise ValueError(f"duplicate column key: {column.key!r}")
        seen.add(column.key)
    if not isinstance(fmt, str):
        raise TypeError(f"fmt must be str, not {type(fmt).__name__}")
    if fmt not in FORMATS:
        raise ValueError(f"fmt must be one of {FORMATS}, not {fmt!r}")
    if sort_by is not None:
        if not isinstance(sort_by, str):
            raise TypeError(f"sort_by must be str or None, not {type(sort_by).__name__}")
        if sort_by not in seen:
            raise ValueError(f"sort_by names an unknown column: {sort_by!r}")


def render_table(
    records: list[Mapping[str, Any]] | tuple[Mapping[str, Any], ...],
    columns: list[Column] | tuple[Column, ...],
    *,
    fmt: str = "ascii",
    sort_by: str | None = None,
) -> str:
    """Render ``records`` as a table with one row per record.

    ``fmt`` is ``"ascii"`` (``+---+`` borders) or ``"markdown"`` (pipe table with
    alignment row).  ``sort_by`` optionally names a column to sort rows by.
    An empty ``records`` list yields the header alone.

    Raises ``TypeError`` for wrong argument or cell types, and ``ValueError``
    for empty or duplicate columns, unknown formats or columns, missing keys
    and non-finite floats.
    """
    _validate(records, columns, fmt, sort_by)

    rows: list[list[str]] = []
    for index, record in enumerate(records):
        if not isinstance(record, Mapping):
            raise TypeError(f"record {index} must be a mapping, not {type(record).__name__}")
        row: list[str] = []
        for column in columns:
            if column.key not in record:
                raise ValueError(f"record {index} is missing key {column.key!r}")
            row.append(format_cell(record[column.key]))
        rows.append(row)

    if sort_by is not None:
        sort_index = [column.key for column in columns].index(sort_by)
        rows.sort(key=lambda row: row[sort_index])

    markdown = fmt == "markdown"
    cells: list[list[str]] = []
    for row in [[column.header for column in columns], *rows]:
        rendered = []
        for text, column in zip(row, columns):
            text = truncate_text(text, column.max_width)
            if markdown:
                text = escape_markdown_cell(text)
            rendered.append(text)
        cells.append(rendered)
    header_cells, body_cells = cells[0], cells[1:]

    widths = [
        max(len(line[i]) for line in cells) for i in range(len(columns))
    ]

    def line(values: list[str]) -> str:
        padded = [
            _pad(value, width, column.align)
            for value, width, column in zip(values, widths, columns)
        ]
        return "| " + " | ".join(padded) + " |"

    if markdown:
        rule = "| " + " | ".join(
            _markdown_rule(width, column.align) for width, column in zip(widths, columns)
        ) + " |"
        out = [line(header_cells), rule]
        out.extend(line(row) for row in body_cells)
    else:
        border = "+" + "+".join("-" * (width + 2) for width in widths) + "+"
        out = [border, line(header_cells), border]
        out.extend(line(row) for row in body_cells)
        out.append(border)
    return "\n".join(out)
