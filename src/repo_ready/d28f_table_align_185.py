"""Deterministic ASCII and Markdown tables from structured records (variant d28f-185).

``format_table`` renders a sequence of mappings as either a GitHub-flavoured
Markdown table or a boxed ASCII table.  Each :class:`Column` names the record
key to read, an optional header, an alignment (``left``, ``right`` or
``center``) and an optional maximum width; longer cells are truncated with
:data:`ELLIPSIS`.

Cell values may be ``str``, ``int``, ``float``, ``bool`` or ``None``; anything
else is rejected.  Line breaks and tabs inside a cell become single spaces,
other control characters are rejected, and Markdown output escapes ``\\`` and
``|``.  When no columns are given they are derived from the sorted union of
record keys, so identical input always yields identical output.  Widths are
measured in code points.  Only the standard library is used.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

__all__ = [
    "ALIGNMENTS",
    "ELLIPSIS",
    "STYLES",
    "Column",
    "format_cell",
    "format_table",
    "truncate",
]

Alignment = Literal["left", "right", "center"]
Style = Literal["markdown", "ascii"]

ALIGNMENTS: tuple[str, ...] = ("left", "right", "center")
STYLES: tuple[str, ...] = ("markdown", "ascii")
ELLIPSIS = "..."
# Markdown delimiter rows need at least three characters (":-:").
_MARKDOWN_MIN_WIDTH = 3

_LINE_BREAK_RE = re.compile(r"\r\n|[\r\n\t]")
_CONTROL_RE = re.compile(r"[\x00-\x1f\x7f]")


@dataclass(frozen=True)
class Column:
    """One table column: the record ``key`` to read and how to display it."""

    key: str
    header: str | None = None
    align: Alignment = "left"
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
        """The header text shown for this column."""
        return self.key if self.header is None else self.header


def truncate(text: str, max_width: int | None) -> str:
    """Shorten ``text`` to ``max_width`` characters, ending in :data:`ELLIPSIS` if it fits."""
    if max_width is None or len(text) <= max_width:
        return text
    if max_width <= len(ELLIPSIS):
        return text[:max_width]
    return text[: max_width - len(ELLIPSIS)] + ELLIPSIS


def format_cell(value: object) -> str:
    """Convert a cell value to single-line text.

    ``None`` becomes an empty string and booleans become ``true``/``false``.
    Raises ``TypeError`` for unsupported types and ``ValueError`` for control
    characters other than line breaks and tabs.
    """
    if value is None:
        text = ""
    elif isinstance(value, bool):
        text = "true" if value else "false"
    elif isinstance(value, (int, float, str)):
        text = str(value)
    else:
        raise TypeError(f"unsupported cell value type: {type(value).__name__}")
    text = _LINE_BREAK_RE.sub(" ", text)
    if _CONTROL_RE.search(text):
        raise ValueError("cell text contains control characters")
    return text


def _escape_markdown(text: str) -> str:
    return text.replace("\\", "\\\\").replace("|", "\\|")


def _pad(text: str, width: int, align: Alignment) -> str:
    gap = width - len(text)
    if align == "right":
        return " " * gap + text
    if align == "center":
        left = gap // 2
        return " " * left + text + " " * (gap - left)
    return text + " " * gap


def _validate_records(records: Sequence[Mapping[str, object]]) -> None:
    if isinstance(records, (str, bytes)) or not isinstance(records, Sequence):
        raise TypeError("records must be a sequence of mappings")
    for index, record in enumerate(records):
        if not isinstance(record, Mapping):
            raise TypeError(f"record {index} must be a mapping, got {type(record).__name__}")
        for key in record:
            if not isinstance(key, str):
                raise TypeError(f"record {index} has a non-string key: {key!r}")


def _resolve_columns(
    records: Sequence[Mapping[str, object]], columns: Sequence[Column] | None
) -> tuple[Column, ...]:
    if columns is None:
        return tuple(Column(key) for key in sorted({key for record in records for key in record}))
    if isinstance(columns, (str, bytes)) or not isinstance(columns, Sequence):
        raise TypeError("columns must be a sequence of Column objects")
    seen: set[str] = set()
    for column in columns:
        if not isinstance(column, Column):
            raise TypeError(f"columns must contain Column objects, got {type(column).__name__}")
        if column.key in seen:
            raise ValueError(f"duplicate column key: {column.key!r}")
        seen.add(column.key)
    return tuple(columns)


def format_table(
    records: Sequence[Mapping[str, object]],
    columns: Sequence[Column] | None = None,
    *,
    style: Style = "markdown",
) -> str:
    """Render ``records`` as a Markdown or ASCII table.

    Records missing a column key render an empty cell.  With no columns (none
    given and no record keys) the result is an empty string; with columns but
    no records only the header is rendered.  The result has no trailing
    newline.
    """
    if style not in STYLES:
        raise ValueError(f"style must be one of {STYLES}, got {style!r}")
    _validate_records(records)
    resolved = _resolve_columns(records, columns)
    if not resolved:
        return ""

    escape = _escape_markdown if style == "markdown" else (lambda text: text)
    header = [escape(truncate(format_cell(col.title), col.max_width)) for col in resolved]
    rows = [
        [escape(truncate(format_cell(record.get(col.key)), col.max_width)) for col in resolved]
        for record in records
    ]
    min_width = _MARKDOWN_MIN_WIDTH if style == "markdown" else 1
    widths = [
        max([min_width, len(header[i])] + [len(row[i]) for row in rows])
        for i in range(len(resolved))
    ]

    def render_row(cells: list[str]) -> str:
        padded = (_pad(cell, w, col.align) for cell, w, col in zip(cells, widths, resolved))
        return "| " + " | ".join(padded) + " |"

    if style == "markdown":
        delimiters = (_markdown_delimiter(w, col.align) for w, col in zip(widths, resolved))
        lines = [render_row(header), "| " + " | ".join(delimiters) + " |"]
        lines.extend(render_row(row) for row in rows)
        return "\n".join(lines)

    border = "+" + "+".join("-" * (w + 2) for w in widths) + "+"
    lines = [border, render_row(header), border]
    if rows:
        lines.extend(render_row(row) for row in rows)
        lines.append(border)
    return "\n".join(lines)


def _markdown_delimiter(width: int, align: Alignment) -> str:
    if align == "right":
        return "-" * (width - 1) + ":"
    if align == "center":
        return ":" + "-" * (width - 2) + ":"
    return ":" + "-" * (width - 1)
