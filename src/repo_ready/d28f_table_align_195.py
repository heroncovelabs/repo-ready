"""Deterministic ASCII and Markdown tables from structured records.

``format_table`` renders a sequence of records (mappings from column key to a
scalar value) as either a boxed ASCII table or a GitHub-flavoured Markdown
table.  Each :class:`Column` selects a record key and controls its header,
alignment (``left``, ``right`` or ``center``) and an optional maximum width
beyond which cell text is truncated with :data:`ELLIPSIS`.

Cell text is escaped so a value can never break the table layout: control
characters become visible backslash escapes (``\\n``, ``\\t``, ``\\x1b``, ...)
and, in Markdown, ``|`` becomes ``\\|``.  When no columns are given they are
inferred as the sorted union of all record keys, and rows can be sorted
stably by one column, so identical input always yields identical output.
Only the standard library is used.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

__all__ = [
    "ALIGNMENTS",
    "Column",
    "ELLIPSIS",
    "MIN_MAX_WIDTH",
    "STYLES",
    "escape_cell",
    "format_table",
    "truncate",
]

ALIGNMENTS = ("left", "right", "center")
STYLES = ("ascii", "markdown")
ELLIPSIS = "..."
MIN_MAX_WIDTH = len(ELLIPSIS) + 1

Scalar = str | int | float | bool | None

_CONTROL_ESCAPES = {"\n": "\\n", "\r": "\\r", "\t": "\\t"}


@dataclass(frozen=True)
class Column:
    """One table column: the record ``key`` it shows and how to render it."""

    key: str
    header: str | None = None
    align: str = "left"
    max_width: int | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.key, str) or not self.key:
            raise ValueError("column key must be a non-empty string")
        if self.header is not None and not isinstance(self.header, str):
            raise TypeError("column header must be a string or None")
        if self.align not in ALIGNMENTS:
            raise ValueError(f"column align must be one of {ALIGNMENTS}, got {self.align!r}")
        if self.max_width is not None:
            if isinstance(self.max_width, bool) or not isinstance(self.max_width, int):
                raise TypeError("column max_width must be an int or None")
            if self.max_width < MIN_MAX_WIDTH:
                raise ValueError(f"column max_width must be at least {MIN_MAX_WIDTH}")

    @property
    def title(self) -> str:
        """The header text: ``header`` when set, otherwise ``key``."""
        return self.key if self.header is None else self.header


def escape_cell(text: str, *, markdown: bool = False) -> str:
    """Make ``text`` safe to place on a single table line.

    Control characters are replaced by backslash escapes; with ``markdown``
    the pipe character is escaped as well.
    """
    parts = []
    for char in text:
        if char in _CONTROL_ESCAPES:
            parts.append(_CONTROL_ESCAPES[char])
        elif ord(char) < 0x20 or ord(char) == 0x7F:
            parts.append(f"\\x{ord(char):02x}")
        elif markdown and char == "|":
            parts.append("\\|")
        else:
            parts.append(char)
    return "".join(parts)


def truncate(text: str, max_width: int | None) -> str:
    """Shorten ``text`` to ``max_width`` characters, ending in :data:`ELLIPSIS`."""
    if max_width is None or len(text) <= max_width:
        return text
    if max_width < MIN_MAX_WIDTH:
        raise ValueError(f"max_width must be at least {MIN_MAX_WIDTH}")
    return text[: max_width - len(ELLIPSIS)] + ELLIPSIS


def format_table(
    records: Sequence[Mapping[str, Scalar]],
    columns: Sequence[Column] | None = None,
    *,
    style: str = "ascii",
    sort_by: str | None = None,
    descending: bool = False,
    missing: str = "",
) -> str:
    """Render ``records`` as an ASCII or Markdown table.

    Values may be ``str``, ``int``, ``float`` (finite), ``bool`` or ``None``;
    ``None`` and absent keys render as ``missing``.  ``sort_by`` names a column
    key whose values must be all numbers or all strings (``None`` sorts last);
    the sort is stable.  The result ends with a newline.

    Raises ``TypeError`` for malformed records or arguments and ``ValueError``
    for invalid options, duplicate columns or uninferable columns.
    """
    if style not in STYLES:
        raise ValueError(f"style must be one of {STYLES}, got {style!r}")
    if not isinstance(missing, str):
        raise TypeError("missing must be a string")
    rows = _validate_records(records)
    cols = _resolve_columns(rows, columns)
    if sort_by is not None:
        rows = _sort_rows(rows, cols, sort_by, descending)

    markdown = style == "markdown"
    headers = [truncate(escape_cell(col.title, markdown=markdown), col.max_width) for col in cols]
    body = [
        [
            truncate(escape_cell(_cell_text(row.get(col.key), missing), markdown=markdown), col.max_width)
            for col in cols
        ]
        for row in rows
    ]
    min_width = 3 if markdown else 1
    widths = [
        max([min_width, len(headers[i])] + [len(line[i]) for line in body]) for i in range(len(cols))
    ]

    def render_row(cells: list[str]) -> str:
        padded = (_pad(cell, width, col.align) for cell, width, col in zip(cells, widths, cols))
        return "| " + " | ".join(padded) + " |"

    if markdown:
        rule = "| " + " | ".join(_markdown_rule(w, col.align) for w, col in zip(widths, cols)) + " |"
        lines = [render_row(headers), rule]
        lines.extend(render_row(line) for line in body)
    else:
        border = "+" + "+".join("-" * (w + 2) for w in widths) + "+"
        lines = [border, render_row(headers), border.replace("-", "=")]
        lines.extend(render_row(line) for line in body)
        lines.append(border)
    return "\n".join(lines) + "\n"


def _validate_records(records: Sequence[Mapping[str, Scalar]]) -> list[Mapping[str, Scalar]]:
    if isinstance(records, (str, bytes, Mapping)) or not isinstance(records, Sequence):
        raise TypeError("records must be a sequence of mappings")
    for index, record in enumerate(records):
        if not isinstance(record, Mapping):
            raise TypeError(f"record {index} must be a mapping, got {type(record).__name__}")
        for key, value in record.items():
            if not isinstance(key, str):
                raise TypeError(f"record {index} has a non-string key {key!r}")
            if value is not None and not isinstance(value, (str, int, float)):
                raise TypeError(f"record {index} key {key!r} has unsupported type {type(value).__name__}")
            if isinstance(value, float) and not math.isfinite(value):
                raise ValueError(f"record {index} key {key!r} must be a finite number")
    return list(records)


def _resolve_columns(rows: list[Mapping[str, Scalar]], columns: Sequence[Column] | None) -> list[Column]:
    if columns is None:
        keys = sorted({key for row in rows for key in row})
        if not keys:
            raise ValueError("cannot infer columns from records without keys")
        return [Column(key) for key in keys]
    if isinstance(columns, (str, bytes)) or not isinstance(columns, Sequence):
        raise TypeError("columns must be a sequence of Column")
    if not columns:
        raise ValueError("columns must not be empty")
    seen: set[str] = set()
    for col in columns:
        if not isinstance(col, Column):
            raise TypeError(f"columns must contain Column instances, got {type(col).__name__}")
        if col.key in seen:
            raise ValueError(f"duplicate column key {col.key!r}")
        seen.add(col.key)
    return list(columns)


def _sort_rows(
    rows: list[Mapping[str, Scalar]], cols: list[Column], sort_by: str, descending: bool
) -> list[Mapping[str, Scalar]]:
    if sort_by not in {col.key for col in cols}:
        raise ValueError(f"sort_by {sort_by!r} is not a column key")
    present = [row for row in rows if row.get(sort_by) is not None]
    absent = [row for row in rows if row.get(sort_by) is None]
    kinds = {isinstance(row[sort_by], str) for row in present}
    if len(kinds) > 1:
        raise TypeError(f"cannot sort column {sort_by!r} with mixed strings and numbers")
    ordered = sorted(present, key=lambda row: row[sort_by], reverse=descending)
    return ordered + absent


def _cell_text(value: Scalar, missing: str) -> str:
    if value is None:
        return missing
    if isinstance(value, bool):
        return "true" if value else "false"
    return str(value)


def _pad(text: str, width: int, align: str) -> str:
    if align == "right":
        return text.rjust(width)
    if align == "center":
        # Odd leftover space goes to the right; ``str.center`` varies by parity.
        left = (width - len(text)) // 2
        return (" " * left + text).ljust(width)
    return text.ljust(width)


def _markdown_rule(width: int, align: str) -> str:
    if align == "right":
        return "-" * (width - 1) + ":"
    if align == "center":
        return ":" + "-" * (width - 2) + ":"
    return ":" + "-" * (width - 1)
