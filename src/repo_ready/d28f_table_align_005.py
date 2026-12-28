"""Deterministic ASCII and Markdown table rendering for structured records.

Records are mappings keyed by column name.  Every record must provide exactly
the declared columns; missing keys, unexpected keys and unsupported cell types
are rejected instead of being silently rendered.

Public API
----------
``Column``
    Frozen description of one column: ``name``, ``align`` (``"left"``,
    ``"right"`` or ``"center"``) and an optional ``max_width`` (in output
    characters).  Cells wider than ``max_width`` are truncated with ``...``
    when there is room for it.
``render_ascii_table(columns, records, *, sort_by=None)``
    ``+---+`` bordered plain-text table.  Control characters, backslashes and
    non-ASCII characters are escaped (``\\n``, ``\\\\``, ``\\x07``,
    ``\\u00e9``) so the output is always printable ASCII.
``render_markdown_table(columns, records, *, sort_by=None)``
    GitHub-flavoured Markdown pipe table.  ``|`` and ``\\`` are escaped,
    ``<``/``>`` are HTML-escaped, and line breaks become ``<br>``.

Cell values may be ``str``, ``int``, ``float`` (finite only), ``bool`` or
``None`` (rendered as an empty cell).  ``sort_by`` names a column whose
rendered text orders the rows; the sort is stable, so rows with equal keys keep
their input order.  Output depends only on the input, never on hashing order
or the environment.  Only the standard library is used.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

__all__ = [
    "ALIGNMENTS",
    "Column",
    "render_ascii_table",
    "render_markdown_table",
]

Align = Literal["left", "right", "center"]
ALIGNMENTS: tuple[str, ...] = ("left", "right", "center")

_ELLIPSIS = "..."
_CELL_TYPES = (str, int, float, bool, type(None))


@dataclass(frozen=True)
class Column:
    """One table column.

    ``max_width`` of ``None`` means the column is never truncated.
    """

    name: str
    align: str = "left"
    max_width: int | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.name, str):
            raise TypeError(f"column name must be str, not {type(self.name).__name__}")
        if not self.name:
            raise ValueError("column name must not be empty")
        if not isinstance(self.align, str):
            raise TypeError(f"column align must be str, not {type(self.align).__name__}")
        if self.align not in ALIGNMENTS:
            raise ValueError(f"column align must be one of {ALIGNMENTS}, not {self.align!r}")
        if self.max_width is not None:
            if isinstance(self.max_width, bool) or not isinstance(self.max_width, int):
                raise TypeError("column max_width must be int or None")
            if self.max_width < 1:
                raise ValueError("column max_width must be at least 1")


# ---------------------------------------------------------------------------
# Escaping: each character maps to one output piece, so truncation can never
# split an escape sequence.
# ---------------------------------------------------------------------------

_ASCII_SIMPLE = {"\\": "\\\\", "\n": "\\n", "\r": "\\r", "\t": "\\t"}


def _escape_ascii(char: str) -> str:
    if char in _ASCII_SIMPLE:
        return _ASCII_SIMPLE[char]
    code = ord(char)
    if 0x20 <= code < 0x7F:
        return char
    if code < 0x100:
        return f"\\x{code:02x}"
    if code < 0x10000:
        return f"\\u{code:04x}"
    return f"\\U{code:08x}"


_MARKDOWN_SIMPLE = {
    "\\": "\\\\",
    "|": "\\|",
    "<": "&lt;",
    ">": "&gt;",
    "\n": "<br>",
    "\r": "",
}


def _escape_markdown(char: str) -> str:
    if char in _MARKDOWN_SIMPLE:
        return _MARKDOWN_SIMPLE[char]
    code = ord(char)
    if code < 0x20 or code == 0x7F:
        return f"\\x{code:02x}"
    return char


# ---------------------------------------------------------------------------
# Validation helpers
# ---------------------------------------------------------------------------


def _validate_columns(columns: Any) -> tuple[Column, ...]:
    if not isinstance(columns, (list, tuple)):
        raise TypeError("columns must be a list or tuple of Column")
    if not columns:
        raise ValueError("at least one column is required")
    for column in columns:
        if not isinstance(column, Column):
            raise TypeError("every column must be a Column instance")
    names = [column.name for column in columns]
    seen: set[str] = set()
    for name in names:
        if name in seen:
            raise ValueError(f"duplicate column name: {name!r}")
        seen.add(name)
    return tuple(columns)


def _validate_sort_by(sort_by: Any, names: Sequence[str]) -> int | None:
    if sort_by is None:
        return None
    if not isinstance(sort_by, str):
        raise TypeError("sort_by must be a column name str or None")
    if sort_by not in names:
        raise ValueError(f"sort_by names an unknown column: {sort_by!r}")
    return names.index(sort_by)


def _cell_text(value: Any, column_name: str) -> str:
    if isinstance(value, bool):
        return "True" if value else "False"
    if isinstance(value, str):
        return value
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"cell {column_name!r} must be a finite float")
        return repr(value)
    if value is None:
        return ""
    raise TypeError(
        f"cell {column_name!r} has unsupported type {type(value).__name__}"
    )


def _normalize_records(
    columns: tuple[Column, ...], records: Any
) -> list[list[str]]:
    """Return rows of raw (unescaped) cell text, in the column order."""
    if not isinstance(records, (list, tuple)):
        raise TypeError("records must be a list or tuple of mappings")
    names = [column.name for column in columns]
    name_set = set(names)
    rows: list[list[str]] = []
    for index, record in enumerate(records):
        if not isinstance(record, Mapping):
            raise TypeError(f"record {index} must be a mapping, not {type(record).__name__}")
        for key in record.keys():
            if not isinstance(key, str):
                raise TypeError(f"record {index} has a non-str key: {key!r}")
        keys = set(record.keys())
        unknown = sorted(keys - name_set)
        if unknown:
            raise ValueError(f"record {index} has unknown keys: {unknown}")
        missing = [name for name in names if name not in keys]
        if missing:
            raise ValueError(f"record {index} is missing keys: {missing}")
        rows.append([_cell_text(record[name], name) for name in names])
    return rows


def _order_rows(rows: list[list[str]], sort_index: int | None) -> list[list[str]]:
    if sort_index is None:
        return rows
    return sorted(rows, key=lambda row: row[sort_index])


# ---------------------------------------------------------------------------
# Layout helpers
# ---------------------------------------------------------------------------


def _pieces(text: str, escape: Any) -> list[str]:
    return [escape(char) for char in text]


def _fit(pieces: list[str], max_width: int | None) -> str:
    """Join escaped pieces, truncating to ``max_width`` output characters."""
    total = sum(len(piece) for piece in pieces)
    if max_width is None or total <= max_width:
        return "".join(pieces)
    if max_width <= len(_ELLIPSIS):
        budget = max_width
        suffix = ""
    else:
        budget = max_width - len(_ELLIPSIS)
        suffix = _ELLIPSIS
    out: list[str] = []
    used = 0
    for piece in pieces:
        if used + len(piece) > budget:
            break
        out.append(piece)
        used += len(piece)
    return "".join(out) + suffix


def _pad(text: str, width: int, align: str) -> str:
    gap = width - len(text)
    if align == "right":
        return " " * gap + text
    if align == "center":
        left = gap // 2
        return " " * left + text + " " * (gap - left)
    return text + " " * gap


def _layout(
    columns: tuple[Column, ...],
    rows: list[list[str]],
    escape: Any,
    min_width: int,
) -> tuple[list[list[str]], list[str], list[int]]:
    """Return (header cells, body cells, widths), all escaped and truncated."""
    header = [
        _fit(_pieces(column.name, escape), column.max_width) for column in columns
    ]
    body = [
        [
            _fit(_pieces(text, escape), column.max_width)
            for text, column in zip(row, columns)
        ]
        for row in rows
    ]
    widths: list[int] = []
    for index in range(len(columns)):
        width = len(header[index])
        for row in body:
            width = max(width, len(row[index]))
        widths.append(max(width, min_width))
    return body, header, widths


# ---------------------------------------------------------------------------
# Public renderers
# ---------------------------------------------------------------------------


def render_ascii_table(
    columns: Any,
    records: Any,
    *,
    sort_by: str | None = None,
) -> str:
    """Render records as a ``+---+`` bordered ASCII table (no trailing newline)."""
    cols = _validate_columns(columns)
    names = [column.name for column in cols]
    sort_index = _validate_sort_by(sort_by, names)
    rows = _order_rows(_normalize_records(cols, records), sort_index)
    body, header, widths = _layout(cols, rows, _escape_ascii, min_width=0)

    def border() -> str:
        return "+" + "+".join("-" * (w + 2) for w in widths) + "+"

    def line(cells: list[str]) -> str:
        parts = [
            " " + _pad(cell, width, column.align) + " "
            for cell, width, column in zip(cells, widths, cols)
        ]
        return "|" + "|".join(parts) + "|"

    out = [border(), line(header), border()]
    out.extend(line(row) for row in body)
    if body:
        out.append(border())
    return "\n".join(out)


def render_markdown_table(
    columns: Any,
    records: Any,
    *,
    sort_by: str | None = None,
) -> str:
    """Render records as a GitHub-flavoured Markdown pipe table (no trailing newline)."""
    cols = _validate_columns(columns)
    names = [column.name for column in cols]
    sort_index = _validate_sort_by(sort_by, names)
    rows = _order_rows(_normalize_records(cols, records), sort_index)
    body, header, widths = _layout(cols, rows, _escape_markdown, min_width=3)

    def line(cells: list[str]) -> str:
        parts = [
            " " + _pad(cell, width, column.align) + " "
            for cell, width, column in zip(cells, widths, cols)
        ]
        return "|" + "|".join(parts) + "|"

    def separator() -> str:
        parts = []
        for width, column in zip(widths, cols):
            if column.align == "right":
                dashes = "-" * (width - 1) + ":"
            elif column.align == "center":
                dashes = ":" + "-" * (width - 2) + ":"
            else:
                dashes = ":" + "-" * (width - 1)
            parts.append(" " + dashes + " ")
        return "|" + "|".join(parts) + "|"

    out = [line(header), separator()]
    out.extend(line(row) for row in body)
    return "\n".join(out)
