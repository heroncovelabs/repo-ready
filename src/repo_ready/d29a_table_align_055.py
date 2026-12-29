"""Render structured records as deterministic Markdown or ASCII tables.

Pure standard library (variant d29a-055, ``table_align``).

:func:`render_table` takes records as mappings and a sequence of
:class:`Column` definitions and returns a table string.  Each column selects
the record key it reads, its header, its alignment and an optional maximum
cell width.

- Values: ``None`` renders as an empty cell, ``str``, ``int``, ``float`` and
  ``bool`` render as text (``True``/``False`` as ``true``/``false``, floats
  must be finite).  Any other type raises :class:`TypeError`.
- Escaping: backslash and ``|`` are escaped as ``\\\\`` and ``\\|`` in both
  formats; line breaks and other control characters become spaces.  The ASCII
  format additionally replaces non-ASCII characters with ``?``.
- Truncation: a cell longer than ``max_width`` characters (counted after
  escaping) is cut and ends with ``...`` when ``max_width`` allows; an escape
  sequence is never split.
- Ordering: rows keep input order unless ``sort_by`` names columns, in which
  case rows are sorted by their rendered cell text in those columns (stable).

Invalid arguments raise :class:`TypeError` for wrong types and
:class:`ValueError` for wrong values, including records that lack a column key.
"""

from __future__ import annotations

import math
import unicodedata
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

__all__ = [
    "ALIGNMENTS",
    "ELLIPSIS",
    "FORMATS",
    "Align",
    "Column",
    "Fmt",
    "escape_cell",
    "render_table",
]

Align = Literal["left", "right", "center"]
Fmt = Literal["markdown", "ascii"]

ALIGNMENTS: tuple[str, ...] = ("left", "right", "center")
FORMATS: tuple[str, ...] = ("markdown", "ascii")
ELLIPSIS = "..."

_MIN_MARKDOWN_WIDTH = 3


@dataclass(frozen=True)
class Column:
    """One output column.

    ``key`` is the record key read for this column, ``header`` the heading
    text, ``align`` one of :data:`ALIGNMENTS` and ``max_width`` an optional
    cell width limit of at least 1 (``None`` means unlimited).
    """

    key: str
    header: str
    align: Align = "left"
    max_width: int | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.key, str):
            raise TypeError("Column.key must be a str")
        if self.key == "":
            raise ValueError("Column.key must not be empty")
        if not isinstance(self.header, str):
            raise TypeError("Column.header must be a str")
        if not isinstance(self.align, str):
            raise TypeError("Column.align must be a str")
        if self.align not in ALIGNMENTS:
            raise ValueError(f"Column.align must be one of {ALIGNMENTS}, not {self.align!r}")
        if self.max_width is not None:
            if isinstance(self.max_width, bool) or not isinstance(self.max_width, int):
                raise TypeError("Column.max_width must be an int or None")
            if self.max_width < 1:
                raise ValueError("Column.max_width must be at least 1")


def _check_fmt(fmt: object) -> None:
    if not isinstance(fmt, str):
        raise TypeError("fmt must be a str")
    if fmt not in FORMATS:
        raise ValueError(f"fmt must be one of {FORMATS}, not {fmt!r}")


def _is_control(char: str) -> bool:
    return unicodedata.category(char) == "Cc"


def _escape_pieces(text: str, fmt: str) -> list[str]:
    """Return the output piece for each character of ``text``."""
    pieces: list[str] = []
    for char in text:
        if char in "\r\n" or _is_control(char):
            pieces.append(" ")
        elif char in "\\|":
            pieces.append("\\" + char)
        elif fmt == "ascii" and ord(char) > 126:
            pieces.append("?")
        else:
            pieces.append(char)
    return pieces


def _value_text(value: object, key: str) -> str:
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, str):
        return value
    if isinstance(value, int):
        try:
            return str(value)
        except ValueError as exc:  # int exceeds the interpreter's digit limit
            raise ValueError(f"value for {key!r} is too large to render") from exc
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"value for {key!r} must be finite")
        return repr(value)
    raise TypeError(
        f"value for {key!r} must be None, str, int, float or bool, not {type(value).__name__}"
    )


def _fit(pieces: list[str], max_width: int | None) -> str:
    """Join escaped pieces, cutting to ``max_width`` characters if needed."""
    text = "".join(pieces)
    if max_width is None or len(text) <= max_width:
        return text
    if max_width <= len(ELLIPSIS):
        budget = max_width
        tail = ""
    else:
        budget = max_width - len(ELLIPSIS)
        tail = ELLIPSIS
    kept: list[str] = []
    used = 0
    for piece in pieces:
        if used + len(piece) > budget:
            break
        kept.append(piece)
        used += len(piece)
    return "".join(kept) + tail


def escape_cell(value: object, fmt: Fmt = "markdown", max_width: int | None = None) -> str:
    """Return the escaped, optionally truncated, text of one cell value."""
    _check_fmt(fmt)
    if max_width is not None:
        if isinstance(max_width, bool) or not isinstance(max_width, int):
            raise TypeError("max_width must be an int or None")
        if max_width < 1:
            raise ValueError("max_width must be at least 1")
    text = _value_text(value, "value")
    return _fit(_escape_pieces(text, fmt), max_width)


def _pad(text: str, width: int, align: str) -> str:
    gap = width - len(text)
    if align == "right":
        return " " * gap + text
    if align == "center":
        left = gap // 2
        return " " * left + text + " " * (gap - left)
    return text + " " * gap


def _markdown_separator(width: int, align: str) -> str:
    if align == "right":
        return "-" * (width - 1) + ":"
    if align == "center":
        return ":" + "-" * (width - 2) + ":"
    return ":" + "-" * (width - 1)


def _validate_columns(columns: object) -> tuple[Column, ...]:
    if isinstance(columns, (str, bytes, Mapping)) or not isinstance(columns, Sequence):
        raise TypeError("columns must be a sequence of Column")
    cols: list[Column] = []
    for column in columns:
        if not isinstance(column, Column):
            raise TypeError("columns must contain only Column instances")
        cols.append(column)
    if not cols:
        raise ValueError("at least one column is required")
    seen: set[str] = set()
    for column in cols:
        if column.key in seen:
            raise ValueError(f"duplicate column key {column.key!r}")
        seen.add(column.key)
    return tuple(cols)


def _validate_sort(sort_by: object, keys: set[str]) -> tuple[str, ...]:
    if sort_by is None:
        return ()
    if isinstance(sort_by, (str, bytes, Mapping)) or not isinstance(sort_by, Sequence):
        raise TypeError("sort_by must be None or a sequence of column keys")
    names: list[str] = []
    for name in sort_by:
        if not isinstance(name, str):
            raise TypeError("sort_by entries must be str")
        if name not in keys:
            raise ValueError(f"sort_by names unknown column key {name!r}")
        names.append(name)
    return tuple(names)


def _validate_records(records: object) -> list[Mapping[str, Any]]:
    if isinstance(records, (str, bytes, Mapping)) or not isinstance(records, Iterable):
        raise TypeError("records must be an iterable of mappings")
    rows: list[Mapping[str, Any]] = []
    for record in records:
        if not isinstance(record, Mapping):
            raise TypeError("each record must be a mapping")
        rows.append(record)
    return rows


def render_table(
    records: Iterable[Mapping[str, Any]],
    columns: Sequence[Column],
    *,
    fmt: Fmt = "markdown",
    sort_by: Sequence[str] | None = None,
) -> str:
    """Render ``records`` as a table with one row per record.

    ``fmt`` is ``"markdown"`` or ``"ascii"``.  ``sort_by`` optionally names
    column keys to sort rows by (in that order).  The result has no trailing
    newline.
    """
    _check_fmt(fmt)
    cols = _validate_columns(columns)
    keys = {column.key for column in cols}
    sort_keys = _validate_sort(sort_by, keys)
    rows = _validate_records(records)

    cells: list[list[list[str]]] = []  # per row, per column: escaped pieces
    for record in rows:
        row: list[list[str]] = []
        for column in cols:
            if column.key not in record:
                raise ValueError(f"record is missing key {column.key!r}")
            text = _value_text(record[column.key], column.key)
            row.append(_escape_pieces(text, fmt))
        cells.append(row)

    rendered_rows = [
        [_fit(piece, column.max_width) for piece, column in zip(row, cols)] for row in cells
    ]
    if sort_keys:
        index = {column.key: i for i, column in enumerate(cols)}
        positions = [index[k] for k in sort_keys]
        order = sorted(
            range(len(rendered_rows)),
            key=lambda i: tuple(rendered_rows[i][p] for p in positions),
        )
        rendered_rows = [rendered_rows[i] for i in order]

    headers = [
        _fit(_escape_pieces(column.header, fmt), column.max_width) for column in cols
    ]
    widths = [
        max([len(headers[j])] + [len(row[j]) for row in rendered_rows])
        for j in range(len(cols))
    ]
    aligns = [column.align for column in cols]

    if fmt == "markdown":
        widths = [max(w, _MIN_MARKDOWN_WIDTH) for w in widths]
        head = "| " + " | ".join(_pad(h, w, a) for h, w, a in zip(headers, widths, aligns)) + " |"
        sep = "| " + " | ".join(
            _markdown_separator(w, a) for w, a in zip(widths, aligns)
        ) + " |"
        body = [
            "| " + " | ".join(_pad(c, w, a) for c, w, a in zip(row, widths, aligns)) + " |"
            for row in rendered_rows
        ]
        return "\n".join([head, sep, *body])

    border = "+" + "+".join("-" * (w + 2) for w in widths) + "+"

    def line(texts: list[str]) -> str:
        return "| " + " | ".join(_pad(t, w, a) for t, w, a in zip(texts, widths, aligns)) + " |"

    body = [line(row) for row in rendered_rows]
    return "\n".join([border, line(headers), border, *body, border])
