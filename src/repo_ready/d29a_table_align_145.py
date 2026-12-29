"""Deterministic ASCII and Markdown tables from structured records (d29a-145).

``render_table`` takes a sequence of mapping records and a sequence of
:class:`Column` definitions and returns a table string.  Each column has a
key, a header, an alignment (``"left"``, ``"right"`` or ``"center"``) and an
optional ``max_width``; cells wider than that are truncated with ``...``.

Two styles are supported:

* ``"markdown"`` -- a pipe table whose separator row carries the alignment
  markers (``:---``, ``---:``, ``:---:``).  ``\\`` and ``|`` are backslash
  escaped and line breaks are flattened to spaces so a cell cannot break the
  row.
* ``"ascii"`` -- a box of ``+``, ``-`` and ``|`` characters.  Non-ASCII text is
  replaced with ``?`` so the output is pure ASCII.

Cell values may be ``str``, ``int``, finite ``float``, ``bool`` or ``None``
(rendered as an empty cell).  Anything else, non-finite floats and records
with non-string keys are rejected.  Records are emitted in input order unless
``sort_by`` names a column, in which case rows are sorted stably by their
rendered text.  Identical input always yields identical output.

Only the standard library is used.
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

__all__ = [
    "ALIGNMENTS",
    "STYLES",
    "Column",
    "TableAlignError",
    "escape_cell",
    "format_cell",
    "render_table",
    "truncate_cell",
]

Alignment = Literal["left", "right", "center"]
Style = Literal["markdown", "ascii"]

ALIGNMENTS: tuple[str, ...] = ("left", "right", "center")
STYLES: tuple[str, ...] = ("markdown", "ascii")
ELLIPSIS = "..."
MIN_COLUMN_WIDTH = 3

_LINE_BREAK_RE = re.compile(r"[\r\n\t\v\f\x1c-\x1e\x85\u2028\u2029]")
_CONTROL_RE = re.compile(r"[\x00-\x1f\x7f]")


class TableAlignError(ValueError):
    """Raised when table input is malformed or out of range."""


@dataclass(frozen=True)
class Column:
    """One table column: which record ``key`` to show, its header and layout.

    ``max_width`` of ``None`` means no truncation; otherwise it is an integer
    of at least 1 bounding the rendered width of the column, header included.
    """

    key: str
    header: str
    align: Alignment = "left"
    max_width: int | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.key, str) or not self.key:
            raise TableAlignError("column key must be a non-empty string")
        if not isinstance(self.header, str):
            raise TableAlignError("column header must be a string")
        if not isinstance(self.align, str) or self.align not in ALIGNMENTS:
            raise TableAlignError(f"column align must be one of {', '.join(ALIGNMENTS)}")
        if self.max_width is not None:
            if isinstance(self.max_width, bool) or not isinstance(self.max_width, int):
                raise TableAlignError("column max_width must be an int or None")
            if self.max_width < 1:
                raise TableAlignError("column max_width must be at least 1")


def _check_style(style: Any) -> Style:
    if not isinstance(style, str):
        raise TypeError("style must be a string")
    if style not in STYLES:
        raise TableAlignError(f"style must be one of {', '.join(STYLES)}")
    return style  # type: ignore[return-value]


def format_cell(value: object) -> str:
    """Return the plain text for one record value (before escaping).

    ``None`` becomes ``""``; ``str``, ``int``, ``bool`` and finite ``float``
    are converted with their deterministic ``str``/``repr`` form.  Other types
    raise ``TypeError``; non-finite floats and integers too large to convert
    raise ``TableAlignError``.
    """
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        try:
            return str(value)
        except ValueError as exc:  # integer exceeds the interpreter's digit limit
            raise TableAlignError("integer value is too large to format") from exc
    if isinstance(value, float):
        if not math.isfinite(value):
            raise TableAlignError("float cell values must be finite")
        return repr(value)
    raise TypeError(f"unsupported cell value type: {type(value).__name__}")


def _escape_char(char: str, style: str) -> str:
    if _LINE_BREAK_RE.match(char) or _CONTROL_RE.match(char):
        return " "
    if style == "markdown":
        if char == "\\":
            return "\\\\"
        if char == "|":
            return "\\|"
        return char
    return char if ord(char) < 128 else "?"


def escape_cell(text: str, style: str) -> str:
    """Escape already-formatted ``text`` so it fits on one table cell.

    Markdown: backslashes and pipes are backslash-escaped and line breaks or
    tabs become spaces.  ASCII: control characters become spaces and any
    non-ASCII character becomes ``?``.
    """
    if not isinstance(text, str):
        raise TypeError("cell text must be a string")
    style = _check_style(style)
    return "".join(_escape_char(char, style) for char in text)


def truncate_cell(text: str, max_width: int | None, style: str = "markdown") -> str:
    """Escape ``text`` for ``style`` and fit it into ``max_width`` columns.

    ``max_width`` bounds the rendered (escaped) width.  Text that is too wide
    is cut and ends in ``...``; widths below 4 cannot hold the ellipsis and
    cut the text without one.  ``None`` only escapes the text.
    """
    if not isinstance(text, str):
        raise TypeError("cell text must be a string")
    style = _check_style(style)
    if max_width is not None:
        if isinstance(max_width, bool) or not isinstance(max_width, int):
            raise TableAlignError("max_width must be an int or None")
        if max_width < 1:
            raise TableAlignError("max_width must be at least 1")
    pieces = [_escape_char(char, style) for char in text]
    escaped = "".join(pieces)
    if max_width is None or len(escaped) <= max_width:
        return escaped
    limit = max_width - len(ELLIPSIS) if max_width > len(ELLIPSIS) else max_width
    out: list[str] = []
    used = 0
    for piece in pieces:
        if used + len(piece) > limit:
            break
        out.append(piece)
        used += len(piece)
    result = "".join(out)
    if max_width > len(ELLIPSIS):
        result += ELLIPSIS
    return result


def _align(text: str, width: int, align: str) -> str:
    if align == "right":
        return text.rjust(width)
    if align == "center":
        return text.center(width)
    return text.ljust(width)


def _separator(width: int, align: str, style: str) -> str:
    if style == "ascii":
        return "-" * (width + 2)
    if align == "right":
        return "-" * (width - 1) + ":"
    if align == "center":
        return ":" + "-" * (width - 2) + ":"
    return ":" + "-" * (width - 1)


def _validate_columns(columns: Any) -> tuple[Column, ...]:
    if not isinstance(columns, (list, tuple)):
        raise TypeError("columns must be a list or tuple of Column")
    if not columns:
        raise TableAlignError("at least one column is required")
    for column in columns:
        if not isinstance(column, Column):
            raise TypeError("every column must be a Column")
    keys = [column.key for column in columns]
    if len(set(keys)) != len(keys):
        raise TableAlignError("column keys must be unique")
    return tuple(columns)


def _validate_records(records: Any, keys: Sequence[str]) -> list[Mapping[str, object]]:
    if isinstance(records, (str, bytes, bytearray, Mapping)) or not isinstance(records, Sequence):
        raise TypeError("records must be a list or tuple of mappings")
    checked: list[Mapping[str, object]] = []
    for index, record in enumerate(records):
        if not isinstance(record, Mapping):
            raise TypeError(f"record {index} must be a mapping")
        for name in record:
            if not isinstance(name, str):
                raise TypeError(f"record {index} has a non-string key")
        for key in keys:
            if key not in record:
                raise TableAlignError(f"record {index} is missing key {key!r}")
        checked.append(record)
    return checked


def render_table(
    records: Sequence[Mapping[str, object]],
    columns: Sequence[Column],
    *,
    style: str = "markdown",
    sort_by: str | None = None,
) -> str:
    """Render ``records`` as a Markdown or ASCII table and return the text.

    ``records`` is a list or tuple of mappings; each must contain every column
    key and only string keys.  ``columns`` is a non-empty list or tuple of
    :class:`Column` with unique keys.  ``sort_by`` optionally names a column
    key whose rendered text orders the rows (stable sort); otherwise input
    order is kept.  An empty ``records`` renders the header only.  The result
    ends with a newline.

    Raises ``TypeError`` for wrong container or value types and
    ``TableAlignError`` (a ``ValueError``) for bad values.
    """
    style = _check_style(style)
    cols = _validate_columns(columns)
    keys = [column.key for column in cols]
    if sort_by is not None and (not isinstance(sort_by, str) or sort_by not in keys):
        raise TableAlignError("sort_by must be None or one of the column keys")
    rows_in = _validate_records(records, keys)

    rows: list[list[str]] = []
    for record in rows_in:
        rows.append([format_cell(record[column.key]) for column in cols])
    if sort_by is not None:
        sort_index = keys.index(sort_by)
        rows.sort(key=lambda row: row[sort_index])

    cells: list[list[str]] = []
    for row in rows:
        cells.append(
            [
                truncate_cell(text, column.max_width, style)
                for text, column in zip(row, cols)
            ]
        )
    headers = [truncate_cell(column.header, column.max_width, style) for column in cols]

    widths = []
    for index, column in enumerate(cols):
        width = max([len(headers[index])] + [len(row[index]) for row in cells])
        widths.append(max(width, MIN_COLUMN_WIDTH))

    if style == "markdown":
        return _render_markdown(headers, cells, cols, widths)
    return _render_ascii(headers, cells, cols, widths)


def _render_markdown(
    headers: list[str], cells: list[list[str]], cols: tuple[Column, ...], widths: list[int]
) -> str:
    def line(values: list[str]) -> str:
        return "| " + " | ".join(
            _align(value, widths[i], cols[i].align) for i, value in enumerate(values)
        ) + " |"

    separator = "| " + " | ".join(
        _separator(widths[i], cols[i].align, "markdown") for i in range(len(cols))
    ) + " |"
    out = [line(headers), separator]
    out.extend(line(row) for row in cells)
    return "\n".join(out) + "\n"


def _render_ascii(
    headers: list[str], cells: list[list[str]], cols: tuple[Column, ...], widths: list[int]
) -> str:
    border = "+" + "+".join(_separator(widths[i], "left", "ascii") for i in range(len(cols))) + "+"

    def line(values: list[str]) -> str:
        return "|" + "|".join(
            " " + _align(value, widths[i], cols[i].align) + " " for i, value in enumerate(values)
        ) + "|"

    out = [border, line(headers), border]
    out.extend(line(row) for row in cells)
    out.append(border)
    return "\n".join(out) + "\n"
