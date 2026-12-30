"""Deterministic ASCII and Markdown tables from structured records (variant d30a-205).

``render_table`` turns a sequence of mappings into a bordered ASCII table or a
GitHub-flavoured Markdown table.  Each :class:`Column` selects a record key and
may set a header, an :class:`Align` value and a ``max_width``; cells wider than
``max_width`` are cut and end in :data:`ELLIPSIS`.

Cell text is escaped before it is measured: backslashes are doubled, ``\\n``,
``\\r`` and ``\\t`` become their visible two-character forms and every other
control character becomes ``\\xNN``.  Markdown output additionally escapes
``|`` as ``\\|``.  Truncation never splits an escape sequence.

Input is validated strictly: unsupported cell types, non-finite floats,
missing keys, duplicate columns and malformed options raise ``TypeError`` or
``ValueError``.  Row order is the input order unless ``sort_by`` is given, in
which case a stable sort is used, so identical input always yields identical
output.  Widths count code points, so wide East Asian characters are treated
as one column.  Only the standard library is used.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import Enum
from typing import Union

__all__ = [
    "ELLIPSIS",
    "MIN_TRUNCATE_WIDTH",
    "Align",
    "Cell",
    "Column",
    "TableFormat",
    "format_value",
    "render_table",
]

Cell = Union[str, int, float, bool, None]

ELLIPSIS = "..."
MIN_TRUNCATE_WIDTH = len(ELLIPSIS) + 1
MARKDOWN_MIN_WIDTH = 3

_NAMED_ESCAPES = {"\\": "\\\\", "\n": "\\n", "\r": "\\r", "\t": "\\t"}


class Align(Enum):
    LEFT = "left"
    RIGHT = "right"
    CENTER = "center"


class TableFormat(Enum):
    ASCII = "ascii"
    MARKDOWN = "markdown"


@dataclass(frozen=True)
class Column:
    """One table column: the record ``key`` it shows and how to lay it out."""

    key: str
    header: str | None = None
    align: Align = Align.LEFT
    max_width: int | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.key, str):
            raise TypeError(f"column key must be a str, got {type(self.key).__name__}")
        if not self.key:
            raise ValueError("column key must not be empty")
        if self.header is not None:
            if not isinstance(self.header, str):
                raise TypeError(
                    f"column header must be a str or None, got {type(self.header).__name__}"
                )
            if not self.header:
                raise ValueError("column header must not be empty")
        if not isinstance(self.align, Align):
            raise TypeError(f"column align must be an Align, got {self.align!r}")
        if self.max_width is not None:
            if isinstance(self.max_width, bool) or not isinstance(self.max_width, int):
                raise TypeError(f"max_width must be an int or None, got {self.max_width!r}")
            if self.max_width < MIN_TRUNCATE_WIDTH:
                raise ValueError(
                    f"max_width must be at least {MIN_TRUNCATE_WIDTH}, got {self.max_width}"
                )

    @property
    def title(self) -> str:
        return self.key if self.header is None else self.header


def format_value(value: Cell) -> str:
    """Return the unescaped text for one cell value.

    ``None`` is empty, booleans are ``true``/``false``, numbers use ``str``.
    """
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"cell value must be a finite number, got {value!r}")
        return repr(value)
    if isinstance(value, str):
        return value
    raise TypeError(f"unsupported cell type {type(value).__name__}")


def render_table(
    records: Sequence[Mapping[str, Cell]],
    columns: Sequence[Column | str] | None = None,
    *,
    fmt: TableFormat = TableFormat.ASCII,
    sort_by: str | None = None,
    descending: bool = False,
) -> str:
    """Render ``records`` as a table string ending in a newline.

    ``columns`` may mix :class:`Column` objects and bare keys; when omitted,
    the sorted union of all record keys is used.  Every record must provide
    every column key.  ``sort_by`` names a column key to order rows by
    (``None`` < booleans < numbers < strings); ties keep input order.
    """
    if not isinstance(fmt, TableFormat):
        raise TypeError(f"fmt must be a TableFormat, got {fmt!r}")
    if not isinstance(descending, bool):
        raise TypeError(f"descending must be a bool, got {descending!r}")
    rows = _validate_records(records)
    cols = _resolve_columns(columns, rows)
    keys = [col.key for col in cols]

    for index, row in enumerate(rows):
        missing = [key for key in keys if key not in row]
        if missing:
            raise ValueError(f"record {index} is missing keys: {', '.join(missing)}")
        for key in keys:
            format_value(row[key])  # rejects bad cells before sorting compares them

    if sort_by is not None:
        if not isinstance(sort_by, str):
            raise TypeError(f"sort_by must be a str or None, got {sort_by!r}")
        if sort_by not in keys:
            raise ValueError(f"sort_by {sort_by!r} is not a column key")
        rows = sorted(rows, key=lambda row: _sort_key(row[sort_by]), reverse=descending)

    header = [_fit(col.title, col, fmt) for col in cols]
    body = [[_fit(format_value(row[col.key]), col, fmt) for col in cols] for row in rows]

    floor = MARKDOWN_MIN_WIDTH if fmt is TableFormat.MARKDOWN else 1
    widths = [
        max([floor, len(header[i])] + [len(line[i]) for line in body])
        for i in range(len(cols))
    ]

    if fmt is TableFormat.MARKDOWN:
        lines = [
            _row_line(header, widths, [Align.LEFT] * len(cols)),
            "| " + " | ".join(_markdown_rule(col.align, w) for col, w in zip(cols, widths)) + " |",
        ]
        lines += [_row_line(line, widths, [col.align for col in cols]) for line in body]
    else:
        border = "+" + "+".join("-" * (w + 2) for w in widths) + "+"
        lines = [border, _row_line(header, widths, [Align.LEFT] * len(cols)), border]
        lines += [_row_line(line, widths, [col.align for col in cols]) for line in body]
        if body:
            lines.append(border)
    return "\n".join(lines) + "\n"


def _validate_records(records: object) -> list[Mapping[str, Cell]]:
    if isinstance(records, (str, bytes)) or not isinstance(records, Sequence):
        raise TypeError(f"records must be a sequence of mappings, got {type(records).__name__}")
    rows = list(records)
    for index, row in enumerate(rows):
        if not isinstance(row, Mapping):
            raise TypeError(f"record {index} must be a mapping, got {type(row).__name__}")
        for key in row:
            if not isinstance(key, str):
                raise TypeError(f"record {index} has a non-str key {key!r}")
    return rows


def _resolve_columns(
    columns: object, rows: list[Mapping[str, Cell]]
) -> list[Column]:
    if columns is None:
        keys = sorted({key for row in rows for key in row})
        if not keys:
            raise ValueError("cannot infer columns: no records with keys")
        return [Column(key) for key in keys]
    if isinstance(columns, (str, bytes)) or not isinstance(columns, Sequence):
        raise TypeError(f"columns must be a sequence, got {type(columns).__name__}")
    if not columns:
        raise ValueError("columns must not be empty")
    resolved = []
    for col in columns:
        if isinstance(col, str):
            col = Column(col)
        elif not isinstance(col, Column):
            raise TypeError(f"column must be a Column or str, got {type(col).__name__}")
        resolved.append(col)
    seen: set[str] = set()
    for col in resolved:
        if col.key in seen:
            raise ValueError(f"duplicate column key {col.key!r}")
        seen.add(col.key)
    return resolved


def _sort_key(value: Cell) -> tuple[int, object]:
    if value is None:
        return (0, 0)
    if isinstance(value, bool):
        return (1, value)
    if isinstance(value, str):
        return (3, value)
    return (2, value)


def _escape_tokens(text: str, fmt: TableFormat) -> list[str]:
    tokens = []
    for char in text:
        if char in _NAMED_ESCAPES:
            tokens.append(_NAMED_ESCAPES[char])
        elif char == "|" and fmt is TableFormat.MARKDOWN:
            tokens.append("\\|")
        elif ord(char) < 0x20 or 0x7F <= ord(char) <= 0x9F:
            tokens.append(f"\\x{ord(char):02x}")
        else:
            tokens.append(char)
    return tokens


def _fit(text: str, col: Column, fmt: TableFormat) -> str:
    tokens = _escape_tokens(text, fmt)
    escaped = "".join(tokens)
    if col.max_width is None or len(escaped) <= col.max_width:
        return escaped
    budget = col.max_width - len(ELLIPSIS)
    kept: list[str] = []
    used = 0
    for token in tokens:
        if used + len(token) > budget:
            break
        kept.append(token)
        used += len(token)
    return "".join(kept) + ELLIPSIS


def _pad(text: str, width: int, align: Align) -> str:
    if align is Align.RIGHT:
        return text.rjust(width)
    if align is Align.CENTER:
        return text.center(width)
    return text.ljust(width)


def _row_line(cells: list[str], widths: list[int], aligns: list[Align]) -> str:
    padded = (_pad(cell, w, a) for cell, w, a in zip(cells, widths, aligns))
    return "| " + " | ".join(padded) + " |"


def _markdown_rule(align: Align, width: int) -> str:
    if align is Align.RIGHT:
        return "-" * (width - 1) + ":"
    if align is Align.CENTER:
        return ":" + "-" * (width - 2) + ":"
    return ":" + "-" * (width - 1)
