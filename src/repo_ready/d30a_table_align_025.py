"""Deterministic ASCII and Markdown tables from structured records (variant d30a-025).

``format_table`` renders a list of mappings as either a boxed ASCII table or a
GitHub-flavoured Markdown table.  Each :class:`Column` names the record field
it shows, its header text, its alignment (``left``, ``right`` or ``center``)
and an optional maximum width; longer cells are cut on a whole-character
boundary and end in :data:`ELLIPSIS`.

Cell values may be ``str``, ``int``, finite ``float``, ``bool`` or ``None``
(rendered as an empty cell).  Backslashes and non-printable characters are
escaped (``\\n``, ``\\t``, ``\\x07`` ...) so every row stays on one line, and
Markdown output additionally escapes ``|``.  Widths are counted in code
points.  Columns default to the sorted union of record keys, rows keep their
input order unless ``sort_by`` is given (a stable sort), and identical input
always yields identical output.  Only the standard library is used.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal, Union

__all__ = [
    "ALIGNMENTS",
    "ELLIPSIS",
    "MIN_MAX_WIDTH",
    "STYLES",
    "CellValue",
    "Column",
    "format_table",
]

Alignment = Literal["left", "right", "center"]
Style = Literal["ascii", "markdown"]
CellValue = Union[str, int, float, bool, None]

ALIGNMENTS: tuple[str, ...] = ("left", "right", "center")
STYLES: tuple[str, ...] = ("ascii", "markdown")
ELLIPSIS = "..."
# A truncated cell must keep at least one character of content before the ellipsis.
MIN_MAX_WIDTH = len(ELLIPSIS) + 1
# Markdown separators need room for ``:-:``.
_MARKDOWN_MIN_WIDTH = 3

_NAMED_ESCAPES = {"\\": "\\\\", "\n": "\\n", "\r": "\\r", "\t": "\\t"}


@dataclass(frozen=True)
class Column:
    """One table column: the record ``key`` it shows and how to lay it out.

    ``header`` defaults to ``key``.  ``max_width`` of ``None`` means unlimited;
    otherwise it must be an integer of at least :data:`MIN_MAX_WIDTH`.
    """

    key: str
    header: str | None = None
    align: Alignment = "left"
    max_width: int | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.key, str) or not self.key:
            raise ValueError("column key must be a non-empty string")
        if self.header is not None and not isinstance(self.header, str):
            raise TypeError(f"column {self.key!r}: header must be a string or None")
        if self.align not in ALIGNMENTS:
            raise ValueError(
                f"column {self.key!r}: align must be one of {', '.join(ALIGNMENTS)}, got {self.align!r}"
            )
        if self.max_width is not None:
            if isinstance(self.max_width, bool) or not isinstance(self.max_width, int):
                raise TypeError(f"column {self.key!r}: max_width must be an integer or None")
            if self.max_width < MIN_MAX_WIDTH:
                raise ValueError(
                    f"column {self.key!r}: max_width must be at least {MIN_MAX_WIDTH}, got {self.max_width}"
                )

    @property
    def title(self) -> str:
        """The header text shown for this column."""
        return self.key if self.header is None else self.header


def _escape_char(char: str, style: str) -> str:
    if char in _NAMED_ESCAPES:
        return _NAMED_ESCAPES[char]
    if char == "|" and style == "markdown":
        return "\\|"
    if char == " " or char.isprintable():
        return char
    code = ord(char)
    if code <= 0xFF:
        return f"\\x{code:02x}"
    if code <= 0xFFFF:
        return f"\\u{code:04x}"
    return f"\\U{code:08x}"


def _render_cell(text: str, style: str, max_width: int | None) -> str:
    """Escape ``text`` and truncate it so it fits in ``max_width`` code points.

    Truncation never splits an escape sequence, so the result stays unambiguous.
    """
    units = [_escape_char(char, style) for char in text]
    if max_width is None or sum(len(unit) for unit in units) <= max_width:
        return "".join(units)
    budget = max_width - len(ELLIPSIS)
    kept: list[str] = []
    for unit in units:
        if len(unit) > budget:
            break
        kept.append(unit)
        budget -= len(unit)
    return "".join(kept) + ELLIPSIS


def _value_text(value: object, key: str, row: int) -> str:
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, str):
        return value
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"record {row}: field {key!r} must be a finite number, got {value!r}")
        return repr(value)
    raise TypeError(
        f"record {row}: field {key!r} has unsupported type {type(value).__name__}"
    )


def _sort_key(value: object) -> tuple[int, object]:
    # None sorts first, then numbers (bools count as 0/1), then strings.
    if value is None:
        return (0, 0)
    if isinstance(value, str):
        return (2, value)
    return (1, value)


def _normalise_columns(columns: Sequence[Column | str]) -> list[Column]:
    if isinstance(columns, (str, bytes)) or not isinstance(columns, Sequence):
        raise TypeError("columns must be a sequence of Column objects or key strings")
    result: list[Column] = []
    seen: set[str] = set()
    for column in columns:
        if isinstance(column, str):
            column = Column(column)
        elif not isinstance(column, Column):
            raise TypeError(f"columns must hold Column objects or strings, got {type(column).__name__}")
        if column.key in seen:
            raise ValueError(f"duplicate column key {column.key!r}")
        seen.add(column.key)
        result.append(column)
    if not result:
        raise ValueError("at least one column is required")
    return result


def _validate_records(records: Sequence[Mapping[str, CellValue]]) -> None:
    if not isinstance(records, (list, tuple)):
        raise TypeError("records must be a list or tuple of mappings")
    for row, record in enumerate(records):
        if not isinstance(record, Mapping):
            raise TypeError(f"record {row} must be a mapping, got {type(record).__name__}")
        for key in record:
            if not isinstance(key, str) or not key:
                raise ValueError(f"record {row} has a key that is not a non-empty string: {key!r}")


def _pad(text: str, width: int, align: str) -> str:
    gap = width - len(text)
    if align == "right":
        return " " * gap + text
    if align == "center":
        left = gap // 2
        return " " * left + text + " " * (gap - left)
    return text + " " * gap


def _markdown_rule(width: int, align: str) -> str:
    if align == "right":
        return "-" * (width - 1) + ":"
    if align == "center":
        return ":" + "-" * (width - 2) + ":"
    return ":" + "-" * (width - 1)


def format_table(
    records: Sequence[Mapping[str, CellValue]],
    columns: Sequence[Column | str] | None = None,
    *,
    style: Style = "ascii",
    sort_by: str | None = None,
    descending: bool = False,
) -> str:
    """Render ``records`` as a table and return it without a trailing newline.

    ``columns`` defaults to the sorted union of all record keys; when given,
    every record key must belong to a column, and a missing field renders as
    an empty cell.  ``sort_by`` names a column key to order rows by (stable,
    ``None`` first, then numbers, then strings; reversed when ``descending``).

    Raises ``TypeError`` for values of the wrong type and ``ValueError`` for
    out-of-range or inconsistent input, including when no column exists.
    """
    if style not in STYLES:
        raise ValueError(f"style must be one of {', '.join(STYLES)}, got {style!r}")
    if not isinstance(descending, bool):
        raise TypeError("descending must be a bool")
    if sort_by is not None and not isinstance(sort_by, str):
        raise TypeError("sort_by must be a string or None")
    _validate_records(records)

    if columns is None:
        cols = _normalise_columns(sorted({key for record in records for key in record}))
    else:
        cols = _normalise_columns(columns)
    keys = {column.key for column in cols}
    for row, record in enumerate(records):
        unknown = sorted(set(record) - keys)
        if unknown:
            raise ValueError(f"record {row} has fields without a column: {', '.join(unknown)}")

    ordered = list(enumerate(records))
    if sort_by is not None:
        if sort_by not in keys:
            raise ValueError(f"sort_by {sort_by!r} is not a column key")
        sort_values = [_sort_key(record.get(sort_by)) for record in records]
        ranks = {rank for rank, _ in sort_values}
        if 1 in ranks and 2 in ranks:
            raise ValueError(f"cannot sort by {sort_by!r}: it mixes numbers and strings")
        ordered.sort(key=lambda item: sort_values[item[0]], reverse=descending)

    headers = [_render_cell(column.title, style, column.max_width) for column in cols]
    body = [
        [
            _render_cell(_value_text(record.get(column.key), column.key, row), style, column.max_width)
            for column in cols
        ]
        for row, record in ordered
    ]

    minimum = _MARKDOWN_MIN_WIDTH if style == "markdown" else 1
    widths = [
        max([minimum, len(headers[index])] + [len(cells[index]) for cells in body])
        for index in range(len(cols))
    ]

    def line(cells: list[str], aligns: list[str]) -> str:
        padded = (_pad(cell, width, align) for cell, width, align in zip(cells, widths, aligns))
        return "| " + " | ".join(padded) + " |"

    aligns = [column.align for column in cols]
    header_line = line(headers, aligns)
    rows = [line(cells, aligns) for cells in body]

    if style == "markdown":
        rule = "| " + " | ".join(_markdown_rule(w, a) for w, a in zip(widths, aligns)) + " |"
        return "\n".join([header_line, rule, *rows])
    border = "+" + "+".join("-" * (width + 2) for width in widths) + "+"
    return "\n".join([border, header_line, border, *rows, border])
