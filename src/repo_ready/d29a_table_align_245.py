"""Deterministic ASCII/Markdown table rendering with alignment and escaping.

``render_table`` turns a sequence of mapping records into a GitHub-flavoured
Markdown table.  Columns are described by :class:`Column` objects, which carry
the header, the record key, the alignment and an optional maximum width.  Rows
keep their input order and every cell is padded to the widest value in its
column, so identical input always yields byte-identical output.

Cell text is normalised before rendering: ``None`` becomes an empty cell,
``bool``/``int``/``float`` values are converted with ``str``, line breaks and
tabs become single spaces, and any other control character is rejected.  Text
is then truncated to the column's ``max_width`` (with ``...`` when there is
room) and escaped so that ``\\`` and ``|`` cannot break the table structure.

Only the standard library is used.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

__all__ = [
    "ALIGNMENTS",
    "Column",
    "ELLIPSIS",
    "escape_cell",
    "normalize_cell",
    "render_table",
    "truncate",
]

Alignment = Literal["left", "center", "right"]

ALIGNMENTS: tuple[str, ...] = ("left", "center", "right")
ELLIPSIS = "..."
MIN_COLUMN_WIDTH = 3

_LINE_BREAKS = ("\r\n", "\r", "\n", "\t")


def _check_str(value: object, name: str) -> None:
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a str, got {type(value).__name__}")


def _check_width(width: object) -> None:
    if isinstance(width, bool) or not isinstance(width, int):
        raise TypeError(f"width must be an int, got {type(width).__name__}")
    if width < 1:
        raise ValueError(f"width must be at least 1, got {width}")


@dataclass(frozen=True)
class Column:
    """A table column: header text, record key, alignment and optional width cap."""

    header: str
    key: str
    align: str = "left"
    max_width: int | None = None

    def __post_init__(self) -> None:
        _check_str(self.header, "header")
        _check_str(self.key, "key")
        if not self.key:
            raise ValueError("key must not be empty")
        if self.align not in ALIGNMENTS:
            raise ValueError(
                f"align must be one of {', '.join(ALIGNMENTS)}, got {self.align!r}"
            )
        if self.max_width is not None:
            _check_width(self.max_width)


def truncate(text: str, width: int) -> str:
    """Return ``text`` shortened to at most ``width`` characters.

    Text longer than ``width`` ends in ``...`` when ``width`` leaves room for it;
    otherwise it is simply cut to ``width`` characters.
    """
    _check_str(text, "text")
    _check_width(width)
    if len(text) <= width:
        return text
    if width <= len(ELLIPSIS):
        return text[:width]
    return text[: width - len(ELLIPSIS)] + ELLIPSIS


def escape_cell(text: str) -> str:
    """Escape backslashes and pipes so the text cannot break a Markdown table."""
    _check_str(text, "text")
    return text.replace("\\", "\\\\").replace("|", "\\|")


def normalize_cell(value: object) -> str:
    """Convert a record value to single-line cell text.

    ``None`` maps to ``""``; ``str``, ``int``, ``float`` and ``bool`` values are
    converted to text.  Line breaks and tabs become spaces.  Any other control
    character raises ``ValueError``, and unsupported types raise ``TypeError``.
    """
    if value is None:
        return ""
    if isinstance(value, str):
        text = value
    elif isinstance(value, (bool, int, float)):
        text = str(value)
    else:
        raise TypeError(f"unsupported cell value type: {type(value).__name__}")
    for symbol in _LINE_BREAKS:
        text = text.replace(symbol, " ")
    for char in text:
        if ord(char) < 32 or ord(char) == 127:
            raise ValueError(f"cell contains control character {ord(char):#04x}")
    return text


def _pad(text: str, width: int, align: str) -> str:
    if align == "right":
        return text.rjust(width)
    if align == "center":
        return text.center(width)
    return text.ljust(width)


def _separator(width: int, align: str) -> str:
    if align == "right":
        return " " + "-" * (width - 1) + ": "
    if align == "center":
        return " :" + "-" * (width - 2) + ": "
    return " :" + "-" * (width - 1) + " "


def render_table(rows: Sequence[Mapping[str, object]], columns: Sequence[Column]) -> str:
    """Render ``rows`` as a Markdown table with one line per row.

    Rows are emitted in input order.  Each record must contain every column key;
    extra keys are ignored.  The output has no trailing newline.  With no rows,
    only the header and separator lines are produced.
    """
    if isinstance(rows, (str, bytes)) or not isinstance(rows, Sequence):
        raise TypeError("rows must be a sequence of mappings")
    if isinstance(columns, (str, bytes)) or not isinstance(columns, Sequence):
        raise TypeError("columns must be a sequence of Column objects")
    if not columns:
        raise ValueError("at least one column is required")
    seen: set[str] = set()
    for column in columns:
        if not isinstance(column, Column):
            raise TypeError(f"columns must contain Column, got {type(column).__name__}")
        if column.key in seen:
            raise ValueError(f"duplicate column key: {column.key!r}")
        seen.add(column.key)

    def cell(text: str, column: Column) -> str:
        if column.max_width is not None:
            text = truncate(text, column.max_width)
        return escape_cell(text)

    headers = [cell(column.header, column) for column in columns]
    body: list[list[str]] = []
    for index, row in enumerate(rows):
        if not isinstance(row, Mapping):
            raise TypeError(f"row {index} must be a mapping, got {type(row).__name__}")
        cells: list[str] = []
        for column in columns:
            if column.key not in row:
                raise ValueError(f"row {index} is missing key {column.key!r}")
            cells.append(cell(normalize_cell(row[column.key]), column))
        body.append(cells)

    widths = [
        max([MIN_COLUMN_WIDTH, len(headers[i]), *(len(r[i]) for r in body)])
        for i in range(len(columns))
    ]

    def line(values: Sequence[str]) -> str:
        parts = [
            " " + _pad(value, widths[i], column.align) + " "
            for i, (value, column) in enumerate(zip(values, columns))
        ]
        return "|" + "|".join(parts) + "|"

    lines = [
        line(headers),
        "|" + "|".join(
            _separator(widths[i], column.align) for i, column in enumerate(columns)
        ) + "|",
    ]
    lines.extend(line(cells) for cells in body)
    return "\n".join(lines)
