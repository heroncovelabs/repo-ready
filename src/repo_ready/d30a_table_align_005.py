"""Deterministic Markdown table rendering with alignment, truncation and escaping.

``render_table`` turns a sequence of :class:`Column` definitions and a sequence
of rows into a GitHub-flavoured Markdown table.  Every cell is normalised the
same way on every call:

* ``None`` renders as an empty cell; ``str``, ``int`` and finite ``float``
  values are rendered as text.  ``bool`` and any other type are rejected.
* Line breaks and tabs become single spaces.  Other control characters are
  rejected because they cannot be shown in a Markdown table cell.
* Backslashes and pipes are escaped (``\\\\`` and ``\\|``) so a cell can never
  add a column or break the table.
* If a column sets ``max_width``, the escaped text is cut to that many
  characters, ending with ``...`` when there is room for it.

Column widths are the widest of the header and the (truncated) cells, measured
in code points.  Only the standard library is used.
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

__all__ = [
    "ALIGNMENTS",
    "Column",
    "ELLIPSIS",
    "escape_cell",
    "format_cell",
    "render_table",
]

Alignment = Literal["left", "right", "center"]
ALIGNMENTS: tuple[str, ...] = ("left", "right", "center")
ELLIPSIS = "..."

_MIN_WIDTH = 3  # Markdown separator cells need at least three characters.
_CONTROL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_LINE_BREAK_RE = re.compile(r"\r\n|[\r\n\t]")


@dataclass(frozen=True)
class Column:
    """One table column: its header, alignment and optional truncation width."""

    header: str
    align: Alignment = "left"
    max_width: int | None = None

    def __post_init__(self) -> None:
        if type(self.header) is not str:
            raise TypeError("column header must be a str")
        if not self.header.strip():
            raise ValueError("column header must not be empty")
        if _LINE_BREAK_RE.search(self.header) or _CONTROL_RE.search(self.header):
            raise ValueError("column header must be a single line of printable text")
        if type(self.align) is not str:
            raise TypeError("column align must be a str")
        if self.align not in ALIGNMENTS:
            raise ValueError(f"column align must be one of {ALIGNMENTS}, got {self.align!r}")
        if self.max_width is not None:
            if type(self.max_width) is not int:
                raise TypeError("column max_width must be an int or None")
            if self.max_width < 1:
                raise ValueError("column max_width must be at least 1")


def format_cell(value: Any) -> str:
    """Return the unescaped text for one cell value.

    ``None`` becomes ``""``.  Accepted types are ``str``, ``int`` and finite
    ``float``.  Line breaks and tabs become spaces; other control characters
    raise ``ValueError``.
    """
    if value is None:
        text = ""
    elif type(value) is str:
        text = value
    elif type(value) is int:
        try:
            text = str(value)
        except ValueError as exc:  # integer exceeds the interpreter's digit limit
            raise ValueError("integer cell is too large to render") from exc
    elif type(value) is float:
        if not math.isfinite(value):
            raise ValueError("float cell must be finite")
        text = repr(value)
    else:
        raise TypeError(f"unsupported cell type: {type(value).__name__}")
    text = _LINE_BREAK_RE.sub(" ", text)
    if _CONTROL_RE.search(text):
        raise ValueError("cell contains control characters that cannot be rendered")
    return text


def escape_cell(text: str) -> str:
    """Escape backslashes and pipes so ``text`` stays inside one Markdown cell."""
    return text.replace("\\", "\\\\").replace("|", "\\|")


def _fit(text: str, max_width: int | None) -> str:
    """Escape ``text`` and truncate the escaped form to ``max_width`` characters.

    Truncation works on whole escape units so an escape sequence is never split.
    """
    pieces = [escape_cell(char) for char in text]
    escaped_len = sum(len(piece) for piece in pieces)
    if max_width is None or escaped_len <= max_width:
        return "".join(pieces)
    if max_width <= len(ELLIPSIS):
        budget = max_width
        suffix = ""
    else:
        budget = max_width - len(ELLIPSIS)
        suffix = ELLIPSIS
    out: list[str] = []
    used = 0
    for piece in pieces:
        if used + len(piece) > budget:
            break
        out.append(piece)
        used += len(piece)
    return "".join(out) + suffix


def _check_columns(columns: Any) -> tuple[Column, ...]:
    if isinstance(columns, (str, bytes)) or not isinstance(columns, Sequence):
        raise TypeError("columns must be a sequence of Column")
    if not columns:
        raise ValueError("at least one column is required")
    for column in columns:
        if not isinstance(column, Column):
            raise TypeError("every entry in columns must be a Column")
    return tuple(columns)


def _check_rows(rows: Any, width: int) -> tuple[tuple[Any, ...], ...]:
    if isinstance(rows, (str, bytes, Mapping)) or not isinstance(rows, Sequence):
        raise TypeError("rows must be a sequence of row sequences")
    checked: list[tuple[Any, ...]] = []
    for index, row in enumerate(rows):
        if isinstance(row, (str, bytes, Mapping)) or not isinstance(row, Sequence):
            raise TypeError(f"row {index} must be a sequence of cell values")
        if len(row) != width:
            raise ValueError(f"row {index} has {len(row)} cells, expected {width}")
        checked.append(tuple(row))
    return tuple(checked)


def render_table(
    columns: Sequence[Column],
    rows: Sequence[Sequence[Any]] = (),
    *,
    sort_by: int | None = None,
) -> str:
    """Render ``rows`` under ``columns`` as an aligned Markdown table.

    Rows keep their input order unless ``sort_by`` names a column index; then
    they are stably sorted by that column's rendered text.  An empty ``rows``
    gives a header-only table.  The result has no trailing newline.

    Raises ``TypeError`` for wrong container or cell types, and ``ValueError``
    for empty columns, malformed rows, bad indexes or unrenderable text.
    """
    cols = _check_columns(columns)
    data = _check_rows(rows, len(cols))

    if sort_by is not None:
        if type(sort_by) is not int:
            raise TypeError("sort_by must be an int column index or None")
        if not 0 <= sort_by < len(cols):
            raise ValueError(f"sort_by {sort_by} is outside 0..{len(cols) - 1}")

    texts = [[format_cell(value) for value in row] for row in data]
    if sort_by is not None:
        texts.sort(key=lambda cells: cells[sort_by])  # stable sort

    headers = [format_cell(column.header) for column in cols]
    body = [
        [_fit(text, column.max_width) for text, column in zip(row, cols)]
        for row in texts
    ]
    header_cells = [_fit(text, column.max_width) for text, column in zip(headers, cols)]

    widths = [
        max([_MIN_WIDTH, len(header_cells[i])] + [len(row[i]) for row in body])
        for i in range(len(cols))
    ]

    def pad(text: str, width: int, align: str) -> str:
        gap = width - len(text)
        if align == "right":
            return " " * gap + text
        if align == "center":
            left = gap // 2
            return " " * left + text + " " * (gap - left)
        return text + " " * gap

    def separator(width: int, align: str) -> str:
        if align == "right":
            return "-" * (width - 1) + ":"
        if align == "center":
            return ":" + "-" * (width - 2) + ":"
        return "-" * width

    def line(cells: list[str]) -> str:
        parts = [pad(cell, widths[i], cols[i].align) for i, cell in enumerate(cells)]
        return "| " + " | ".join(parts) + " |"

    lines = [
        line(header_cells),
        "| "
        + " | ".join(separator(widths[i], cols[i].align) for i in range(len(cols)))
        + " |",
    ]
    lines.extend(line(row) for row in body)
    return "\n".join(lines)
