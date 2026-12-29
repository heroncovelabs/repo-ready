"""Deterministic ASCII / Markdown table rendering with alignment and escaping.

``render_table`` formats a sequence of records (mappings keyed by column key)
into either a Markdown pipe table or a boxed ASCII table.  Column alignment
(``left``, ``right``, ``center``), per-column truncation with ``...``, and
escaping are all fixed rules, so identical input always yields identical text.

Rules:

* Rows keep their input order unless ``sort_by`` names a column; the sort is
  stable and compares the formatted cell text.
* ``None`` renders as an empty cell, ``bool`` as ``true``/``false``, ``int``
  as decimal, and ``float`` as ``repr`` (non-finite floats are rejected).
  Any other cell type raises ``TypeError``.
* Markdown escapes ``\\`` and ``|``; tabs and line breaks become spaces, and
  other control characters become ``?``.  ASCII output also maps non-ASCII
  characters to ``?``.
* ``max_width`` bounds the rendered width of a cell (after escaping).  Longer
  text is cut and ends in ``...`` when the bound is above 3, and is cut
  without ellipsis otherwise.  Escape sequences are never split.

Only the standard library is used.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

__all__ = [
    "ALIGNMENTS",
    "ELLIPSIS",
    "FORMATS",
    "Column",
    "escape_cell",
    "format_cell",
    "render_table",
]

Alignment = Literal["left", "right", "center"]
TableFormat = Literal["markdown", "ascii"]

ALIGNMENTS: tuple[str, ...] = ("left", "right", "center")
FORMATS: tuple[str, ...] = ("markdown", "ascii")
ELLIPSIS = "..."

_MD_MIN_WIDTH = 3
_ASCII_MIN_WIDTH = 1


def _check_str(name: str, value: object) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a str, got {type(value).__name__}")
    if not value.strip():
        raise ValueError(f"{name} must be a non-empty string")
    return value


@dataclass(frozen=True)
class Column:
    """A table column: record ``key``, displayed ``header``, alignment and width bound."""

    key: str
    header: str
    align: Alignment = "left"
    max_width: int | None = None

    def __post_init__(self) -> None:
        _check_str("Column.key", self.key)
        _check_str("Column.header", self.header)
        if not isinstance(self.align, str) or self.align not in ALIGNMENTS:
            raise ValueError(f"Column.align must be one of {ALIGNMENTS}, got {self.align!r}")
        if self.max_width is not None:
            if isinstance(self.max_width, bool) or not isinstance(self.max_width, int):
                raise TypeError("Column.max_width must be an int or None")
            if self.max_width < 1:
                raise ValueError("Column.max_width must be at least 1")


def _check_fmt(fmt: object) -> str:
    if not isinstance(fmt, str):
        raise TypeError(f"fmt must be a str, got {type(fmt).__name__}")
    if fmt not in FORMATS:
        raise ValueError(f"fmt must be one of {FORMATS}, got {fmt!r}")
    return fmt


def format_cell(value: object) -> str:
    """Return the unescaped text for one cell value (see module rules)."""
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
            raise ValueError("non-finite float cannot be rendered in a table")
        return repr(value)
    raise TypeError(f"unsupported cell type: {type(value).__name__}")


def _escape_pieces(text: str, fmt: str) -> list[str]:
    """Escape ``text`` into one output piece per input character."""
    pieces: list[str] = []
    for ch in text:
        if ch in "\t\n\r":
            piece = " "
        elif ch == "\\" and fmt == "markdown":
            piece = "\\\\"
        elif ch == "|" and fmt == "markdown":
            piece = "\\|"
        elif ord(ch) < 32 or 127 <= ord(ch) <= 159:
            piece = "?"
        elif fmt == "ascii" and ord(ch) > 126:
            piece = "?"
        else:
            piece = ch
        pieces.append(piece)
    return pieces


def _truncate_pieces(pieces: list[str], max_width: int | None) -> str:
    total = sum(len(p) for p in pieces)
    if max_width is None or total <= max_width:
        return "".join(pieces)
    if max_width > len(ELLIPSIS):
        target = max_width - len(ELLIPSIS)
        suffix = ELLIPSIS
    else:
        target = max_width
        suffix = ""
    kept: list[str] = []
    used = 0
    for piece in pieces:
        if used + len(piece) > target:
            break
        kept.append(piece)
        used += len(piece)
    return "".join(kept) + suffix


def escape_cell(text: str, fmt: str = "markdown", max_width: int | None = None) -> str:
    """Escape and optionally truncate already-formatted cell text."""
    if not isinstance(text, str):
        raise TypeError(f"text must be a str, got {type(text).__name__}")
    _check_fmt(fmt)
    if max_width is not None:
        if isinstance(max_width, bool) or not isinstance(max_width, int):
            raise TypeError("max_width must be an int or None")
        if max_width < 1:
            raise ValueError("max_width must be at least 1")
    return _truncate_pieces(_escape_pieces(text, fmt), max_width)


def _pad(text: str, width: int, align: str) -> str:
    gap = width - len(text)
    if align == "right":
        return " " * gap + text
    if align == "center":
        left = gap // 2
        return " " * left + text + " " * (gap - left)
    return text + " " * gap


def _validate_columns(columns: object) -> tuple[Column, ...]:
    if isinstance(columns, (str, bytes)) or not isinstance(columns, Sequence):
        raise TypeError("columns must be a sequence of Column objects")
    cols = tuple(columns)
    if not cols:
        raise ValueError("at least one column is required")
    seen: set[str] = set()
    for col in cols:
        if not isinstance(col, Column):
            raise TypeError(f"columns must contain Column objects, got {type(col).__name__}")
        if col.key in seen:
            raise ValueError(f"duplicate column key: {col.key!r}")
        seen.add(col.key)
    return cols


def _validate_rows(rows: object, columns: tuple[Column, ...]) -> list[dict[str, str]]:
    if isinstance(rows, (str, bytes, Mapping)) or not isinstance(rows, Sequence):
        raise TypeError("rows must be a sequence of mappings")
    keys = {c.key for c in columns}
    out: list[dict[str, str]] = []
    for index, record in enumerate(rows):
        if not isinstance(record, Mapping):
            raise TypeError(f"row {index} must be a mapping, got {type(record).__name__}")
        missing = keys - set(record.keys())
        if missing:
            raise ValueError(f"row {index} is missing keys: {sorted(missing)}")
        extra = set(record.keys()) - keys
        if extra:
            raise ValueError(f"row {index} has unknown keys: {sorted(map(repr, extra))}")
        out.append({c.key: format_cell(record[c.key]) for c in columns})
    return out


def render_table(
    columns: Sequence[Column],
    rows: Sequence[Mapping[str, object]],
    fmt: str = "markdown",
    sort_by: str | None = None,
) -> str:
    """Render ``rows`` as a table in ``fmt`` (``"markdown"`` or ``"ascii"``).

    Output has no trailing newline.  ``sort_by`` must name a column key; rows
    are then stably sorted by that column's formatted text.
    """
    cols = _validate_columns(columns)
    _check_fmt(fmt)
    data = _validate_rows(rows, cols)
    if sort_by is not None:
        if not isinstance(sort_by, str):
            raise TypeError(f"sort_by must be a str or None, got {type(sort_by).__name__}")
        if sort_by not in {c.key for c in cols}:
            raise ValueError(f"sort_by names an unknown column: {sort_by!r}")
        data = sorted(data, key=lambda r: r[sort_by])

    min_width = _MD_MIN_WIDTH if fmt == "markdown" else _ASCII_MIN_WIDTH
    header_cells = [
        escape_cell(c.header, fmt, c.max_width) for c in cols
    ]
    body_cells = [
        [escape_cell(row[c.key], fmt, c.max_width) for c in cols] for row in data
    ]
    widths = [
        max([min_width, len(header_cells[i])] + [len(r[i]) for r in body_cells])
        for i in range(len(cols))
    ]

    if fmt == "markdown":
        return _render_markdown(cols, header_cells, body_cells, widths)
    return _render_ascii(cols, header_cells, body_cells, widths)


def _render_markdown(
    cols: tuple[Column, ...],
    header: list[str],
    body: list[list[str]],
    widths: list[int],
) -> str:
    def line(cells: list[str]) -> str:
        padded = [_pad(cell, widths[i], "left") for i, cell in enumerate(cells)]
        return "| " + " | ".join(padded) + " |"

    sep_cells: list[str] = []
    for col, width in zip(cols, widths):
        if col.align == "center":
            sep_cells.append(":" + "-" * (width - 2) + ":")
        elif col.align == "right":
            sep_cells.append("-" * (width - 1) + ":")
        else:
            sep_cells.append(":" + "-" * (width - 1))
    lines = [line(header), "| " + " | ".join(sep_cells) + " |"]
    for row in body:
        padded = [_pad(cell, widths[i], cols[i].align) for i, cell in enumerate(row)]
        lines.append("| " + " | ".join(padded) + " |")
    return "\n".join(lines)


def _render_ascii(
    cols: tuple[Column, ...],
    header: list[str],
    body: list[list[str]],
    widths: list[int],
) -> str:
    border = "+" + "+".join("-" * (w + 2) for w in widths) + "+"

    def line(cells: list[str], aligns: list[str]) -> str:
        padded = [_pad(cell, widths[i], aligns[i]) for i, cell in enumerate(cells)]
        return "| " + " | ".join(padded) + " |"

    aligns = [c.align for c in cols]
    lines = [border, line(header, ["left"] * len(cols)), border]
    lines.extend(line(row, aligns) for row in body)
    lines.append(border)
    return "\n".join(lines)
