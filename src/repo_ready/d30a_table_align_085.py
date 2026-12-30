"""Deterministic ASCII and Markdown table rendering (variant d30a-085).

``render_markdown_table`` and ``render_ascii_table`` turn a sequence of
:class:`Column` definitions and a sequence of record mappings into a text
table with per-column alignment, optional per-column truncation and optional
stable sorting.  Output depends only on the input, so identical input always
yields byte-identical text.

Cell values may be ``str``, ``int``, finite ``float``, ``bool`` or ``None``
(rendered as an empty cell).  Every other type, and every non-finite float,
is rejected.  Records must contain exactly the keys named by the columns.

Escaping: CR, LF and TAB become a single space; other C0/DEL control
characters are rejected.  Markdown escapes backslash and ``|``.  The ASCII
renderer writes non-ASCII characters as ``\\uXXXX`` (or ``\\UXXXXXXXX``).
Truncation works on whole escape units, so an escape sequence is never cut.

Only the standard library is used.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import Enum
from typing import Any

__all__ = [
    "Align",
    "Column",
    "CellValue",
    "ELLIPSIS",
    "escape_cell",
    "format_cell",
    "render_ascii_table",
    "render_markdown_table",
]

ELLIPSIS = "..."

CellValue = str | int | float | bool | None


class Align(Enum):
    """Horizontal alignment of a column."""

    LEFT = "left"
    RIGHT = "right"
    CENTER = "center"


@dataclass(frozen=True)
class Column:
    """A table column.

    ``key`` names the record key whose value fills the column, ``header`` is
    the heading text, ``max_width`` (if given) truncates cells longer than it
    with ``"..."`` and must be at least 1.
    """

    key: str
    header: str
    align: Align = Align.LEFT
    max_width: int | None = None

    def __post_init__(self) -> None:
        if type(self.key) is not str or not self.key:
            raise ValueError("Column.key must be a non-empty str")
        if type(self.header) is not str:
            raise TypeError("Column.header must be a str")
        if not isinstance(self.align, Align):
            raise TypeError("Column.align must be an Align")
        if self.max_width is not None:
            if type(self.max_width) is not int:
                raise TypeError("Column.max_width must be an int or None")
            if self.max_width < 1:
                raise ValueError("Column.max_width must be >= 1")


def _check_text(text: str, what: str) -> str:
    out = []
    for ch in text:
        code = ord(ch)
        if ch in "\r\n\t":
            out.append(" ")
        elif code < 0x20 or code == 0x7F:
            raise ValueError(f"{what} contains control character U+{code:04X}")
        else:
            out.append(ch)
    return "".join(out)


def format_cell(value: object) -> str:
    """Return the raw text of a cell value (before escaping)."""
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, str):
        return value
    if isinstance(value, int):
        try:
            return str(value)
        except ValueError as exc:  # int exceeds the str digit limit
            raise ValueError("integer cell value is too large to format") from exc
    if isinstance(value, float):
        if value != value or value in (float("inf"), float("-inf")):
            raise ValueError("float cell value must be finite")
        return repr(value)
    raise TypeError(f"unsupported cell value type: {type(value).__name__}")


def _escape_units(text: str, style: str) -> list[str]:
    """Split ``text`` into escaped units; a unit is never cut apart."""
    if type(text) is not str:
        raise TypeError("text must be a str")
    if style not in ("markdown", "ascii"):
        raise ValueError("style must be 'markdown' or 'ascii'")
    text = _check_text(text, "cell")
    units: list[str] = []
    for ch in text:
        code = ord(ch)
        if style == "markdown":
            if ch == "\\":
                units.append("\\\\")
            elif ch == "|":
                units.append("\\|")
            else:
                units.append(ch)
        elif code < 0x80:
            units.append(ch)
        elif code <= 0xFFFF:
            units.append(f"\\u{code:04X}")
        else:
            units.append(f"\\U{code:08X}")
    return units


def escape_cell(text: str, style: str) -> str:
    """Escape ``text`` for the given style (``"markdown"`` or ``"ascii"``)."""
    return "".join(_escape_units(text, style))


def _truncate(units: list[str], max_width: int | None) -> str:
    total = sum(len(u) for u in units)
    if max_width is None or total <= max_width:
        return "".join(units)
    if max_width <= len(ELLIPSIS):
        budget = max_width
    else:
        budget = max_width - len(ELLIPSIS)
    kept: list[str] = []
    used = 0
    for unit in units:
        if used + len(unit) > budget:
            break
        kept.append(unit)
        used += len(unit)
    text = "".join(kept)
    return text if max_width <= len(ELLIPSIS) else text + ELLIPSIS


def _validate(
    columns: object, rows: object, style: str, sort_by: object
) -> tuple[list[Column], list[Mapping[str, object]], str | None]:
    if not isinstance(columns, (list, tuple)):
        raise TypeError("columns must be a list or tuple of Column")
    cols = list(columns)
    if not cols:
        raise ValueError("at least one column is required")
    keys: set[str] = set()
    for col in cols:
        if not isinstance(col, Column):
            raise TypeError("every column must be a Column")
        if col.key in keys:
            raise ValueError(f"duplicate column key: {col.key!r}")
        keys.add(col.key)
    if not isinstance(rows, (list, tuple)):
        raise TypeError("rows must be a list or tuple of mappings")
    recs: list[Mapping[str, object]] = []
    for index, row in enumerate(rows):
        if not isinstance(row, Mapping):
            raise TypeError(f"row {index} is not a mapping")
        missing = sorted(repr(k) for k in keys if k not in row)
        if missing:
            raise ValueError(f"row {index} is missing keys: {', '.join(missing)}")
        extra = sorted(repr(k) for k in row if k not in keys)
        if extra:
            raise ValueError(f"row {index} has unknown keys: {', '.join(extra)}")
        recs.append(row)
    if sort_by is not None:
        if type(sort_by) is not str:
            raise TypeError("sort_by must be a str or None")
        if sort_by not in keys:
            raise ValueError(f"sort_by is not a column key: {sort_by!r}")
    if style not in ("markdown", "ascii"):
        raise ValueError("style must be 'markdown' or 'ascii'")
    return cols, recs, sort_by


def _build_cells(
    cols: list[Column],
    recs: list[Mapping[str, object]],
    style: str,
    sort_by: str | None,
) -> tuple[list[str], list[list[str]]]:
    headers = [escape_cell(c.header, style) for c in cols]
    body: list[list[str]] = []
    for rec in recs:
        body.append(
            [
                _truncate(_escape_units(format_cell(rec[c.key]), style), c.max_width)
                for c in cols
            ]
        )
    if sort_by is not None:
        idx = next(i for i, c in enumerate(cols) if c.key == sort_by)
        body.sort(key=lambda cells: cells[idx])  # stable
    return headers, body


def _pad(text: str, width: int, align: Align) -> str:
    gap = width - len(text)
    if align is Align.RIGHT:
        return " " * gap + text
    if align is Align.CENTER:
        left = gap // 2
        return " " * left + text + " " * (gap - left)
    return text + " " * gap


def _widths(headers: list[str], body: list[list[str]]) -> list[int]:
    widths = [len(h) for h in headers]
    for row in body:
        for i, cell in enumerate(row):
            if len(cell) > widths[i]:
                widths[i] = len(cell)
    return widths


def render_markdown_table(
    columns: Sequence[Column],
    rows: Sequence[Mapping[str, Any]],
    *,
    sort_by: str | None = None,
) -> str:
    """Render records as a GitHub-flavoured Markdown table.

    Returns the table text without a trailing newline.  Column alignment is
    expressed in the separator row (``:---``, ``---:``, ``:---:``).
    """
    cols, recs, sort_by = _validate(columns, rows, "markdown", sort_by)
    headers, body = _build_cells(cols, recs, "markdown", sort_by)
    # Markdown separator cells need at least three characters.
    widths = [max(w, 3) for w in _widths(headers, body)]

    def line(cells: list[str]) -> str:
        return "| " + " | ".join(
            _pad(cell, widths[i], cols[i].align) for i, cell in enumerate(cells)
        ) + " |"

    sep_cells = []
    for i, col in enumerate(cols):
        w = widths[i]
        if col.align is Align.LEFT:
            sep_cells.append(":" + "-" * (w - 1))
        elif col.align is Align.RIGHT:
            sep_cells.append("-" * (w - 1) + ":")
        else:
            sep_cells.append(":" + "-" * (w - 2) + ":")
    sep_line = "| " + " | ".join(sep_cells) + " |"
    lines = [line(headers), sep_line]
    lines.extend(line(row) for row in body)
    return "\n".join(lines)


def render_ascii_table(
    columns: Sequence[Column],
    rows: Sequence[Mapping[str, Any]],
    *,
    sort_by: str | None = None,
) -> str:
    """Render records as a boxed ASCII table.

    Returns the table text without a trailing newline.
    """
    cols, recs, sort_by = _validate(columns, rows, "ascii", sort_by)
    headers, body = _build_cells(cols, recs, "ascii", sort_by)
    widths = _widths(headers, body)

    border = "+" + "+".join("-" * (w + 2) for w in widths) + "+"

    def line(cells: list[str]) -> str:
        return "| " + " | ".join(
            _pad(cell, widths[i], cols[i].align) for i, cell in enumerate(cells)
        ) + " |"

    lines = [border, line(headers), border]
    lines.extend(line(row) for row in body)
    lines.append(border)
    return "\n".join(lines)
