"""Deterministic ASCII and Markdown table rendering (variant d29a-125).

``render_table`` turns a sequence of mapping records into a fixed-width text
table.  Columns are described by :class:`Column` objects, which select the
record key, the header title, the alignment and an optional maximum width.

Behaviour summary:

* Cells are formatted by :func:`format_cell`.  ``None`` becomes an empty cell;
  ``str``, ``int``, ``bool`` and finite ``float`` are accepted; anything else
  raises :class:`TypeError`.
* Tabs and line breaks inside a cell are folded to a single space.  Other
  control characters are rejected with :class:`ValueError`.
* Markdown output escapes backslashes and ``|`` so cells cannot break the
  table structure.
* Cells longer than the column width are truncated with ``...``.
* Rows are emitted in input order, or stably sorted by the formatted text of
  one column when ``sort_by`` is given.
* Identical input always yields byte-identical output.

Only the standard library is used.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import Enum
from typing import Literal, Optional, Union

__all__ = [
    "Align",
    "Column",
    "ELLIPSIS",
    "MIN_MAX_WIDTH",
    "Style",
    "escape_markdown",
    "format_cell",
    "pad_text",
    "render_table",
    "truncate_text",
]

ELLIPSIS = "..."
MIN_MAX_WIDTH = len(ELLIPSIS) + 1

Style = Literal["ascii", "markdown"]
_STYLES: tuple[str, ...] = ("ascii", "markdown")
_FOLDED_WHITESPACE = {"\t": " ", "\n": " ", "\r": " "}

CellValue = Union[str, int, float, bool, None]


class Align(Enum):
    """Horizontal alignment of a column."""

    LEFT = "left"
    RIGHT = "right"
    CENTER = "center"


@dataclass(frozen=True)
class Column:
    """One output column.

    ``key`` is the record key read for every row.  ``title`` is the header text
    and defaults to ``key``.  ``max_width`` caps the rendered width of the
    column (header and cells); ``None`` means no cap.
    """

    key: str
    title: Optional[str] = None
    align: Align = Align.LEFT
    max_width: Optional[int] = None

    def __post_init__(self) -> None:
        _require_str(self.key, "Column.key")
        if self.key == "":
            raise ValueError("Column.key must not be empty")
        if self.title is not None:
            _require_str(self.title, "Column.title")
        if not isinstance(self.align, Align):
            raise TypeError("Column.align must be an Align member")
        if self.max_width is not None:
            _require_int(self.max_width, "Column.max_width")
            if self.max_width < MIN_MAX_WIDTH:
                raise ValueError(
                    f"Column.max_width must be at least {MIN_MAX_WIDTH}, got {self.max_width}"
                )

    @property
    def header(self) -> str:
        """Header text: ``title`` when given, otherwise ``key``."""
        return self.key if self.title is None else self.title


def _require_str(value: object, name: str) -> None:
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a str, got {type(value).__name__}")


def _require_int(value: object, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}")


def _check_text(text: str) -> str:
    """Fold tabs and line breaks to spaces; reject other non-printable text."""
    folded = "".join(_FOLDED_WHITESPACE.get(ch, ch) for ch in text)
    for ch in folded:
        if not ch.isprintable():
            raise ValueError(f"non-printable character U+{ord(ch):04X} is not allowed in cells")
    return folded


def format_cell(value: CellValue) -> str:
    """Return the display text of one cell value.

    Raises :class:`TypeError` for unsupported types and :class:`ValueError`
    for non-finite floats, integers too large to convert, and non-printable
    characters.
    """
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, str):
        return _check_text(value)
    if isinstance(value, int):
        try:
            text = str(value)
        except ValueError as exc:  # integer exceeds the interpreter's digit limit
            raise ValueError(f"integer cell is too large to format: {exc}") from None
        return text
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"float cell must be finite, got {value!r}")
        return repr(value)
    raise TypeError(f"unsupported cell type: {type(value).__name__}")


def truncate_text(text: str, width: int) -> str:
    """Return ``text`` cut to at most ``width`` characters.

    Longer text is shortened to ``width - 3`` characters followed by ``...``.
    """
    _require_str(text, "text")
    _require_int(width, "width")
    if width < MIN_MAX_WIDTH:
        raise ValueError(f"width must be at least {MIN_MAX_WIDTH}, got {width}")
    if len(text) <= width:
        return text
    return text[: width - len(ELLIPSIS)] + ELLIPSIS


def pad_text(text: str, width: int, align: Align) -> str:
    """Pad ``text`` with spaces to exactly ``width`` characters."""
    _require_str(text, "text")
    _require_int(width, "width")
    if not isinstance(align, Align):
        raise TypeError("align must be an Align member")
    if width < 0:
        raise ValueError(f"width must not be negative, got {width}")
    if len(text) > width:
        raise ValueError(f"text of length {len(text)} does not fit width {width}")
    gap = width - len(text)
    if align is Align.RIGHT:
        return " " * gap + text
    if align is Align.CENTER:
        left = gap // 2
        return " " * left + text + " " * (gap - left)
    return text + " " * gap


def escape_markdown(text: str) -> str:
    """Escape a cell for a Markdown table: backslash and ``|`` are escaped."""
    _require_str(text, "text")
    return text.replace("\\", "\\\\").replace("|", "\\|")


def _validate_columns(columns: object) -> tuple[Column, ...]:
    if isinstance(columns, (str, bytes)) or not isinstance(columns, Sequence):
        raise TypeError("columns must be a sequence of Column objects")
    cols = tuple(columns)
    if not cols:
        raise ValueError("at least one column is required")
    seen: set[str] = set()
    for col in cols:
        if not isinstance(col, Column):
            raise TypeError("columns must contain only Column objects")
        if col.key in seen:
            raise ValueError(f"duplicate column key: {col.key!r}")
        seen.add(col.key)
    return cols


def _validate_rows(rows: object, keys: frozenset[str]) -> list[Mapping[str, object]]:
    if isinstance(rows, (str, bytes)) or not isinstance(rows, Sequence):
        raise TypeError("rows must be a sequence of mappings")
    out: list[Mapping[str, object]] = []
    for index, record in enumerate(rows):
        if not isinstance(record, Mapping):
            raise TypeError(f"row {index} must be a mapping, got {type(record).__name__}")
        for key in record:
            if not isinstance(key, str):
                raise TypeError(f"row {index} has a non-str key: {key!r}")
        missing = sorted(keys - set(record))
        if missing:
            raise ValueError(f"row {index} is missing keys: {', '.join(missing)}")
        extra = sorted(set(record) - keys)
        if extra:
            raise ValueError(f"row {index} has unknown keys: {', '.join(extra)}")
        out.append(record)
    return out


def _render_rows(
    rows: list[Mapping[str, object]], columns: tuple[Column, ...]
) -> list[list[str]]:
    """Format every cell and apply per-column truncation."""
    grid: list[list[str]] = []
    for row in rows:
        cells: list[str] = []
        for col in columns:
            text = format_cell(row[col.key])  # type: ignore[arg-type]
            if col.max_width is not None:
                text = truncate_text(text, col.max_width)
            cells.append(text)
        grid.append(cells)
    return grid


def _headers(columns: tuple[Column, ...]) -> list[str]:
    headers: list[str] = []
    for col in columns:
        text = _check_text(col.header)
        if col.max_width is not None:
            text = truncate_text(text, col.max_width)
        headers.append(text)
    return headers


def _widths(headers: list[str], grid: list[list[str]], minimum: int) -> list[int]:
    widths: list[int] = []
    for i in range(len(headers)):
        width = len(headers[i])
        for cells in grid:
            width = max(width, len(cells[i]))
        widths.append(max(width, minimum))
    return widths


def _render_ascii(
    headers: list[str], grid: list[list[str]], columns: tuple[Column, ...], widths: list[int]
) -> list[str]:
    rule = "+" + "+".join("-" * (w + 2) for w in widths) + "+"

    def line(cells: list[str], aligns: list[Align]) -> str:
        parts = [" " + pad_text(c, w, a) + " " for c, w, a in zip(cells, widths, aligns)]
        return "|" + "|".join(parts) + "|"

    header_aligns = [Align.LEFT] * len(columns)
    aligns = [col.align for col in columns]
    lines = [rule, line(headers, header_aligns), rule]
    lines.extend(line(cells, aligns) for cells in grid)
    lines.append(rule)
    return lines


def _separator(align: Align, width: int) -> str:
    """Markdown alignment marker spanning exactly ``width`` (>= 3) characters."""
    if align is Align.LEFT:
        return ":" + "-" * (width - 1)
    if align is Align.RIGHT:
        return "-" * (width - 1) + ":"
    return ":" + "-" * (width - 2) + ":"


def _render_markdown(
    headers: list[str], grid: list[list[str]], columns: tuple[Column, ...], widths: list[int]
) -> list[str]:
    def line(cells: list[str], aligns: list[Align]) -> str:
        parts = [" " + pad_text(c, w, a) + " " for c, w, a in zip(cells, widths, aligns)]
        return "|" + "|".join(parts) + "|"

    aligns = [col.align for col in columns]
    separator = "|" + "|".join(
        " " + _separator(a, w) + " " for a, w in zip(aligns, widths)
    ) + "|"
    lines = [line(headers, [Align.LEFT] * len(columns)), separator]
    lines.extend(line(cells, aligns) for cells in grid)
    return lines


def render_table(
    rows: Sequence[Mapping[str, CellValue]],
    columns: Sequence[Column],
    *,
    style: Style = "ascii",
    sort_by: Optional[str] = None,
) -> str:
    """Render ``rows`` as a table and return it with a trailing newline.

    ``style`` is ``"ascii"`` (boxed with ``+``, ``-`` and ``|``) or
    ``"markdown"`` (cells escaped with :func:`escape_markdown`; ``max_width``
    applies to the unescaped text, so escaping may widen a Markdown column).  ``sort_by`` names a column key; rows are then stably
    sorted by that column's formatted text.  Every record must contain exactly
    the keys named by ``columns``.

    Raises :class:`TypeError` for wrong argument types and :class:`ValueError`
    for empty or duplicate columns, malformed records, unknown style or sort
    key, and invalid cell values.
    """
    cols = _validate_columns(columns)
    if not isinstance(style, str):
        raise TypeError("style must be a str")
    if style not in _STYLES:
        raise ValueError(f"style must be one of {', '.join(_STYLES)}, got {style!r}")
    if sort_by is not None:
        _require_str(sort_by, "sort_by")
        if sort_by not in {col.key for col in cols}:
            raise ValueError(f"sort_by {sort_by!r} is not a column key")
    records = _validate_rows(rows, frozenset(col.key for col in cols))

    grid = _render_rows(records, cols)
    if sort_by is not None:
        sort_index = next(i for i, col in enumerate(cols) if col.key == sort_by)
        order = sorted(range(len(grid)), key=lambda i: grid[i][sort_index])
        grid = [grid[i] for i in order]

    headers = _headers(cols)
    if style == "markdown":
        headers = [escape_markdown(h) for h in headers]
        grid = [[escape_markdown(c) for c in cells] for cells in grid]
    if style == "markdown":
        widths = _widths(headers, grid, minimum=3)  # GFM delimiter rows need 3 characters
    else:
        widths = _widths(headers, grid, minimum=1)
    if style == "markdown":
        lines = _render_markdown(headers, grid, cols, widths)
    else:
        lines = _render_ascii(headers, grid, cols, widths)
    return "\n".join(lines) + "\n"
