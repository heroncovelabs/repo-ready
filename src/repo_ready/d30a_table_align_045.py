"""Deterministic ASCII and Markdown table rendering (variant d30a-045).

``render_table`` turns a sequence of records (mappings keyed by column key)
into a bordered ASCII table or a GitHub-style Markdown table.  It supports
per-column alignment (left, right, center), per-column display-width limits
with ``...`` truncation, escaping of ``|`` and ``\\`` in cells, replacement of
control characters with spaces, and an optional stable sort on one column.

Cell values may be ``str``, ``int``, ``float`` (finite only), ``bool`` or
``None`` (rendered as an empty cell).  Anything else raises ``TypeError``;
malformed records, unknown alignments and other bad values raise
``ValueError``.  Identical input always produces byte-identical output.
Only the standard library is used.
"""

from __future__ import annotations

import math
import unicodedata
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Union

__all__ = [
    "ALIGNMENTS",
    "ALIGN_CENTER",
    "ALIGN_LEFT",
    "ALIGN_RIGHT",
    "CellValue",
    "Column",
    "ELLIPSIS",
    "MIN_COLUMN_WIDTH",
    "STYLE_ASCII",
    "STYLE_MARKDOWN",
    "STYLES",
    "render_table",
]

ALIGN_LEFT = "left"
ALIGN_RIGHT = "right"
ALIGN_CENTER = "center"
ALIGNMENTS = (ALIGN_LEFT, ALIGN_RIGHT, ALIGN_CENTER)

STYLE_ASCII = "ascii"
STYLE_MARKDOWN = "markdown"
STYLES = (STYLE_ASCII, STYLE_MARKDOWN)

ELLIPSIS = "..."
MIN_COLUMN_WIDTH = 3

CellValue = Union[str, int, float, bool, None]


@dataclass(frozen=True)
class Column:
    """One table column.

    ``key`` names the record field, ``header`` is the heading text (``None``
    means use ``key``), ``align`` is one of :data:`ALIGNMENTS` and
    ``max_width`` (if given) caps the display width of the column's header and
    cells, truncating with ``...`` when the cap is at least 4.
    """

    key: str
    header: str | None = None
    align: str = ALIGN_LEFT
    max_width: int | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.key, str):
            raise TypeError("Column.key must be a str")
        if not self.key:
            raise ValueError("Column.key must not be empty")
        if self.header is not None and not isinstance(self.header, str):
            raise TypeError("Column.header must be a str or None")
        if not isinstance(self.align, str):
            raise TypeError("Column.align must be a str")
        if self.align not in ALIGNMENTS:
            raise ValueError(f"Column.align must be one of {ALIGNMENTS}")
        if self.max_width is not None:
            if isinstance(self.max_width, bool) or not isinstance(self.max_width, int):
                raise TypeError("Column.max_width must be an int or None")
            if self.max_width < 1:
                raise ValueError("Column.max_width must be at least 1")

    @property
    def heading(self) -> str:
        return self.key if self.header is None else self.header


def _cell_tokens(value: CellValue) -> list[str]:
    """Return the rendered form of ``value`` as one token per source character.

    Tokens are kept separate so truncation never splits an escape sequence.
    """
    if value is None:
        return []
    if isinstance(value, bool):
        text = "true" if value else "false"
    elif isinstance(value, int):
        text = str(value)
    elif isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("float cell values must be finite")
        text = repr(value)
    elif isinstance(value, str):
        text = value
    else:
        raise TypeError(f"unsupported cell value type: {type(value).__name__}")

    tokens: list[str] = []
    for ch in text:
        if unicodedata.category(ch).startswith("C"):
            tokens.append(" ")
        elif ch == "|":
            tokens.append("\\|")
        elif ch == "\\":
            tokens.append("\\\\")
        else:
            tokens.append(ch)
    return tokens


def _render_tokens(value: CellValue, style: str) -> list[str]:
    """Tokens for ``value`` in ``style``; ASCII style replaces non-ASCII with ``?``."""
    tokens = _cell_tokens(value)
    if style == STYLE_ASCII:
        tokens = [t if t.isascii() else "?" for t in tokens]
    return tokens


def _fit(tokens: list[str], max_width: int | None) -> str:
    """Join ``tokens`` and truncate to ``max_width`` display columns."""
    text = "".join(tokens)
    if max_width is None or len(text) <= max_width:
        return text
    use_ellipsis = max_width >= len(ELLIPSIS) + 1
    budget = max_width - len(ELLIPSIS) if use_ellipsis else max_width
    kept: list[str] = []
    used = 0
    for token in tokens:
        if used + len(token) > budget:
            break
        kept.append(token)
        used += len(token)
    return "".join(kept) + (ELLIPSIS if use_ellipsis else "")


def _pad(text: str, width: int, align: str) -> str:
    gap = width - len(text)
    if align == ALIGN_RIGHT:
        return " " * gap + text
    if align == ALIGN_CENTER:
        left = gap // 2
        return " " * left + text + " " * (gap - left)
    return text + " " * gap


def _separator(width: int, align: str) -> str:
    if align == ALIGN_RIGHT:
        return "-" * (width - 1) + ":"
    if align == ALIGN_CENTER:
        return ":" + "-" * (width - 2) + ":"
    return ":" + "-" * (width - 1)


def _validate_columns(columns: Any) -> tuple[Column, ...]:
    if not isinstance(columns, (list, tuple)):
        raise TypeError("columns must be a list or tuple of Column")
    if not columns:
        raise ValueError("at least one column is required")
    seen: set[str] = set()
    for column in columns:
        if not isinstance(column, Column):
            raise TypeError("every entry of columns must be a Column")
        if column.key in seen:
            raise ValueError(f"duplicate column key: {column.key!r}")
        seen.add(column.key)
    return tuple(columns)


def _validate_rows(rows: Any, columns: tuple[Column, ...]) -> list[dict[str, CellValue]]:
    if not isinstance(rows, (list, tuple)):
        raise TypeError("rows must be a list or tuple of mappings")
    expected = {column.key for column in columns}
    checked: list[dict[str, CellValue]] = []
    for index, record in enumerate(rows):
        if not isinstance(record, Mapping):
            raise TypeError(f"row {index} must be a mapping")
        for name in record:
            if not isinstance(name, str):
                raise TypeError(f"row {index} has a non-str field name")
        missing = sorted(expected - set(record))
        if missing:
            raise ValueError(f"row {index} is missing fields: {missing}")
        extra = sorted(set(record) - expected)
        if extra:
            raise ValueError(f"row {index} has unknown fields: {extra}")
        checked.append(dict(record))
    return checked


def render_table(
    columns: Sequence[Column],
    rows: Sequence[Mapping[str, CellValue]],
    *,
    style: str = STYLE_ASCII,
    sort_by: str | None = None,
    descending: bool = False,
) -> str:
    """Render ``rows`` as a table and return it without a trailing newline.

    Rows keep their input order unless ``sort_by`` names a column key, in which
    case they are stably sorted by that column's rendered text (ascending, or
    descending when ``descending`` is true).  In ``ascii`` style non-ASCII
    characters become ``?``; in ``markdown`` style they are kept.  ``|`` and
    ``\\`` are backslash-escaped in both styles, and control characters become
    spaces.
    """
    cols = _validate_columns(columns)
    records = _validate_rows(rows, cols)

    if not isinstance(style, str):
        raise TypeError("style must be a str")
    if style not in STYLES:
        raise ValueError(f"style must be one of {STYLES}")
    if sort_by is not None:
        if not isinstance(sort_by, str):
            raise TypeError("sort_by must be a str or None")
        if sort_by not in {column.key for column in cols}:
            raise ValueError(f"sort_by names an unknown column: {sort_by!r}")
    if not isinstance(descending, bool):
        raise TypeError("descending must be a bool")

    # Pre-render every cell as tokens so sorting and width use the same text.
    rendered: list[list[list[str]]] = [
        [_render_tokens(record[column.key], style) for column in cols]
        for record in records
    ]

    if sort_by is not None:
        sort_index = next(i for i, c in enumerate(cols) if c.key == sort_by)
        order = sorted(
            range(len(records)),
            key=lambda r: "".join(rendered[r][sort_index]),
            reverse=descending,
        )
        rendered = [rendered[r] for r in order]

    head_cells = [
        _fit(_render_tokens(column.heading, style), column.max_width) for column in cols
    ]
    cells = [
        [_fit(tokens, column.max_width) for tokens, column in zip(row, cols)]
        for row in rendered
    ]

    widths = [
        max(MIN_COLUMN_WIDTH, len(head_cells[i]), *(len(r[i]) for r in cells))
        for i in range(len(cols))
    ]

    if style == STYLE_ASCII:
        return _render_ascii(cols, widths, head_cells, cells)
    return _render_markdown(cols, widths, head_cells, cells)




def _render_ascii(
    cols: tuple[Column, ...],
    widths: list[int],
    head: list[str],
    body: list[list[str]],
) -> str:
    border = "+" + "+".join("-" * (w + 2) for w in widths) + "+"

    def line(cells: list[str]) -> str:
        parts = [
            " " + _pad(text, w, c.align) + " "
            for text, w, c in zip(cells, widths, cols)
        ]
        return "|" + "|".join(parts) + "|"

    out = [border, line(head), border]
    out.extend(line(row) for row in body)
    out.append(border)
    return "\n".join(out)


def _render_markdown(
    cols: tuple[Column, ...],
    widths: list[int],
    head: list[str],
    body: list[list[str]],
) -> str:
    def line(cells: list[str]) -> str:
        parts = [
            " " + _pad(text, w, c.align) + " "
            for text, w, c in zip(cells, widths, cols)
        ]
        return "|" + "|".join(parts) + "|"

    sep = "|" + "|".join(
        " " + _separator(w, c.align) + " " for w, c in zip(widths, cols)
    ) + "|"
    out = [line(head), sep]
    out.extend(line(row) for row in body)
    return "\n".join(out)
