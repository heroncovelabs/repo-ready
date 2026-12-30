"""Deterministic ASCII/Markdown table formatting (variant d30a-175).

Records (mappings) are rendered into a fixed-width table according to a list
of :class:`Column` specifications. Cells are escaped so that control
characters (and, in Markdown, pipes) can never break the table layout, and
can be truncated to a per-column maximum width. Rendering never depends on
dict ordering: columns appear in the order given and rows in input order
(or in a stable sort order when ``sort_by`` is used).

Widths are measured in code points; East Asian wide characters are not
treated specially.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal, Union

__all__ = [
    "Align",
    "CellValue",
    "Column",
    "Style",
    "format_table",
]

Align = Literal["left", "right", "center"]
Style = Literal["ascii", "markdown"]
CellValue = Union[str, int, float, bool, None]

ELLIPSIS = "..."
_ALIGNS: frozenset[str] = frozenset({"left", "right", "center"})
_STYLES: frozenset[str] = frozenset({"ascii", "markdown"})
_CONTROL_ESCAPES = {"\n": "\\n", "\r": "\\r", "\t": "\\t"}
_MARKDOWN_MIN_WIDTH = 3  # room for ":-:" in the separator row


@dataclass(frozen=True)
class Column:
    """Specification of one table column.

    ``key`` selects the value from each record, ``header`` is the displayed
    title (defaults to ``key``), and ``max_width`` optionally caps the
    rendered width of every cell in the column, header included.
    """

    key: str
    header: str | None = None
    align: Align = "left"
    max_width: int | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.key, str) or not self.key:
            raise ValueError("column key must be a non-empty string")
        if self.header is not None and not isinstance(self.header, str):
            raise TypeError(f"column {self.key!r}: header must be a string or None")
        if not isinstance(self.align, str) or self.align not in _ALIGNS:
            raise ValueError(
                f"column {self.key!r}: align must be one of {sorted(_ALIGNS)}, "
                f"got {self.align!r}"
            )
        if self.max_width is not None:
            if isinstance(self.max_width, bool) or not isinstance(self.max_width, int):
                raise TypeError(f"column {self.key!r}: max_width must be an int or None")
            if self.max_width < 1:
                raise ValueError(
                    f"column {self.key!r}: max_width must be >= 1, got {self.max_width}"
                )

    @property
    def title(self) -> str:
        return self.key if self.header is None else self.header


def format_table(
    records: Sequence[Mapping[str, CellValue]],
    columns: Sequence[Column],
    *,
    style: Style = "ascii",
    sort_by: str | None = None,
) -> str:
    """Render ``records`` as a table and return it without a trailing newline.

    Raises ``TypeError`` for values of the wrong type and ``ValueError`` for
    invalid options, duplicate columns, or records missing a column key.
    """
    if not isinstance(style, str) or style not in _STYLES:
        raise ValueError(f"style must be one of {sorted(_STYLES)}, got {style!r}")
    cols = _validate_columns(columns)
    rows = _validate_records(records, cols)
    if sort_by is not None:
        if sort_by not in {c.key for c in cols}:
            raise ValueError(f"sort_by {sort_by!r} is not a column key")
        rows = sorted(rows, key=lambda row: _sort_key(row[sort_by]))

    markdown = style == "markdown"
    header_cells = [_fit(col.title, col, markdown) for col in cols]
    body = [[_fit(_to_text(row[col.key]), col, markdown) for col in cols] for row in rows]

    min_width = _MARKDOWN_MIN_WIDTH if markdown else 1
    widths = [
        max([min_width, len(header_cells[i])] + [len(cells[i]) for cells in body])
        for i in range(len(cols))
    ]

    def line(cells: list[str]) -> str:
        padded = (_pad(cell, w, col.align) for cell, w, col in zip(cells, widths, cols))
        return "| " + " | ".join(padded) + " |"

    if markdown:
        separator = "| " + " | ".join(_md_rule(w, c.align) for w, c in zip(widths, cols)) + " |"
        lines = [line(header_cells), separator, *(line(cells) for cells in body)]
    else:
        border = "+" + "+".join("-" * (w + 2) for w in widths) + "+"
        lines = [border, line(header_cells), border, *(line(cells) for cells in body), border]
    return "\n".join(lines)


def _validate_columns(columns: Sequence[Column]) -> list[Column]:
    if isinstance(columns, (str, bytes)) or not isinstance(columns, Sequence):
        raise TypeError("columns must be a sequence of Column")
    cols = list(columns)
    if not cols:
        raise ValueError("at least one column is required")
    seen: set[str] = set()
    for col in cols:
        if not isinstance(col, Column):
            raise TypeError(f"columns must contain Column instances, got {type(col).__name__}")
        if col.key in seen:
            raise ValueError(f"duplicate column key {col.key!r}")
        seen.add(col.key)
    return cols


def _validate_records(
    records: Sequence[Mapping[str, CellValue]], cols: list[Column]
) -> list[Mapping[str, CellValue]]:
    if isinstance(records, (str, bytes)) or not isinstance(records, Sequence):
        raise TypeError("records must be a sequence of mappings")
    rows = list(records)
    for index, row in enumerate(rows):
        if not isinstance(row, Mapping):
            raise TypeError(f"record {index} must be a mapping, got {type(row).__name__}")
        for col in cols:
            if col.key not in row:
                raise ValueError(f"record {index} is missing key {col.key!r}")
            value = row[col.key]
            if value is not None and not isinstance(value, (str, int, float)):
                raise TypeError(
                    f"record {index} key {col.key!r}: unsupported value type "
                    f"{type(value).__name__}"
                )
            if isinstance(value, float) and not math.isfinite(value):
                raise ValueError(f"record {index} key {col.key!r}: non-finite float {value!r}")
    return rows


def _to_text(value: CellValue) -> str:
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float):
        return repr(value)
    return str(value)


def _sort_key(value: CellValue) -> tuple[int, int | float | str]:
    # Rank by type first so mixed columns sort deterministically:
    # None < numbers < booleans < strings.
    if value is None:
        return (0, 0)
    if isinstance(value, bool):
        return (2, int(value))
    if isinstance(value, (int, float)):
        return (1, value)
    return (3, value)


def _escape_tokens(text: str, markdown: bool) -> list[str]:
    """Split ``text`` into display tokens, escaping layout-breaking characters.

    Each escape sequence is one token so truncation never splits it.
    """
    tokens: list[str] = []
    for ch in text:
        if markdown and ch in "\\|":
            tokens.append("\\" + ch)
        elif ch in _CONTROL_ESCAPES:
            tokens.append(_CONTROL_ESCAPES[ch])
        elif ord(ch) < 0x20 or 0x7F <= ord(ch) < 0xA0:
            tokens.append(f"\\x{ord(ch):02x}")
        else:
            tokens.append(ch)
    return tokens


def _fit(text: str, col: Column, markdown: bool) -> str:
    tokens = _escape_tokens(text, markdown)
    full = "".join(tokens)
    limit = col.max_width
    if limit is None or len(full) <= limit:
        return full
    suffix = ELLIPSIS if limit > len(ELLIPSIS) else ""
    budget = limit - len(suffix)
    kept: list[str] = []
    used = 0
    for token in tokens:
        if used + len(token) > budget:
            break
        kept.append(token)
        used += len(token)
    return "".join(kept) + suffix


def _pad(cell: str, width: int, align: str) -> str:
    gap = width - len(cell)
    if align == "right":
        return " " * gap + cell
    if align == "center":
        left = gap // 2
        return " " * left + cell + " " * (gap - left)
    return cell + " " * gap


def _md_rule(width: int, align: str) -> str:
    if align == "right":
        return "-" * (width - 1) + ":"
    if align == "center":
        return ":" + "-" * (width - 2) + ":"
    return ":" + "-" * (width - 1)
