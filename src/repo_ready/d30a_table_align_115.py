"""Deterministic ASCII and Markdown tables from structured records (variant d30a-115).

``format_table`` renders a sequence of records (mappings from column key to a
scalar value) as either a boxed ASCII table or a GitHub-flavoured Markdown
table.  Each :class:`Column` selects a record key and controls its header,
alignment and optional maximum width; over-long cells are truncated with
:data:`ELLIPSIS`.

Cells are always rendered on a single line: newlines, tabs and other control
characters are replaced by backslash escapes, and the Markdown style also
escapes ``\\`` and ``|`` so cell text can never break the table structure.
Truncation never splits an escape sequence.

When no columns are given, they are derived from the union of record keys in
sorted order, and rows keep their input order, so identical input always
yields identical output.  Widths are measured in code points.  Only the
standard library is used.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

__all__ = [
    "ALIGNMENTS",
    "ELLIPSIS",
    "STYLES",
    "Align",
    "Column",
    "Style",
    "escape_cell",
    "format_table",
]

Align = Literal["left", "right", "center"]
Style = Literal["ascii", "markdown"]

ALIGNMENTS: tuple[str, ...] = ("left", "right", "center")
STYLES: tuple[str, ...] = ("ascii", "markdown")
ELLIPSIS = "..."

# Markdown alignment markers need room for ``:-:``.
_MIN_WIDTH = {"ascii": 1, "markdown": 3}
_CONTROL_ESCAPES = {"\n": "\\n", "\r": "\\r", "\t": "\\t"}
_MARKDOWN_ESCAPES = {"\\": "\\\\", "|": "\\|"}

Value = str | int | float | bool | None


@dataclass(frozen=True)
class Column:
    """One table column: the record ``key`` it shows and how to lay it out.

    ``header`` defaults to ``key``.  ``max_width`` (at least 1) caps the
    rendered width of the header and every cell in this column.
    """

    key: str
    header: str | None = None
    align: Align = "left"
    max_width: int | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.key, str):
            raise TypeError(f"column key must be a str, got {type(self.key).__name__}")
        if not self.key:
            raise ValueError("column key must not be empty")
        if self.header is not None and not isinstance(self.header, str):
            raise TypeError(f"column header must be a str or None, got {type(self.header).__name__}")
        if self.align not in ALIGNMENTS:
            raise ValueError(f"column align must be one of {ALIGNMENTS}, got {self.align!r}")
        if self.max_width is not None:
            if isinstance(self.max_width, bool) or not isinstance(self.max_width, int):
                raise TypeError(
                    f"column max_width must be an int or None, got {type(self.max_width).__name__}"
                )
            if self.max_width < 1:
                raise ValueError(f"column max_width must be at least 1, got {self.max_width}")

    @property
    def title(self) -> str:
        """The header text, falling back to the key."""
        return self.key if self.header is None else self.header


def _escape_char(char: str, style: Style) -> str:
    if style == "markdown" and char in _MARKDOWN_ESCAPES:
        return _MARKDOWN_ESCAPES[char]
    if char in _CONTROL_ESCAPES:
        return _CONTROL_ESCAPES[char]
    code = ord(char)
    if code < 0x20 or code == 0x7F:
        return f"\\x{code:02x}"
    return char


def _check_style(style: object) -> None:
    if style not in STYLES:
        raise ValueError(f"style must be one of {STYLES}, got {style!r}")


def escape_cell(text: str, style: Style = "ascii") -> str:
    """Escape ``text`` so it renders on one line without breaking a ``style`` table."""
    if not isinstance(text, str):
        raise TypeError(f"text must be a str, got {type(text).__name__}")
    _check_style(style)
    return "".join(_escape_char(char, style) for char in text)


def _fit(text: str, style: Style, max_width: int | None) -> str:
    """Escape ``text`` and truncate it to ``max_width`` without splitting escapes."""
    pieces = [_escape_char(char, style) for char in text]
    escaped = "".join(pieces)
    if max_width is None or len(escaped) <= max_width:
        return escaped
    marker = ELLIPSIS if max_width >= len(ELLIPSIS) else ""
    budget = max_width - len(marker)
    kept: list[str] = []
    used = 0
    for piece in pieces:
        if used + len(piece) > budget:
            break
        kept.append(piece)
        used += len(piece)
    return "".join(kept) + marker


def _stringify(value: object, key: str, index: int, missing: str) -> str:
    if value is None:
        return missing
    if isinstance(value, (str, int, float)):
        return str(value)
    raise TypeError(
        f"record {index} key {key!r}: unsupported value type {type(value).__name__}"
    )


def _validate_records(records: object) -> list[Mapping[str, Value]]:
    if isinstance(records, (str, bytes, Mapping)) or not isinstance(records, Sequence):
        raise TypeError(f"records must be a sequence of mappings, got {type(records).__name__}")
    for index, record in enumerate(records):
        if not isinstance(record, Mapping):
            raise TypeError(f"record {index} must be a mapping, got {type(record).__name__}")
        for key in record:
            if not isinstance(key, str):
                raise TypeError(f"record {index} has a non-str key {key!r}")
    return list(records)


def _validate_columns(columns: object) -> list[Column]:
    if isinstance(columns, (str, bytes)) or not isinstance(columns, Sequence):
        raise TypeError(f"columns must be a sequence of Column, got {type(columns).__name__}")
    seen: set[str] = set()
    for index, column in enumerate(columns):
        if not isinstance(column, Column):
            raise TypeError(f"column {index} must be a Column, got {type(column).__name__}")
        if column.key in seen:
            raise ValueError(f"duplicate column key {column.key!r}")
        seen.add(column.key)
    return list(columns)


def _pad(text: str, width: int, align: Align) -> str:
    gap = width - len(text)
    if align == "right":
        return " " * gap + text
    if align == "center":
        left = gap // 2
        return " " * left + text + " " * (gap - left)
    return text + " " * gap


def _markdown_rule(width: int, align: Align) -> str:
    if align == "right":
        return "-" * (width - 1) + ":"
    if align == "center":
        return ":" + "-" * (width - 2) + ":"
    return ":" + "-" * (width - 1)


def _row(cells: Sequence[str], widths: Sequence[int], columns: Sequence[Column]) -> str:
    padded = (_pad(cell, width, col.align) for cell, width, col in zip(cells, widths, columns))
    return "| " + " | ".join(padded) + " |"


def format_table(
    records: Sequence[Mapping[str, Value]],
    columns: Sequence[Column] | None = None,
    *,
    style: Style = "ascii",
    missing: str = "",
) -> str:
    """Render ``records`` as an ASCII or Markdown table.

    Values may be ``str``, ``int``, ``float``, ``bool`` or ``None``; ``None``
    and absent keys render as ``missing``.  Keys not selected by ``columns``
    are ignored.  When ``columns`` is ``None`` every key becomes a
    left-aligned column, in sorted order.  Returns ``""`` when there are no
    columns to show; the result never ends with a newline.

    Raises ``TypeError`` for malformed records, columns or values and
    ``ValueError`` for an unknown style or duplicate column keys.
    """
    _check_style(style)
    if not isinstance(missing, str):
        raise TypeError(f"missing must be a str, got {type(missing).__name__}")
    rows = _validate_records(records)
    if columns is None:
        cols = [Column(key) for key in sorted({key for row in rows for key in row})]
    else:
        cols = _validate_columns(columns)
    if not cols:
        return ""

    header = [_fit(col.title, style, col.max_width) for col in cols]
    body = [
        [
            _fit(_stringify(row.get(col.key), col.key, index, missing), style, col.max_width)
            for col in cols
        ]
        for index, row in enumerate(rows)
    ]
    widths = [
        max([_MIN_WIDTH[style], len(header[i])] + [len(cells[i]) for cells in body])
        for i in range(len(cols))
    ]

    if style == "markdown":
        rule = "| " + " | ".join(_markdown_rule(w, c.align) for w, c in zip(widths, cols)) + " |"
        lines = [_row(header, widths, cols), rule]
        lines.extend(_row(cells, widths, cols) for cells in body)
    else:
        border = "+" + "+".join("-" * (w + 2) for w in widths) + "+"
        lines = [border, _row(header, widths, cols), border]
        lines.extend(_row(cells, widths, cols) for cells in body)
        if body:
            lines.append(border)
    return "\n".join(lines)
