"""Deterministic ASCII and Markdown tables from structured records (variant d28f-245).

``format_table`` renders a sequence of mappings as either a boxed ASCII table
or a GitHub-flavoured Markdown table.  Each :class:`Column` selects a record
key and controls its header, alignment and optional maximum width.

Output is fully deterministic: rows keep their input order, and when no
columns are given they are inferred from record keys in first-seen order.
Cell text is escaped so that a table always stays on one line per row:
newlines, tabs and other control characters become visible backslash
escapes, and in Markdown ``|`` becomes ``\\|``.  Truncation never splits an
escape sequence.  Widths are measured in code points.  Only the standard
library is used.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

__all__ = [
    "ALIGNMENTS",
    "ELLIPSIS",
    "STYLES",
    "Alignment",
    "Column",
    "Style",
    "format_table",
]

Alignment = Literal["left", "right", "center"]
Style = Literal["ascii", "markdown"]
CellValue = str | int | float | bool | None

ALIGNMENTS: tuple[str, ...] = ("left", "right", "center")
STYLES: tuple[str, ...] = ("ascii", "markdown")
ELLIPSIS = "..."
# A Markdown delimiter cell needs room for ``:-:``.
_MARKDOWN_MIN_WIDTH = 3
_CONTROL_ESCAPES = {"\n": "\\n", "\r": "\\r", "\t": "\\t"}


@dataclass(frozen=True)
class Column:
    """One table column: the record ``key`` it reads and how it is rendered.

    ``header`` defaults to ``key``.  ``max_width``, when set, caps the width of
    every cell (header included); longer text is cut and ends in ``...``.
    """

    key: str
    header: str | None = None
    align: Alignment = "left"
    max_width: int | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.key, str) or not self.key:
            raise ValueError("column key must be a non-empty string")
        if self.header is not None and not isinstance(self.header, str):
            raise TypeError(f"column header must be a string or None, got {type(self.header).__name__}")
        if self.align not in ALIGNMENTS:
            raise ValueError(f"column align must be one of {ALIGNMENTS}, got {self.align!r}")
        if self.max_width is not None:
            if isinstance(self.max_width, bool) or not isinstance(self.max_width, int):
                raise TypeError("column max_width must be an int or None")
            if self.max_width < 1:
                raise ValueError(f"column max_width must be at least 1, got {self.max_width}")

    @property
    def title(self) -> str:
        """The header text shown for this column."""
        return self.key if self.header is None else self.header


def _escape_tokens(text: str, style: Style) -> list[str]:
    """Return the escaped form of each character in ``text``, one token per character."""
    tokens = []
    for char in text:
        if char in _CONTROL_ESCAPES:
            tokens.append(_CONTROL_ESCAPES[char])
        elif ord(char) < 0x20 or ord(char) == 0x7F:
            tokens.append(f"\\x{ord(char):02x}")
        elif style == "markdown" and char == "|":
            tokens.append("\\|")
        else:
            tokens.append(char)
    return tokens


def _fit(tokens: list[str], max_width: int | None) -> str:
    """Join ``tokens``, truncating to ``max_width`` without splitting a token."""
    text = "".join(tokens)
    if max_width is None or len(text) <= max_width:
        return text
    suffix = ELLIPSIS if max_width > len(ELLIPSIS) else ""
    budget = max_width - len(suffix)
    kept: list[str] = []
    used = 0
    for token in tokens:
        if used + len(token) > budget:
            break
        kept.append(token)
        used += len(token)
    return "".join(kept) + suffix


def _stringify(value: object, missing: str) -> str:
    if value is None:
        return missing
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (str, int, float)):
        return str(value)
    raise TypeError(f"unsupported cell value type: {type(value).__name__}")


def _pad(text: str, width: int, align: Alignment) -> str:
    if align == "right":
        return text.rjust(width)
    if align == "center":
        gap = width - len(text)
        left = gap // 2
        return " " * left + text + " " * (gap - left)
    return text.ljust(width)


def _markdown_delimiter(width: int, align: Alignment) -> str:
    if align == "right":
        return "-" * (width - 1) + ":"
    if align == "center":
        return ":" + "-" * (width - 2) + ":"
    return ":" + "-" * (width - 1)


def _validate_records(records: object) -> list[Mapping[str, CellValue]]:
    if isinstance(records, (str, bytes)) or not isinstance(records, Sequence):
        raise TypeError("records must be a sequence of mappings")
    for index, record in enumerate(records):
        if not isinstance(record, Mapping):
            raise TypeError(f"record {index} must be a mapping, got {type(record).__name__}")
        for key in record:
            if not isinstance(key, str):
                raise TypeError(f"record {index} has a non-string key: {key!r}")
    return list(records)


def _resolve_columns(
    columns: Sequence[Column | str] | None, records: list[Mapping[str, CellValue]]
) -> list[Column]:
    if columns is None:
        keys = dict.fromkeys(key for record in records for key in record)
        return [Column(key) for key in keys]
    if isinstance(columns, (str, bytes)) or not isinstance(columns, Sequence):
        raise TypeError("columns must be a sequence of Column objects or key strings")
    if not columns:
        raise ValueError("columns must not be empty")
    resolved = []
    for column in columns:
        if isinstance(column, str):
            column = Column(column)
        elif not isinstance(column, Column):
            raise TypeError(f"columns entries must be Column or str, got {type(column).__name__}")
        resolved.append(column)
    keys = [column.key for column in resolved]
    duplicates = sorted({key for key in keys if keys.count(key) > 1})
    if duplicates:
        raise ValueError(f"duplicate column keys: {', '.join(duplicates)}")
    return resolved


def format_table(
    records: Sequence[Mapping[str, CellValue]],
    columns: Sequence[Column | str] | None = None,
    *,
    style: Style = "ascii",
    missing: str = "",
) -> str:
    """Render ``records`` as an ASCII or Markdown table.

    ``columns`` picks and orders the rendered keys; plain strings are shorthand
    for ``Column(key)``.  When omitted, columns are every key seen in
    ``records``, in first-seen order.  Keys absent from a record, and ``None``
    values, render as ``missing``.  Cell values must be ``str``, ``int``,
    ``float``, ``bool`` or ``None``; booleans render as ``true``/``false``.

    Returns the table without a trailing newline, or ``""`` when there are
    neither records nor columns.  Raises :class:`TypeError` or
    :class:`ValueError` for malformed input.
    """
    if style not in STYLES:
        raise ValueError(f"style must be one of {STYLES}, got {style!r}")
    if not isinstance(missing, str):
        raise TypeError("missing must be a string")
    rows = _validate_records(records)
    resolved = _resolve_columns(columns, rows)
    if not resolved:
        return ""

    header = [_fit(_escape_tokens(column.title, style), column.max_width) for column in resolved]
    body = [
        [
            _fit(_escape_tokens(_stringify(record.get(column.key), missing), style), column.max_width)
            for column in resolved
        ]
        for record in rows
    ]
    min_width = _MARKDOWN_MIN_WIDTH if style == "markdown" else 1
    widths = [
        max(min_width, len(header[i]), *(len(row[i]) for row in body))
        for i in range(len(resolved))
    ]

    def line(cells: list[str]) -> str:
        padded = (_pad(cell, width, column.align) for cell, width, column in zip(cells, widths, resolved))
        return "| " + " | ".join(padded) + " |"

    if style == "markdown":
        delimiter = "| " + " | ".join(
            _markdown_delimiter(width, column.align) for width, column in zip(widths, resolved)
        ) + " |"
        return "\n".join([line(header), delimiter, *(line(row) for row in body)])

    border = "+" + "+".join("-" * (width + 2) for width in widths) + "+"
    lines = [border, line(header), border]
    if body:
        lines.extend(line(row) for row in body)
        lines.append(border)
    return "\n".join(lines)
