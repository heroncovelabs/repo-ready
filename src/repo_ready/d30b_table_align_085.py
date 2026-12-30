"""Deterministic ASCII/Markdown table formatting for structured records (variant d30b-085).

``format_table`` renders a sequence of mappings as either a boxed ASCII table
or a GitHub-flavoured Markdown table.  Each :class:`Column` selects a record
key and may set a header, an alignment (``left``, ``right`` or ``center``)
and a maximum cell width beyond which text is truncated with
:data:`TRUNCATION_MARKER`.

Cell values may be ``None`` (rendered empty), ``bool`` (``true``/``false``),
``int``, finite ``float`` or ``str``; anything else is rejected.  Backslashes,
newlines, carriage returns and tabs are escaped (``\\\\``, ``\\n``, ``\\r``,
``\\t``) so every row stays on one line, and Markdown output also escapes
``|``.  Other control characters and Unicode line/paragraph separators are
rejected.  Truncation never splits an
escape sequence.  Widths count code points, and when columns are not given
they are the sorted union of record keys, so identical input always yields
identical output.  Only the standard library is used.
"""

from __future__ import annotations

import math
import unicodedata
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

__all__ = [
    "ALIGNMENTS",
    "STYLES",
    "TRUNCATION_MARKER",
    "Column",
    "format_table",
]

ALIGNMENTS = ("left", "right", "center")
STYLES = ("ascii", "markdown")
TRUNCATION_MARKER = "~"
MARKDOWN_MIN_WIDTH = 3

_ESCAPES = {"\\": "\\\\", "\n": "\\n", "\r": "\\r", "\t": "\\t"}

Cell = str | int | float | bool | None


@dataclass(frozen=True)
class Column:
    """One table column: the record ``key`` to read and how to display it."""

    key: str
    header: str | None = None
    align: str = "left"
    max_width: int | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.key, str):
            raise TypeError(f"column key must be a str, got {type(self.key).__name__}")
        if not self.key:
            raise ValueError("column key must not be empty")
        if self.header is not None and not isinstance(self.header, str):
            raise TypeError(f"column header must be a str or None, got {type(self.header).__name__}")
        if not isinstance(self.align, str):
            raise TypeError(f"column align must be a str, got {type(self.align).__name__}")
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
        """The header text, defaulting to the key."""
        return self.key if self.header is None else self.header


def format_table(
    records: Sequence[Mapping[str, Cell]],
    columns: Sequence[Column | str] | None = None,
    *,
    style: str = "ascii",
) -> str:
    """Render ``records`` as a table in ``style`` (``ascii`` or ``markdown``).

    ``columns`` entries may be :class:`Column` objects or plain key strings.
    When omitted, the columns are the sorted union of all record keys; with
    no records either, the result is the empty string.  Every record must
    contain every column key.  Lines are joined with ``\\n`` and there is no
    trailing newline.
    """
    if not isinstance(style, str):
        raise TypeError(f"style must be a str, got {type(style).__name__}")
    if style not in STYLES:
        raise ValueError(f"style must be one of {STYLES}, got {style!r}")
    rows = _validate_records(records)
    cols = _resolve_columns(columns, rows)
    if not cols:
        return ""

    for index, row in enumerate(rows):
        for col in cols:
            if col.key not in row:
                raise ValueError(f"record {index} is missing key {col.key!r}")
    header = [_fit(col.title, col, style) for col in cols]
    body = [
        [_fit(_cell_text(row[col.key], index, col.key), col, style) for col in cols]
        for index, row in enumerate(rows)
    ]

    min_width = MARKDOWN_MIN_WIDTH if style == "markdown" else 1
    widths = [
        max([min_width, len(header[i])] + [len(line[i]) for line in body]) for i in range(len(cols))
    ]

    def render_row(cells: list[str]) -> str:
        padded = (_pad(text, width, col.align) for text, width, col in zip(cells, widths, cols))
        return "| " + " | ".join(padded) + " |"

    if style == "markdown":
        rule = "| " + " | ".join(_markdown_rule(width, col.align) for width, col in zip(widths, cols)) + " |"
        return "\n".join([render_row(header), rule] + [render_row(line) for line in body])

    border = "+" + "+".join("-" * (width + 2) for width in widths) + "+"
    lines = [border, render_row(header), border]
    if body:
        lines.extend(render_row(line) for line in body)
        lines.append(border)
    return "\n".join(lines)


def _validate_records(records: object) -> list[Mapping[str, Cell]]:
    if isinstance(records, (str, bytes, bytearray)) or not isinstance(records, Sequence):
        raise TypeError(f"records must be a sequence of mappings, got {type(records).__name__}")
    for index, record in enumerate(records):
        if not isinstance(record, Mapping):
            raise TypeError(f"record {index} must be a mapping, got {type(record).__name__}")
        for key in record:
            if not isinstance(key, str):
                raise TypeError(f"record {index} has a non-str key {key!r}")
    return list(records)


def _resolve_columns(columns: object, rows: list[Mapping[str, Cell]]) -> list[Column]:
    if columns is None:
        return [Column(key) for key in sorted({key for row in rows for key in row})]
    if isinstance(columns, (str, bytes, bytearray)) or not isinstance(columns, Sequence):
        raise TypeError(f"columns must be a sequence of Column or str, got {type(columns).__name__}")
    if not columns:
        raise ValueError("columns must not be empty")
    resolved: list[Column] = []
    seen: set[str] = set()
    for entry in columns:
        if isinstance(entry, str):
            entry = Column(entry)
        elif not isinstance(entry, Column):
            raise TypeError(f"column must be a Column or str, got {type(entry).__name__}")
        if entry.key in seen:
            raise ValueError(f"duplicate column key {entry.key!r}")
        seen.add(entry.key)
        resolved.append(entry)
    return resolved


def _cell_text(value: object, index: int, key: str) -> str:
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"record {index} key {key!r} has a non-finite float {value!r}")
        return repr(value)
    if isinstance(value, str):
        return value
    raise TypeError(f"record {index} key {key!r} has unsupported value type {type(value).__name__}")


def _escape_tokens(text: str, style: str) -> list[str]:
    tokens: list[str] = []
    for char in text:
        if char in _ESCAPES:
            tokens.append(_ESCAPES[char])
        elif char == "|" and style == "markdown":
            tokens.append("\\|")
        elif unicodedata.category(char) in ("Cc", "Zl", "Zp"):
            raise ValueError(f"control character {char!r} is not allowed in table text")
        else:
            tokens.append(char)
    return tokens


def _fit(text: str, column: Column, style: str) -> str:
    """Escape ``text`` and truncate it to the column's ``max_width``."""
    tokens = _escape_tokens(text, style)
    limit = column.max_width
    if limit is None or sum(map(len, tokens)) <= limit:
        return "".join(tokens)
    budget = limit - len(TRUNCATION_MARKER)
    kept: list[str] = []
    for token in tokens:
        if len(token) > budget:
            break
        kept.append(token)
        budget -= len(token)
    return "".join(kept) + TRUNCATION_MARKER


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
