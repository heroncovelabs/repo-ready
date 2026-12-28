"""Deterministic ASCII and Markdown tables for structured records (variant d28f-145).

``render_table`` turns a sequence of mappings into a table.  Columns are either
given explicitly as :class:`Column` specs (which fixes their order, header,
alignment and optional maximum width) or inferred from the records, in which
case every record must have the same keys and the columns are sorted by key.
Rows always keep their input order, so identical input yields identical output.

Cell values may be ``str``, ``int``, ``float``, ``bool`` or ``None``.  Control
characters are escaped (``\\n``, ``\\t``, ``\\r`` and ``\\xNN``) so every row
stays on one line; Markdown output additionally escapes ``|``.  Truncation
never splits an escape sequence and appends :data:`ELLIPSIS` when it fits.
Widths count code points.  Only the standard library is used.
"""

from __future__ import annotations

import math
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
    "format_value",
    "render_table",
    "truncate_cell",
]

Align = Literal["left", "right", "center"]
Style = Literal["ascii", "markdown"]

ALIGNMENTS: frozenset[str] = frozenset({"left", "right", "center"})
STYLES: frozenset[str] = frozenset({"ascii", "markdown"})
ELLIPSIS = "..."
# Markdown needs at least three characters for a separator such as ``:-:``.
_MARKDOWN_MIN_WIDTH = 3
_CONTROL_ESCAPES = {"\n": "\\n", "\t": "\\t", "\r": "\\r"}


@dataclass(frozen=True)
class Column:
    """One table column: the record ``key`` it reads and how it is shown.

    ``header`` defaults to ``key``.  ``max_width``, when set, caps the width of
    the header and every cell in the column.
    """

    key: str
    header: str | None = None
    align: Align = "left"
    max_width: int | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.key, str) or not self.key:
            raise ValueError("column key must be a non-empty string")
        if self.header is not None and not isinstance(self.header, str):
            raise TypeError("column header must be a string or None")
        if self.align not in ALIGNMENTS:
            raise ValueError(f"unknown alignment {self.align!r}; expected one of {sorted(ALIGNMENTS)}")
        if self.max_width is not None:
            if isinstance(self.max_width, bool) or not isinstance(self.max_width, int):
                raise TypeError("column max_width must be an integer or None")
            if self.max_width < 1:
                raise ValueError("column max_width must be at least 1")

    @property
    def title(self) -> str:
        """The header text shown for this column."""
        return self.key if self.header is None else self.header


def format_value(value: object) -> str:
    """Return the plain text for a cell ``value``.

    ``None`` becomes an empty string and booleans become ``true``/``false``.
    Non-finite floats and unsupported types are rejected.
    """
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
            raise ValueError(f"cell value must be a finite number, got {value!r}")
        return repr(value)
    raise TypeError(f"unsupported cell value type {type(value).__name__}")


def _escape_tokens(text: str, style: Style) -> list[str]:
    """Split ``text`` into escaped tokens, one per input character."""
    tokens = []
    for char in text:
        if char in _CONTROL_ESCAPES:
            tokens.append(_CONTROL_ESCAPES[char])
        elif ord(char) < 0x20 or ord(char) == 0x7F:
            tokens.append(f"\\x{ord(char):02x}")
        elif char == "|" and style == "markdown":
            tokens.append("\\|")
        else:
            tokens.append(char)
    return tokens


def escape_cell(text: str, style: Style = "ascii") -> str:
    """Escape ``text`` so it renders on a single line in ``style``."""
    _check_style(style)
    return "".join(_escape_tokens(text, style))


def truncate_cell(text: str, max_width: int | None, style: Style = "ascii") -> str:
    """Escape ``text`` and cut it to at most ``max_width`` characters.

    When ``max_width`` leaves room for it, the cut text ends with
    :data:`ELLIPSIS`.  Escape sequences are kept whole or dropped entirely.
    """
    _check_style(style)
    if max_width is not None and max_width < 1:
        raise ValueError("max_width must be at least 1")
    tokens = _escape_tokens(text, style)
    escaped = "".join(tokens)
    if max_width is None or len(escaped) <= max_width:
        return escaped
    suffix = ELLIPSIS if max_width > len(ELLIPSIS) else ""
    budget = max_width - len(suffix)
    kept = []
    used = 0
    for token in tokens:
        if used + len(token) > budget:
            break
        kept.append(token)
        used += len(token)
    return "".join(kept) + suffix


def _check_style(style: str) -> None:
    if style not in STYLES:
        raise ValueError(f"unknown style {style!r}; expected one of {sorted(STYLES)}")


def _pad(text: str, width: int, align: Align) -> str:
    gap = width - len(text)
    if align == "right":
        return " " * gap + text
    if align == "center":
        left = gap // 2
        return " " * left + text + " " * (gap - left)
    return text + " " * gap


def _resolve_columns(
    records: Sequence[Mapping[str, object]], columns: Sequence[Column | str] | None
) -> list[Column]:
    if columns is None:
        if not records:
            raise ValueError("columns are required when there are no records")
        keys = set(records[0])
        for index, record in enumerate(records[1:], start=1):
            if set(record) != keys:
                raise ValueError(f"record {index} has different keys than record 0")
        resolved = [Column(key) for key in sorted(keys)]
    else:
        if isinstance(columns, str) or not isinstance(columns, Sequence):
            raise TypeError("columns must be a sequence of Column or str")
        resolved = []
        for column in columns:
            if isinstance(column, str):
                column = Column(column)
            elif not isinstance(column, Column):
                raise TypeError("columns must be a sequence of Column or str")
            resolved.append(column)
    if not resolved:
        raise ValueError("a table needs at least one column")
    seen: set[str] = set()
    for column in resolved:
        if column.key in seen:
            raise ValueError(f"duplicate column key {column.key!r}")
        seen.add(column.key)
    return resolved


def _validate_records(records: object) -> list[Mapping[str, object]]:
    if isinstance(records, (str, bytes)) or not isinstance(records, Sequence):
        raise TypeError("records must be a sequence of mappings")
    for index, record in enumerate(records):
        if not isinstance(record, Mapping):
            raise TypeError(f"record {index} is not a mapping")
        for key in record:
            if not isinstance(key, str):
                raise TypeError(f"record {index} has a non-string key {key!r}")
    return list(records)


def render_table(
    records: Sequence[Mapping[str, object]],
    columns: Sequence[Column | str] | None = None,
    *,
    style: Style = "ascii",
) -> str:
    """Render ``records`` as an ASCII or Markdown table.

    Every record must contain every column key; extra keys are ignored when
    columns are given.  The result has no trailing newline.  Raises
    ``TypeError`` or ``ValueError`` for malformed input.
    """
    _check_style(style)
    rows_in = _validate_records(records)
    resolved = _resolve_columns(rows_in, columns)

    header = [truncate_cell(column.title, column.max_width, style) for column in resolved]
    body = []
    for index, record in enumerate(rows_in):
        row = []
        for column in resolved:
            if column.key not in record:
                raise ValueError(f"record {index} is missing key {column.key!r}")
            try:
                text = format_value(record[column.key])
            except (TypeError, ValueError) as exc:
                raise type(exc)(f"record {index}, column {column.key!r}: {exc}") from None
            row.append(truncate_cell(text, column.max_width, style))
        body.append(row)

    min_width = _MARKDOWN_MIN_WIDTH if style == "markdown" else 1
    widths = [
        max([min_width, len(header[i])] + [len(row[i]) for row in body]) for i in range(len(resolved))
    ]

    def line(cells: list[str]) -> str:
        padded = [_pad(cell, widths[i], resolved[i].align) for i, cell in enumerate(cells)]
        return "| " + " | ".join(padded) + " |"

    if style == "markdown":
        separator = "| " + " | ".join(_markdown_rule(w, c.align) for w, c in zip(widths, resolved)) + " |"
        return "\n".join([line(header), separator] + [line(row) for row in body])

    border = "+" + "+".join("-" * (w + 2) for w in widths) + "+"
    lines = [border, line(header), border]
    if body:
        lines.extend(line(row) for row in body)
        lines.append(border)
    return "\n".join(lines)


def _markdown_rule(width: int, align: Align) -> str:
    if align == "right":
        return "-" * (width - 1) + ":"
    if align == "center":
        return ":" + "-" * (width - 2) + ":"
    return ":" + "-" * (width - 1)
