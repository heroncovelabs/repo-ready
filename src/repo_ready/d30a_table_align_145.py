"""Deterministic ASCII and Markdown tables from structured records.

``format_table`` renders a sequence of mappings as a table.  Each output
column is described by a :class:`Column`: the record key to read, an optional
header, an alignment (``left``, ``right`` or ``center``) and an optional
maximum width beyond which cells are truncated with :data:`TRUNCATION_MARKER`.

Cell values must be ``None``, ``str``, ``bool``, ``int`` or finite ``float``;
anything else is a malformed record and is rejected.  Backslashes, the ``|``
column separator and control characters are escaped, so every cell occupies a
single line and cannot break the table layout.  When no columns are given they
are derived from the record keys in sorted order, so identical input always
yields identical output.  Widths are measured in code points.  Only the
standard library is used.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

__all__ = [
    "ALIGNMENTS",
    "MIN_COLUMN_WIDTH",
    "STYLES",
    "TRUNCATION_MARKER",
    "Align",
    "Column",
    "Style",
    "escape_cell",
    "format_cell",
    "format_table",
]

Align = Literal["left", "right", "center"]
Style = Literal["ascii", "markdown"]

ALIGNMENTS: tuple[str, ...] = ("left", "right", "center")
STYLES: tuple[str, ...] = ("ascii", "markdown")
TRUNCATION_MARKER = "..."
# Wide enough for the truncation marker and the Markdown ``:-:`` separator.
MIN_COLUMN_WIDTH = 3

_NAMED_ESCAPES = {"\\": "\\\\", "|": "\\|", "\n": "\\n", "\r": "\\r", "\t": "\\t"}


@dataclass(frozen=True)
class Column:
    """One output column: the record ``key`` to read and how to render it."""

    key: str
    header: str | None = None
    align: Align = "left"
    max_width: int | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.key, str):
            raise TypeError("column key must be a string")
        if not self.key:
            raise ValueError("column key must not be empty")
        if self.header is not None and not isinstance(self.header, str):
            raise TypeError("column header must be a string or None")
        if self.align not in ALIGNMENTS:
            raise ValueError(f"column align must be one of {ALIGNMENTS}, got {self.align!r}")
        if self.max_width is not None:
            if isinstance(self.max_width, bool) or not isinstance(self.max_width, int):
                raise TypeError("column max_width must be an integer or None")
            if self.max_width < MIN_COLUMN_WIDTH:
                raise ValueError(f"column max_width must be at least {MIN_COLUMN_WIDTH}")

    @property
    def title(self) -> str:
        """The header text: ``header`` when set, otherwise ``key``."""
        return self.key if self.header is None else self.header


def _escape_tokens(text: str) -> list[str]:
    """Escape ``text`` into one token per source character."""
    tokens = []
    for char in text:
        if char in _NAMED_ESCAPES:
            tokens.append(_NAMED_ESCAPES[char])
        elif not char.isprintable():
            tokens.append(f"\\u{ord(char):04x}" if ord(char) <= 0xFFFF else f"\\U{ord(char):08x}")
        else:
            tokens.append(char)
    return tokens


def escape_cell(text: str) -> str:
    """Escape backslashes, ``|`` and non-printable characters in ``text``."""
    if not isinstance(text, str):
        raise TypeError("text must be a string")
    return "".join(_escape_tokens(text))


def format_cell(value: object) -> str:
    """Return the unescaped text for a cell ``value``.

    ``None`` is empty, booleans are ``true``/``false``, integers use ``str`` and
    floats use the shortest round-trip ``repr``.  Raises ``ValueError`` for
    non-finite floats and ``TypeError`` for any other type.
    """
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"cell value must be a finite float, got {value!r}")
        return repr(value)
    raise TypeError(f"unsupported cell value type: {type(value).__name__}")


def _render_text(text: str, max_width: int | None) -> str:
    """Escape ``text`` and truncate it to ``max_width`` without splitting escapes."""
    tokens = _escape_tokens(text)
    escaped = "".join(tokens)
    if max_width is None or len(escaped) <= max_width:
        return escaped
    budget = max_width - len(TRUNCATION_MARKER)
    kept: list[str] = []
    used = 0
    for token in tokens:
        if used + len(token) > budget:
            break
        kept.append(token)
        used += len(token)
    return "".join(kept) + TRUNCATION_MARKER


def _pad(text: str, width: int, align: str) -> str:
    gap = width - len(text)
    if align == "right":
        return " " * gap + text
    if align == "center":
        left = gap // 2
        return " " * left + text + " " * (gap - left)
    return text + " " * gap


def _validate_records(records: object) -> Sequence[Mapping[object, object]]:
    if isinstance(records, (str, bytes)) or not isinstance(records, Sequence):
        raise TypeError("records must be a sequence of mappings")
    for index, record in enumerate(records):
        if not isinstance(record, Mapping):
            raise TypeError(f"record {index} must be a mapping, got {type(record).__name__}")
        for key in record:
            if not isinstance(key, str):
                raise TypeError(f"record {index} has a non-string key: {key!r}")
    return records


def _resolve_columns(
    records: Sequence[Mapping[object, object]], columns: Sequence[Column] | None
) -> tuple[Column, ...]:
    if columns is None:
        if not records:
            raise ValueError("columns are required when there are no records")
        keys: set[str] = set()
        for record in records:
            keys.update(record)  # type: ignore[arg-type]
        if not keys:
            raise ValueError("records have no keys to derive columns from")
        return tuple(Column(key) for key in sorted(keys))
    if isinstance(columns, (str, bytes)) or not isinstance(columns, Sequence):
        raise TypeError("columns must be a sequence of Column")
    if not columns:
        raise ValueError("columns must not be empty")
    seen: set[str] = set()
    for column in columns:
        if not isinstance(column, Column):
            raise TypeError(f"columns must contain Column instances, got {type(column).__name__}")
        if column.key in seen:
            raise ValueError(f"duplicate column key: {column.key!r}")
        seen.add(column.key)
    return tuple(columns)


def format_table(
    records: Sequence[Mapping[str, object]],
    columns: Sequence[Column] | None = None,
    *,
    style: Style = "ascii",
) -> str:
    """Render ``records`` as an ASCII or Markdown table.

    Every record must contain every column key; extra keys are ignored.  When
    ``columns`` is ``None`` they are derived from the sorted union of record
    keys, which therefore requires a non-empty ``records``.  An empty
    ``records`` with explicit columns renders the header only.  The result has
    no trailing newline.

    Raises ``TypeError`` for values of the wrong type and ``ValueError`` for
    missing keys, duplicate columns, non-finite floats or an unknown ``style``.
    """
    if style not in STYLES:
        raise ValueError(f"style must be one of {STYLES}, got {style!r}")
    checked = _validate_records(records)
    resolved = _resolve_columns(checked, columns)

    header = [_render_text(column.title, column.max_width) for column in resolved]
    rows: list[list[str]] = []
    for index, record in enumerate(checked):
        row = []
        for column in resolved:
            if column.key not in record:
                raise ValueError(f"record {index} is missing key {column.key!r}")
            try:
                text = format_cell(record[column.key])
            except (TypeError, ValueError) as error:
                raise type(error)(f"record {index}, key {column.key!r}: {error}") from None
            row.append(_render_text(text, column.max_width))
        rows.append(row)

    widths = [
        max([MIN_COLUMN_WIDTH, len(header[i])] + [len(row[i]) for row in rows])
        for i in range(len(resolved))
    ]

    def line(cells: list[str]) -> str:
        padded = (_pad(cell, w, c.align) for cell, w, c in zip(cells, widths, resolved))
        return "| " + " | ".join(padded) + " |"

    body = [line(row) for row in rows]
    if style == "markdown":
        return "\n".join([line(header), _markdown_rule(resolved, widths), *body])
    border = "+" + "+".join("-" * (w + 2) for w in widths) + "+"
    return "\n".join([border, line(header), border, *body, *([border] if body else [])])


def _markdown_rule(columns: Sequence[Column], widths: Sequence[int]) -> str:
    rules = []
    for column, width in zip(columns, widths):
        if column.align == "right":
            rules.append("-" * (width - 1) + ":")
        elif column.align == "center":
            rules.append(":" + "-" * (width - 2) + ":")
        else:
            rules.append(":" + "-" * (width - 1))
    return "| " + " | ".join(rules) + " |"
