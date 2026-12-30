"""Deterministic ASCII/Markdown tables from structured records (variant d30b-185).

``format_table`` renders a sequence of mappings as either a boxed ASCII table
or a GitHub-flavoured Markdown pipe table.  Each :class:`Column` names the
record key to read, the header text, the alignment and an optional maximum
width; longer cells are truncated with :data:`ELLIPSIS`.

Cells may be ``str``, ``int``, ``float``, ``bool`` or ``None``.  Control
characters and line separators are escaped (``\\n``, ``\\t``, ``\\r``, ``\\xNN``,
``\\uNNNN``) so every row stays
on one line, and in Markdown ``|`` and ``\\`` are backslash-escaped.  Escape
sequences are never split by truncation.  Rows keep their input order unless
``sort_by`` is given, in which case a stable sort is applied; columns always
follow the given order (``columns_from_records`` derives them sorted by key).
Identical input always yields identical output.  Only the standard library is
used.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal, Union

__all__ = [
    "ALIGNMENTS",
    "ELLIPSIS",
    "MIN_MAX_WIDTH",
    "STYLES",
    "Cell",
    "Column",
    "columns_from_records",
    "format_cell",
    "format_table",
]

Cell = Union[str, int, float, bool, None]
Align = Literal["left", "right", "center"]
Style = Literal["ascii", "markdown"]

ALIGNMENTS: tuple[str, ...] = ("left", "right", "center")
STYLES: tuple[str, ...] = ("ascii", "markdown")
ELLIPSIS = "..."
MIN_MAX_WIDTH = len(ELLIPSIS) + 1
# Markdown needs at least three dashes in each delimiter cell.
_MARKDOWN_MIN_WIDTH = 3
_CONTROL_ESCAPES = {"\n": "\\n", "\t": "\\t", "\r": "\\r"}
_LINE_SEPARATORS = "\N{LINE SEPARATOR}\N{PARAGRAPH SEPARATOR}"


@dataclass(frozen=True)
class Column:
    """One table column: the record ``key`` to read and how to show it."""

    key: str
    header: str | None = None
    align: Align = "left"
    max_width: int | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.key, str) or not self.key:
            raise ValueError("column key must be a non-empty string")
        if self.header is not None and not isinstance(self.header, str):
            raise TypeError(f"column {self.key!r}: header must be a string or None")
        if self.align not in ALIGNMENTS:
            raise ValueError(
                f"column {self.key!r}: align must be one of {ALIGNMENTS}, got {self.align!r}"
            )
        if self.max_width is not None:
            if not isinstance(self.max_width, int) or isinstance(self.max_width, bool):
                raise TypeError(f"column {self.key!r}: max_width must be an int or None")
            if self.max_width < MIN_MAX_WIDTH:
                raise ValueError(
                    f"column {self.key!r}: max_width must be >= {MIN_MAX_WIDTH}, "
                    f"got {self.max_width}"
                )

    @property
    def title(self) -> str:
        """The header text, defaulting to the key."""
        return self.key if self.header is None else self.header


def format_cell(value: Cell) -> str:
    """Return the canonical text for a cell value, before escaping."""
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"cell value must be finite, got {value!r}")
        return repr(value)
    if isinstance(value, str):
        return value
    raise TypeError(f"unsupported cell type {type(value).__name__}")


def columns_from_records(records: Sequence[Mapping[str, Cell]]) -> list[Column]:
    """Derive left-aligned columns for every key in ``records``, sorted by key."""
    keys: set[str] = set()
    for index, record in enumerate(_validate_records(records)):
        keys.update(_record_keys(record, index))
    return [Column(key) for key in sorted(keys)]


def format_table(
    records: Sequence[Mapping[str, Cell]],
    columns: Sequence[Column],
    *,
    style: Style = "ascii",
    sort_by: str | None = None,
) -> str:
    """Render ``records`` as a table with the given ``columns``.

    Every record must provide every column key; extra keys are ignored.  With
    no records only the header is rendered.  The result has no trailing
    newline.
    """
    if style not in STYLES:
        raise ValueError(f"style must be one of {STYLES}, got {style!r}")
    columns = _validate_columns(columns)
    records = _validate_records(records)
    keys = [column.key for column in columns]
    for index, record in enumerate(records):
        present = set(_record_keys(record, index))
        missing = [key for key in keys if key not in present]
        if missing:
            raise ValueError(f"record {index} is missing keys: {missing}")
    if sort_by is not None:
        if sort_by not in keys:
            raise ValueError(f"sort_by {sort_by!r} is not a column key")
        records = _sorted_records(records, sort_by)

    markdown = style == "markdown"
    header = [_fit(_tokens(column.title, markdown), column.max_width) for column in columns]
    body = [
        [
            _fit(_tokens(format_cell(record[column.key]), markdown), column.max_width)
            for column in columns
        ]
        for record in records
    ]
    min_width = _MARKDOWN_MIN_WIDTH if markdown else 1
    widths = [
        max([min_width, len(header[i])] + [len(row[i]) for row in body])
        for i in range(len(columns))
    ]
    aligns = [column.align for column in columns]

    def line(cells: list[str]) -> str:
        padded = (_pad(cell, width, align) for cell, width, align in zip(cells, widths, aligns))
        return "| " + " | ".join(padded) + " |"

    if markdown:
        delimiters = [_delimiter(width, align) for width, align in zip(widths, aligns)]
        lines = [line(header), "| " + " | ".join(delimiters) + " |"]
        lines.extend(line(row) for row in body)
        return "\n".join(lines)

    border = "+" + "+".join("-" * (width + 2) for width in widths) + "+"
    lines = [border, line(header), border]
    if body:
        lines.extend(line(row) for row in body)
        lines.append(border)
    return "\n".join(lines)


def _validate_columns(columns: Sequence[Column]) -> list[Column]:
    if isinstance(columns, (str, bytes)) or not isinstance(columns, Sequence):
        raise TypeError("columns must be a sequence of Column")
    if not columns:
        raise ValueError("at least one column is required")
    seen: set[str] = set()
    for column in columns:
        if not isinstance(column, Column):
            raise TypeError(f"columns must contain Column instances, got {type(column).__name__}")
        if column.key in seen:
            raise ValueError(f"duplicate column key {column.key!r}")
        seen.add(column.key)
    return list(columns)


def _validate_records(records: Sequence[Mapping[str, Cell]]) -> list[Mapping[str, Cell]]:
    if isinstance(records, (str, bytes)) or not isinstance(records, Sequence):
        raise TypeError("records must be a sequence of mappings")
    for index, record in enumerate(records):
        if not isinstance(record, Mapping):
            raise TypeError(f"record {index} must be a mapping, got {type(record).__name__}")
    return list(records)


def _record_keys(record: Mapping[str, Cell], index: int) -> Sequence[str]:
    keys = list(record.keys())
    for key in keys:
        if not isinstance(key, str):
            raise TypeError(f"record {index} has a non-string key {key!r}")
    return keys


def _sorted_records(records: list[Mapping[str, Cell]], key: str) -> list[Mapping[str, Cell]]:
    """Stable sort by ``key``; ``None`` sorts first and other values must share a kind."""
    kinds: set[str] = set()
    for index, record in enumerate(records):
        value = record[key]
        format_cell(value)  # rejects unsupported and non-finite values early
        if value is None:
            continue
        if isinstance(value, bool):
            kinds.add("bool")
        elif isinstance(value, str):
            kinds.add("str")
        else:
            kinds.add("number")
        if len(kinds) > 1:
            raise TypeError(f"cannot sort by {key!r}: record {index} mixes value types")
    return sorted(records, key=lambda record: (0, 0) if record[key] is None else (1, record[key]))


def _tokens(text: str, markdown: bool) -> list[str]:
    """Split ``text`` into display units, each escaped and indivisible."""
    tokens = []
    for char in text:
        if char in _CONTROL_ESCAPES:
            tokens.append(_CONTROL_ESCAPES[char])
        elif ord(char) < 0x20 or 0x7F <= ord(char) <= 0x9F:
            tokens.append(f"\\x{ord(char):02x}")
        elif char in _LINE_SEPARATORS:
            tokens.append(f"\\u{ord(char):04x}")
        elif markdown and char in "|\\":
            tokens.append("\\" + char)
        else:
            tokens.append(char)
    return tokens


def _fit(tokens: list[str], max_width: int | None) -> str:
    """Join ``tokens``, truncating with :data:`ELLIPSIS` to at most ``max_width``."""
    text = "".join(tokens)
    if max_width is None or len(text) <= max_width:
        return text
    budget = max_width - len(ELLIPSIS)
    kept = []
    used = 0
    for token in tokens:
        if used + len(token) > budget:
            break
        kept.append(token)
        used += len(token)
    return "".join(kept) + ELLIPSIS


def _pad(text: str, width: int, align: str) -> str:
    extra = width - len(text)
    if align == "right":
        return " " * extra + text
    if align == "center":
        left = extra // 2
        return " " * left + text + " " * (extra - left)
    return text + " " * extra


def _delimiter(width: int, align: str) -> str:
    if align == "right":
        return "-" * (width - 1) + ":"
    if align == "center":
        return ":" + "-" * (width - 2) + ":"
    return ":" + "-" * (width - 1)
