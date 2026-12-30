"""Deterministic ASCII/Markdown table rendering (table_align, variant d30b-055).

Records are mappings from column key to a scalar cell value (``str``, ``int``,
``float``, ``bool`` or ``None``). Columns are declared explicitly, so output
never depends on mapping iteration order. Rows keep their input order unless a
``sort_by`` column is given, in which case they are stably sorted by that
column's value (numbers before text, ``None`` last).
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

Align = Literal["left", "right", "center"]
Style = Literal["markdown", "ascii"]
Cell = str | int | float | bool | None

ALIGNMENTS: tuple[str, ...] = ("left", "right", "center")
STYLES: tuple[str, ...] = ("markdown", "ascii")
ELLIPSIS = "..."
MIN_MAX_WIDTH = len(ELLIPSIS)
_MARKDOWN_MIN_WIDTH = 3
_WHITESPACE_CONTROLS = {"\r\n": " ", "\n": " ", "\r": " ", "\t": " "}


@dataclass(frozen=True)
class Column:
    """A table column: record ``key``, display ``header``, alignment and width cap."""

    key: str
    header: str | None = None
    align: Align = "left"
    max_width: int | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.key, str) or not self.key.strip():
            raise ValueError(f"column key must be a non-empty string, got {self.key!r}")
        if self.header is not None and not isinstance(self.header, str):
            raise ValueError(f"column header must be a string or None, got {self.header!r}")
        if self.align not in ALIGNMENTS:
            raise ValueError(f"column align must be one of {ALIGNMENTS}, got {self.align!r}")
        if self.max_width is not None:
            if not isinstance(self.max_width, int) or isinstance(self.max_width, bool):
                raise ValueError(f"column max_width must be an int or None, got {self.max_width!r}")
            if self.max_width < MIN_MAX_WIDTH:
                raise ValueError(f"column max_width must be >= {MIN_MAX_WIDTH}, got {self.max_width}")

    @property
    def title(self) -> str:
        return self.key if self.header is None else self.header


def truncate(text: str, max_width: int | None) -> str:
    """Cut ``text`` to ``max_width`` characters, marking the cut with ``...``."""
    if max_width is not None and (
        not isinstance(max_width, int) or isinstance(max_width, bool) or max_width < MIN_MAX_WIDTH
    ):
        raise ValueError(f"max_width must be an int >= {MIN_MAX_WIDTH} or None, got {max_width!r}")
    if max_width is None or len(text) <= max_width:
        return text
    return text[: max_width - len(ELLIPSIS)] + ELLIPSIS


def escape_cell(text: str, style: Style) -> str:
    """Flatten line breaks/tabs to spaces and, for Markdown, escape ``\\`` and ``|``."""
    if style not in STYLES:
        raise ValueError(f"style must be one of {STYLES}, got {style!r}")
    for raw, replacement in _WHITESPACE_CONTROLS.items():
        text = text.replace(raw, replacement)
    if any(ord(ch) < 32 or ord(ch) == 127 for ch in text):
        raise ValueError(f"cell text contains control characters: {text!r}")
    if style == "markdown":
        text = text.replace("\\", "\\\\").replace("|", "\\|")
    return text


def format_value(value: object, placeholder: str = "") -> str:
    """Convert a scalar cell value to text; reject anything else."""
    if value is None:
        return placeholder
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"cell value must be finite, got {value!r}")
        return repr(value)
    if isinstance(value, (int, str)):
        return str(value)
    raise ValueError(f"cell value must be str, int, float, bool or None, got {type(value).__name__}")


def render_table(
    records: Iterable[Mapping[str, Cell]],
    columns: Sequence[Column],
    *,
    style: Style = "markdown",
    placeholder: str = "",
    sort_by: str | None = None,
) -> str:
    """Render ``records`` as a Markdown or ASCII table terminated by a newline.

    Every record must be a mapping containing every column key; extra keys are
    ignored. ``max_width`` limits a cell's text before Markdown escaping, so an
    escaped cell may be wider. Raises ``ValueError`` on malformed columns,
    records or options.
    """
    if style not in STYLES:
        raise ValueError(f"style must be one of {STYLES}, got {style!r}")
    if not isinstance(placeholder, str):
        raise ValueError(f"placeholder must be a string, got {placeholder!r}")
    escape_cell(placeholder, style)
    columns = _validate_columns(columns)
    rows = _validate_records(records, columns)
    if sort_by is not None:
        if sort_by not in {column.key for column in columns}:
            raise ValueError(f"sort_by must name a column key, got {sort_by!r}")
        rows.sort(key=lambda row: _sort_key(row[sort_by]))

    header = [_cell_text(column.title, column, style) for column in columns]
    body = [
        [_cell_text(format_value(row[column.key], placeholder), column, style) for column in columns]
        for row in rows
    ]
    minimum = _MARKDOWN_MIN_WIDTH if style == "markdown" else 1
    widths = [
        max([minimum, len(header[i])] + [len(line[i]) for line in body]) for i in range(len(columns))
    ]
    if style == "markdown":
        lines = [_join_row(header, columns, widths)]
        lines.append("| " + " | ".join(_markdown_rule(c.align, w) for c, w in zip(columns, widths)) + " |")
        lines.extend(_join_row(line, columns, widths) for line in body)
    else:
        border = "+" + "+".join("-" * (w + 2) for w in widths) + "+"
        lines = [border, _join_row(header, columns, widths), border]
        lines.extend(_join_row(line, columns, widths) for line in body)
        if body:
            lines.append(border)
    return "\n".join(lines) + "\n"


def _validate_columns(columns: Sequence[Column]) -> tuple[Column, ...]:
    if isinstance(columns, (str, bytes)) or not isinstance(columns, Sequence):
        raise ValueError("columns must be a sequence of Column")
    if not columns:
        raise ValueError("columns must not be empty")
    seen: set[str] = set()
    for column in columns:
        if not isinstance(column, Column):
            raise ValueError(f"columns must contain Column instances, got {type(column).__name__}")
        if column.key in seen:
            raise ValueError(f"duplicate column key {column.key!r}")
        seen.add(column.key)
    return tuple(columns)


def _validate_records(records: Iterable[Mapping[str, Cell]], columns: tuple[Column, ...]) -> list[Mapping[str, Cell]]:
    if isinstance(records, (str, bytes, Mapping)) or not isinstance(records, Iterable):
        raise ValueError("records must be an iterable of mappings")
    rows = []
    for index, record in enumerate(records):
        if not isinstance(record, Mapping):
            raise ValueError(f"record {index} must be a mapping, got {type(record).__name__}")
        missing = [column.key for column in columns if column.key not in record]
        if missing:
            raise ValueError(f"record {index} is missing keys: {', '.join(missing)}")
        for column in columns:
            format_value(record[column.key])
        rows.append(record)
    return rows


def _sort_key(value: Cell) -> tuple[int, float | str]:
    if value is None:
        return (2, "")
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return (0, value)
    return (1, format_value(value))


def _cell_text(text: str, column: Column, style: Style) -> str:
    return escape_cell(truncate(text, column.max_width), style)


def _pad(text: str, width: int, align: str) -> str:
    if align == "right":
        return text.rjust(width)
    if align == "center":
        gap = width - len(text)
        return " " * (gap // 2) + text + " " * (gap - gap // 2)
    return text.ljust(width)


def _join_row(cells: Sequence[str], columns: Sequence[Column], widths: Sequence[int]) -> str:
    padded = (_pad(cell, width, column.align) for cell, column, width in zip(cells, columns, widths))
    return "| " + " | ".join(padded) + " |"


def _markdown_rule(align: str, width: int) -> str:
    if align == "right":
        return "-" * (width - 1) + ":"
    if align == "center":
        return ":" + "-" * (width - 2) + ":"
    return "-" * width
