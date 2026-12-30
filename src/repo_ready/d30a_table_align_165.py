"""Deterministic ASCII and Markdown tables from structured records (variant d30a-165).

``format_table`` renders a sequence of mappings as a fixed-width table.  Each
:class:`Column` selects a record key and controls its header, alignment and an
optional maximum width.  When no columns are given they are inferred from the
union of record keys in sorted order, so the output never depends on dict
insertion order.

Cell values may be ``str``, ``int``, finite ``float``, ``bool`` or ``None``.
Values are processed in a fixed order:

1. converted to text (``None`` becomes the empty string, booleans become
   ``true``/``false`` and floats use ``repr``);
2. tab, newline and carriage return are escaped to ``\\t``, ``\\n`` and
   ``\\r`` so every row stays on one line; any other control character,
   Unicode line/paragraph separator or lone surrogate is rejected;
3. truncated to the column's ``max_width`` with a trailing ``...``;
4. for Markdown, ``\\`` and ``|`` are backslash-escaped so cells cannot
   break the row structure.

Widths are counted in code points.  Invalid input raises
:class:`TableFormatError` (a ``ValueError``).  Only the standard library is used.
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import Enum

__all__ = [
    "ELLIPSIS",
    "MAX_COLUMNS",
    "MAX_WIDTH",
    "MIN_WIDTH",
    "Alignment",
    "Column",
    "TableFormatError",
    "TableStyle",
    "format_table",
]

ELLIPSIS = "..."
MIN_WIDTH = len(ELLIPSIS) + 1
MAX_WIDTH = 200
MAX_COLUMNS = 64
# Markdown separators need room for ``:-:``.
_MIN_MARKDOWN_WIDTH = 3

_WHITESPACE_ESCAPES = {"\t": "\\t", "\n": "\\n", "\r": "\\r"}
_FORBIDDEN_RE = re.compile(
    r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f"
    r"\N{LINE SEPARATOR}\N{PARAGRAPH SEPARATOR}\ud800-\udfff]"
)


class TableFormatError(ValueError):
    """Raised when records, columns or options are invalid."""


class Alignment(Enum):
    LEFT = "left"
    RIGHT = "right"
    CENTER = "center"


class TableStyle(Enum):
    ASCII = "ascii"
    MARKDOWN = "markdown"


@dataclass(frozen=True)
class Column:
    """A rendered column: the record ``key`` plus presentation options."""

    key: str
    header: str | None = None
    align: Alignment = Alignment.LEFT
    max_width: int | None = None

    def __post_init__(self) -> None:
        _check_label(self.key, "column key")
        if self.header is not None:
            _check_label(self.header, f"header of column {self.key!r}")
        if not isinstance(self.align, Alignment):
            raise TableFormatError(f"align of column {self.key!r} must be an Alignment")
        if self.max_width is not None:
            if not isinstance(self.max_width, int) or isinstance(self.max_width, bool):
                raise TableFormatError(f"max_width of column {self.key!r} must be an int")
            if not MIN_WIDTH <= self.max_width <= MAX_WIDTH:
                raise TableFormatError(
                    f"max_width of column {self.key!r} must be between {MIN_WIDTH} and {MAX_WIDTH}"
                )

    @property
    def title(self) -> str:
        return self.key if self.header is None else self.header


def format_table(
    records: Sequence[Mapping[str, object]],
    columns: Sequence[Column] | None = None,
    *,
    style: TableStyle = TableStyle.MARKDOWN,
    allow_missing: bool = False,
) -> str:
    """Render ``records`` as a table and return it with a trailing newline.

    Records keep their input order.  Keys not selected by ``columns`` are
    ignored; a selected key missing from a record raises unless
    ``allow_missing`` is true, in which case the cell is left empty.
    """
    if not isinstance(style, TableStyle):
        raise TableFormatError("style must be a TableStyle")
    if not isinstance(allow_missing, bool):
        raise TableFormatError("allow_missing must be a bool")
    rows = _check_records(records)
    cols = _infer_columns(rows) if columns is None else _check_columns(columns)
    markdown = style is TableStyle.MARKDOWN

    header = [_render_text(col.title, col, markdown) for col in cols]
    body = [
        [_render_cell(index, row, col, markdown, allow_missing) for col in cols]
        for index, row in enumerate(rows)
    ]
    floor = _MIN_MARKDOWN_WIDTH if markdown else 1
    widths = [
        max([floor, len(header[i])] + [len(line[i]) for line in body]) for i in range(len(cols))
    ]
    aligns = [col.align for col in cols]

    lines: list[str] = []
    if markdown:
        lines.append(_join_row(header, widths, aligns))
        lines.append("| " + " | ".join(_markdown_rule(w, a) for w, a in zip(widths, aligns)) + " |")
        lines.extend(_join_row(line, widths, aligns) for line in body)
    else:
        border = "+" + "+".join("-" * (w + 2) for w in widths) + "+"
        lines.extend([border, _join_row(header, widths, aligns), border])
        if body:
            lines.extend(_join_row(line, widths, aligns) for line in body)
            lines.append(border)
    return "\n".join(lines) + "\n"


def _check_label(value: object, what: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise TableFormatError(f"{what} must be a non-empty string")
    if _FORBIDDEN_RE.search(value) or any(ch in value for ch in _WHITESPACE_ESCAPES):
        raise TableFormatError(f"{what} contains control characters")


def _check_records(records: object) -> list[Mapping[str, object]]:
    if not isinstance(records, (list, tuple)):
        raise TableFormatError("records must be a list or tuple of mappings")
    for index, record in enumerate(records):
        if not isinstance(record, Mapping):
            raise TableFormatError(f"record {index} must be a mapping")
        for key in record:
            if not isinstance(key, str):
                raise TableFormatError(f"record {index} has a non-string key {key!r}")
    return list(records)


def _check_columns(columns: object) -> list[Column]:
    if not isinstance(columns, (list, tuple)):
        raise TableFormatError("columns must be a list or tuple of Column")
    if not columns:
        raise TableFormatError("columns must not be empty")
    if len(columns) > MAX_COLUMNS:
        raise TableFormatError(f"at most {MAX_COLUMNS} columns are supported")
    seen: set[str] = set()
    for column in columns:
        if not isinstance(column, Column):
            raise TableFormatError("columns must contain only Column instances")
        if column.key in seen:
            raise TableFormatError(f"duplicate column key {column.key!r}")
        seen.add(column.key)
    return list(columns)


def _infer_columns(rows: list[Mapping[str, object]]) -> list[Column]:
    keys = sorted({key for row in rows for key in row})
    if not keys:
        raise TableFormatError("cannot infer columns from empty records; pass columns")
    return _check_columns([Column(key) for key in keys])


def _render_cell(
    index: int, row: Mapping[str, object], col: Column, markdown: bool, allow_missing: bool
) -> str:
    if col.key not in row:
        if not allow_missing:
            raise TableFormatError(f"record {index} is missing key {col.key!r}")
        return ""
    value = row[col.key]
    if value is None:
        text = ""
    elif isinstance(value, bool):
        text = "true" if value else "false"
    elif isinstance(value, int):
        text = str(value)
    elif isinstance(value, float):
        if not math.isfinite(value):
            raise TableFormatError(f"record {index} key {col.key!r} is not a finite number")
        text = repr(value)
    elif isinstance(value, str):
        if _FORBIDDEN_RE.search(value):
            raise TableFormatError(f"record {index} key {col.key!r} contains control characters")
        text = value
    else:
        raise TableFormatError(
            f"record {index} key {col.key!r} has unsupported type {type(value).__name__}"
        )
    return _render_text(text, col, markdown)


def _render_text(text: str, col: Column, markdown: bool) -> str:
    for raw, escaped in _WHITESPACE_ESCAPES.items():
        text = text.replace(raw, escaped)
    if col.max_width is not None and len(text) > col.max_width:
        text = text[: col.max_width - len(ELLIPSIS)] + ELLIPSIS
    if markdown:
        text = text.replace("\\", "\\\\").replace("|", "\\|")
    return text


def _pad(text: str, width: int, align: Alignment) -> str:
    if align is Alignment.RIGHT:
        return text.rjust(width)
    if align is Alignment.CENTER:
        return text.center(width)
    return text.ljust(width)


def _join_row(cells: list[str], widths: list[int], aligns: list[Alignment]) -> str:
    return "| " + " | ".join(_pad(c, w, a) for c, w, a in zip(cells, widths, aligns)) + " |"


def _markdown_rule(width: int, align: Alignment) -> str:
    if align is Alignment.RIGHT:
        return "-" * (width - 1) + ":"
    if align is Alignment.CENTER:
        return ":" + "-" * (width - 2) + ":"
    return ":" + "-" * (width - 1)
