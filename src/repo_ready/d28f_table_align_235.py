"""Format structured records into deterministic ASCII or Markdown tables.

Pure standard library.  :func:`format_table` takes a sequence of mappings and
renders one row per record:

- columns come from explicit :class:`Column` specs, or are inferred from the
  record keys in first-seen order;
- each column is aligned ``left``, ``right`` or ``center`` and may cap its
  cell text at ``max_width`` characters, truncating with ``...``;
- cell values must be ``str``, ``int``, ``float``, ``bool`` or ``None``;
  ``None`` and missing keys render as the ``placeholder``;
- line breaks and tabs collapse to spaces, and in Markdown ``|`` is escaped;
- ``sort_by`` orders rows by the given column keys (numbers before strings,
  ``None`` last) with a stable sort, so equal rows keep their input order.

The output always ends with a newline and is identical for identical input.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass

__all__ = [
    "ALIGNMENTS",
    "ELLIPSIS",
    "MIN_MAX_WIDTH",
    "STYLES",
    "Column",
    "format_table",
]

ALIGNMENTS = ("left", "right", "center")
STYLES = ("markdown", "ascii")
ELLIPSIS = "..."
#: Smallest ``max_width`` that keeps at least one character before the ellipsis.
MIN_MAX_WIDTH = len(ELLIPSIS) + 1
#: Markdown separators need at least three characters (``:-:``).
_MIN_MARKDOWN_WIDTH = 3

Cell = str | int | float | bool | None


@dataclass(frozen=True)
class Column:
    """How one record key is rendered; ``header`` defaults to ``key``."""

    key: str
    header: str | None = None
    align: str = "left"
    max_width: int | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.key, str) or not self.key.strip():
            raise ValueError("column key must be a non-empty string")
        if self.header is not None and not isinstance(self.header, str):
            raise TypeError(f"column {self.key!r}: header must be a string")
        if self.align not in ALIGNMENTS:
            raise ValueError(f"column {self.key!r}: align must be one of {ALIGNMENTS}, got {self.align!r}")
        if self.max_width is not None:
            if isinstance(self.max_width, bool) or not isinstance(self.max_width, int):
                raise TypeError(f"column {self.key!r}: max_width must be an int")
            if self.max_width < MIN_MAX_WIDTH:
                raise ValueError(f"column {self.key!r}: max_width must be at least {MIN_MAX_WIDTH}")

    @property
    def title(self) -> str:
        return self.key if self.header is None else self.header


def format_table(
    records: Iterable[Mapping[str, Cell]],
    columns: Sequence[Column | str] | None = None,
    *,
    style: str = "markdown",
    sort_by: Sequence[str] = (),
    placeholder: str = "",
) -> str:
    """Render ``records`` as a table in ``style`` (``markdown`` or ``ascii``).

    Raises ``TypeError`` for records, values or options of the wrong type and
    ``ValueError`` for unknown styles, duplicate or unknown column keys, and
    when no columns can be determined.
    """
    if style not in STYLES:
        raise ValueError(f"style must be one of {STYLES}, got {style!r}")
    if not isinstance(placeholder, str):
        raise TypeError("placeholder must be a string")
    rows = _validate_records(records)
    cols = _resolve_columns(rows, columns)
    keys = [col.key for col in cols]
    if isinstance(sort_by, str):
        raise TypeError("sort_by must be a sequence of column keys, not a string")
    for key in sort_by:
        if key not in keys:
            raise ValueError(f"sort_by key {key!r} is not a column")

    rows = sorted(rows, key=lambda row: tuple(_sort_key(row.get(key)) for key in sort_by))
    escape_pipes = style == "markdown"
    header = [_clean(col.title, None, escape_pipes) for col in cols]
    body = [
        [_clean(_to_text(row.get(col.key), placeholder), col.max_width, escape_pipes) for col in cols]
        for row in rows
    ]
    minimum = _MIN_MARKDOWN_WIDTH if style == "markdown" else 1
    widths = [max([minimum, len(header[i])] + [len(line[i]) for line in body]) for i in range(len(cols))]

    if style == "markdown":
        lines = [
            _join_row(header, cols, widths),
            "| " + " | ".join(_markdown_rule(col.align, width) for col, width in zip(cols, widths)) + " |",
            *(_join_row(line, cols, widths) for line in body),
        ]
    else:
        border = "+" + "+".join("-" * (width + 2) for width in widths) + "+"
        lines = [
            border,
            _join_row(header, cols, widths),
            border,
            *(_join_row(line, cols, widths) for line in body),
        ]
        if body:
            lines.append(border)
    return "\n".join(lines) + "\n"


def _validate_records(records: Iterable[Mapping[str, Cell]]) -> list[Mapping[str, Cell]]:
    if isinstance(records, (str, bytes, Mapping)) or not isinstance(records, Iterable):
        raise TypeError("records must be an iterable of mappings")
    rows = list(records)
    for index, row in enumerate(rows):
        if not isinstance(row, Mapping):
            raise TypeError(f"record {index} must be a mapping, got {type(row).__name__}")
        for key, value in row.items():
            if not isinstance(key, str):
                raise TypeError(f"record {index}: keys must be strings, got {key!r}")
            if value is not None and not isinstance(value, (str, int, float)):
                raise TypeError(f"record {index}: unsupported value type {type(value).__name__} for {key!r}")
            if isinstance(value, float) and math.isnan(value):
                raise ValueError(f"record {index}: NaN is not allowed for {key!r}")
    return rows


def _resolve_columns(rows: list[Mapping[str, Cell]], columns: Sequence[Column | str] | None) -> list[Column]:
    if columns is None:
        inferred: dict[str, None] = {}
        for row in rows:
            inferred.update(dict.fromkeys(row))
        cols = [Column(key) for key in inferred]
    else:
        if isinstance(columns, str):
            raise TypeError("columns must be a sequence, not a string")
        cols = []
        for spec in columns:
            if isinstance(spec, str):
                cols.append(Column(spec))
            elif isinstance(spec, Column):
                cols.append(spec)
            else:
                raise TypeError(f"columns must be Column or str, got {type(spec).__name__}")
    if not cols:
        raise ValueError("at least one column is required")
    keys = [col.key for col in cols]
    duplicates = sorted({key for key in keys if keys.count(key) > 1})
    if duplicates:
        raise ValueError(f"duplicate column keys: {', '.join(duplicates)}")
    return cols


def _to_text(value: Cell, placeholder: str) -> str:
    if value is None:
        return placeholder
    if isinstance(value, bool):
        return "true" if value else "false"
    return str(value)


def _clean(text: str, max_width: int | None, escape_pipes: bool) -> str:
    for whitespace in ("\r\n", "\r", "\n", "\t"):
        text = text.replace(whitespace, " ")
    if max_width is not None and len(text) > max_width:
        text = text[: max_width - len(ELLIPSIS)] + ELLIPSIS
    if escape_pipes:
        text = text.replace("|", "\\|")
    return text


def _sort_key(value: Cell) -> tuple[int, float | str]:
    if value is None:
        return (2, "")
    if isinstance(value, str):
        return (1, value)
    return (0, value)


def _pad(text: str, width: int, align: str) -> str:
    if align == "right":
        return text.rjust(width)
    if align == "center":
        # str.center places odd padding inconsistently; keep the extra space on the right.
        left = (width - len(text)) // 2
        return (" " * left + text).ljust(width)
    return text.ljust(width)


def _join_row(cells: list[str], cols: list[Column], widths: list[int]) -> str:
    return "| " + " | ".join(_pad(cell, width, col.align) for cell, col, width in zip(cells, cols, widths)) + " |"


def _markdown_rule(align: str, width: int) -> str:
    if align == "right":
        return "-" * (width - 1) + ":"
    if align == "center":
        return ":" + "-" * (width - 2) + ":"
    return ":" + "-" * (width - 1)
