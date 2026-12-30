"""Render structured records as deterministic ASCII or Markdown tables.

Pure standard library (variant d30a-055, ``table_align``).

:func:`render_table` takes records (mappings with string keys) and a sequence
of :class:`Column` definitions and returns a single string:

- columns are aligned (:class:`Align`) and padded to the widest cell;
- a column may cap its rendered width with ``max_width``; longer cells are
  cut and end in ``...`` when the cap allows room for it;
- cells are escaped: backslashes and control characters always, and ``|``
  for Markdown, so that every cell stays on one line in one column;
- rows keep the input order unless ``sort_by`` names columns to sort on; the
  sort is stable and compares the formatted cell text, so output is
  deterministic.

Cell values may be ``str``, ``int``, ``float`` (finite), ``bool`` or ``None``
(rendered empty).  ``bool`` renders as ``true``/``false``.  Any other type
raises :class:`TypeError`; NaN, infinities and integers too large to format
raise :class:`ValueError`.  A record that lacks a column's key raises
:class:`ValueError`.  Records and columns are fully validated before any
output is produced.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from enum import Enum
from math import isfinite

__all__ = [
    "Align",
    "Column",
    "TableStyle",
    "render_table",
]

MIN_WIDTH = 3
ELLIPSIS = "..."


class Align(Enum):
    """Horizontal alignment of a column's cells."""

    LEFT = "left"
    RIGHT = "right"
    CENTER = "center"


class TableStyle(Enum):
    """Output dialect: boxed ASCII grid or GitHub-flavoured Markdown."""

    ASCII = "ascii"
    MARKDOWN = "markdown"


@dataclass(frozen=True)
class Column:
    """One output column.

    ``key`` names the record field, ``header`` is the heading (defaults to
    ``key``), ``align`` the cell alignment and ``max_width`` an optional cap on
    the rendered width of each cell, header included.
    """

    key: str
    header: str | None = None
    align: Align = Align.LEFT
    max_width: int | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.key, str):
            raise TypeError(f"Column.key must be str, not {type(self.key).__name__}")
        if not self.key:
            raise ValueError("Column.key must be a non-empty string")
        if self.header is None:
            object.__setattr__(self, "header", self.key)
        elif not isinstance(self.header, str):
            raise TypeError(
                f"Column.header must be str or None, not {type(self.header).__name__}"
            )
        if not isinstance(self.align, Align):
            raise TypeError(
                f"Column.align must be an Align, not {type(self.align).__name__}"
            )
        if self.max_width is not None:
            if isinstance(self.max_width, bool) or not isinstance(self.max_width, int):
                raise TypeError(
                    "Column.max_width must be int or None, "
                    f"not {type(self.max_width).__name__}"
                )
            if self.max_width < 1:
                raise ValueError("Column.max_width must be at least 1")


def _format_value(value: object, where: str) -> str:
    """Return the unescaped text of one cell value, validating its type."""
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, str):
        return value
    if isinstance(value, int):
        try:
            return str(value)
        except ValueError as exc:  # integer exceeds the int->str digit limit
            raise ValueError(f"{where}: integer too large to format") from exc
    if isinstance(value, float):
        if not isfinite(value):
            raise ValueError(f"{where}: non-finite float {value!r} is not allowed")
        return repr(value)
    raise TypeError(f"{where}: unsupported cell type {type(value).__name__}")


def _escape_units(text: str, style: TableStyle) -> list[str]:
    """Split text into one escaped unit per character, so cuts never split an escape."""
    units: list[str] = []
    for ch in text:
        if ch == "\\":
            units.append("\\\\")
        elif ch == "|" and style is TableStyle.MARKDOWN:
            units.append("\\|")
        elif ch == "\n":
            units.append("\\n")
        elif ch == "\r":
            units.append("\\r")
        elif ch == "\t":
            units.append("\\t")
        elif ord(ch) < 0x20 or ord(ch) == 0x7F:
            units.append(f"\\x{ord(ch):02x}")
        else:
            units.append(ch)
    return units


def _fit(units: list[str], max_width: int | None) -> str:
    """Join escaped units, cutting to ``max_width`` (with ``...`` when it fits)."""
    total = sum(len(u) for u in units)
    if max_width is None or total <= max_width:
        return "".join(units)
    budget = max_width - len(ELLIPSIS) if max_width >= len(ELLIPSIS) else max_width
    kept: list[str] = []
    used = 0
    for unit in units:
        if used + len(unit) > budget:
            break
        kept.append(unit)
        used += len(unit)
    if max_width >= len(ELLIPSIS):
        return "".join(kept) + ELLIPSIS
    return "".join(kept)


def _pad(text: str, width: int, align: Align) -> str:
    gap = width - len(text)
    if align is Align.RIGHT:
        return " " * gap + text
    if align is Align.CENTER:
        left = gap // 2
        return " " * left + text + " " * (gap - left)
    return text + " " * gap


def _separator(width: int, align: Align, style: TableStyle) -> str:
    if style is TableStyle.ASCII:
        return "-" * (width + 2)
    if align is Align.LEFT:
        return ":" + "-" * (width - 1)
    if align is Align.RIGHT:
        return "-" * (width - 1) + ":"
    if align is Align.CENTER:
        return ":" + "-" * (width - 2) + ":"
    return "-" * width


def _validate_columns(columns: object) -> tuple[Column, ...]:
    if isinstance(columns, (str, bytes, Mapping)) or not isinstance(columns, Iterable):
        raise TypeError("columns must be a sequence of Column")
    cols = tuple(columns)
    if not cols:
        raise ValueError("at least one column is required")
    seen: set[str] = set()
    for col in cols:
        if not isinstance(col, Column):
            raise TypeError(f"columns must hold Column, not {type(col).__name__}")
        if col.key in seen:
            raise ValueError(f"duplicate column key {col.key!r}")
        seen.add(col.key)
    return cols


def _validate_sort(sort_by: object, keys: set[str]) -> tuple[str, ...] | None:
    if sort_by is None:
        return None
    if isinstance(sort_by, (str, bytes, Mapping)) or not isinstance(sort_by, Sequence):
        raise TypeError("sort_by must be a sequence of column keys or None")
    names = tuple(sort_by)
    if not names:
        raise ValueError("sort_by must name at least one column, or be None")
    for name in names:
        if not isinstance(name, str):
            raise TypeError(f"sort_by entries must be str, not {type(name).__name__}")
        if name not in keys:
            raise ValueError(f"sort_by names unknown column {name!r}")
    return names


def render_table(
    records: Iterable[Mapping[str, object]],
    columns: Sequence[Column],
    *,
    style: TableStyle = TableStyle.MARKDOWN,
    sort_by: Sequence[str] | None = None,
) -> str:
    """Render ``records`` as a table of ``columns`` in the given ``style``.

    Returns the table without a trailing newline.  With no records only the
    header (and the rule, for Markdown) is rendered.

    Raises:
        TypeError: for a wrong argument type, record, key or cell value.
        ValueError: for empty or duplicate columns, unknown sort keys, a
            missing record key, a non-finite float or an oversized integer.
    """
    if not isinstance(style, TableStyle):
        raise TypeError(f"style must be a TableStyle, not {type(style).__name__}")
    cols = _validate_columns(columns)
    keys = tuple(col.key for col in cols)
    order = _validate_sort(sort_by, set(keys))
    if isinstance(records, (str, bytes, Mapping)) or not isinstance(records, Iterable):
        raise TypeError("records must be an iterable of mappings")

    rows: list[tuple[str, ...]] = []
    for index, record in enumerate(records):
        where = f"record {index}"
        if not isinstance(record, Mapping):
            raise TypeError(f"{where} must be a mapping, not {type(record).__name__}")
        for field in record:
            if not isinstance(field, str):
                raise TypeError(f"{where}: field names must be str")
        values: list[str] = []
        for col in cols:
            if col.key not in record:
                raise ValueError(f"{where} is missing column {col.key!r}")
            values.append(_format_value(record[col.key], f"{where}.{col.key}"))
        # Validate the remaining fields too, so a bad value fails loudly.
        for field, value in record.items():
            if field not in keys:
                _format_value(value, f"{where}.{field}")
        rows.append(tuple(values))

    if order is not None:
        positions = [keys.index(name) for name in order]
        rows.sort(key=lambda row: tuple(row[p] for p in positions))

    headers = [col.header or col.key for col in cols]
    head_cells = [
        _fit(_escape_units(text, style), col.max_width)
        for text, col in zip(headers, cols, strict=True)
    ]
    body_cells = [
        [
            _fit(_escape_units(text, style), col.max_width)
            for text, col in zip(row, cols, strict=True)
        ]
        for row in rows
    ]
    widths = [
        max(MIN_WIDTH, len(head_cells[i]), *(len(r[i]) for r in body_cells))
        for i in range(len(cols))
    ]

    def line(cells: Sequence[str]) -> str:
        padded = [_pad(c, w, col.align) for c, w, col in zip(cells, widths, cols, strict=True)]
        return "| " + " | ".join(padded) + " |"

    if style is TableStyle.ASCII:
        border = "+" + "+".join("-" * (w + 2) for w in widths) + "+"
        out = [border, line(head_cells), border]
        out.extend(line(r) for r in body_cells)
        out.append(border)
    else:
        rule = "| " + " | ".join(
            _separator(w, col.align, style) for w, col in zip(widths, cols, strict=True)
        ) + " |"
        out = [line(head_cells), rule]
        out.extend(line(r) for r in body_cells)
    return "\n".join(out)
