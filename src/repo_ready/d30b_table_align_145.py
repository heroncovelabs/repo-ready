"""Deterministic ASCII and Markdown table rendering (variant d30b-145).

``render_table`` turns a sequence of mapping records into a fixed-width table.
Each :class:`Column` selects a record key, a header, an alignment, and an
optional maximum cell width.  Cell text is normalised before layout:

* ``None`` renders as an empty cell; ``bool`` as ``True``/``False``; ``int`` and
  finite ``float`` values with ``str``/``repr``-style formatting.
* Line breaks and other control characters become spaces.
* Markdown output escapes backslash and pipe characters.
* ASCII output replaces non-ASCII characters with ``?``.
* Text longer than ``max_width`` is cut and ends in ``...`` (or is cut without
  an ellipsis when ``max_width`` is 3 or less).

Rows may be sorted by one column's formatted value using a stable sort, so
identical input always yields byte-identical output.  Only the standard library
is used.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

__all__ = [
    "ALIGNMENTS",
    "ELLIPSIS",
    "FORMATS",
    "Column",
    "format_cell",
    "render_table",
]

ALIGNMENTS: tuple[str, ...] = ("left", "right", "center")
FORMATS: tuple[str, ...] = ("ascii", "markdown")
ELLIPSIS = "..."

_NONE_TYPE = type(None)
_MIN_WIDTH = 1
_MD_MIN_SEPARATOR = 3


@dataclass(frozen=True)
class Column:
    """One output column.

    ``key`` names the record key whose value fills the column, ``header`` is
    the heading text, ``align`` is one of :data:`ALIGNMENTS`, and ``max_width``
    (``None`` or an int of at least 1) caps the cell width.
    """

    key: str
    header: str
    align: Literal["left", "right", "center"] = "left"
    max_width: int | None = None

    def __post_init__(self) -> None:
        if type(self.key) is not str:
            raise TypeError("Column.key must be a str")
        if not self.key:
            raise ValueError("Column.key must not be empty")
        if type(self.header) is not str:
            raise TypeError("Column.header must be a str")
        if type(self.align) is not str:
            raise TypeError("Column.align must be a str")
        if self.align not in ALIGNMENTS:
            raise ValueError(f"Column.align must be one of {ALIGNMENTS}")
        if self.max_width is not None:
            if type(self.max_width) is not int:
                raise TypeError("Column.max_width must be an int or None")
            if self.max_width < _MIN_WIDTH:
                raise ValueError("Column.max_width must be at least 1")


def format_cell(value: Any) -> str:
    """Return the plain (unescaped) text for one record value.

    Accepts ``None``, ``bool``, ``int``, finite ``float`` and ``str``; any other
    type raises ``TypeError``, and non-finite floats or unprintable integers
    raise ``ValueError``.
    """
    if value is None:
        return ""
    if isinstance(value, bool):
        return "True" if value else "False"
    if isinstance(value, str):
        return value
    if isinstance(value, int):
        try:
            return str(value)
        except ValueError as exc:  # integer exceeds the int-to-str digit limit
            raise ValueError("integer value cannot be formatted") from exc
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("non-finite float values cannot be rendered")
        return repr(value)
    raise TypeError(f"unsupported cell value type: {type(value).__name__}")


def _units(text: str, fmt: str) -> list[str]:
    """Split text into display units: one character, or an escape pair.

    Control characters become spaces, ASCII output replaces non-ASCII with
    ``?``, and Markdown output escapes backslash and pipe as two-character
    units so that truncation never splits an escape sequence.
    """
    units: list[str] = []
    for ch in text:
        code = ord(ch)
        if code < 32 or code == 127:
            units.append(" ")
        elif fmt == "ascii" and code > 126:
            units.append("?")
        elif fmt == "markdown" and ch in ("\\", "|"):
            units.append("\\" + ch)
        else:
            units.append(ch)
    return units


def _fit(text: str, fmt: str, max_width: int | None) -> str:
    """Normalise ``text`` for ``fmt`` and cut it to ``max_width`` cells."""
    units = _units(text, fmt)
    total = sum(len(unit) for unit in units)
    if max_width is None or total <= max_width:
        return "".join(units)
    budget = max_width if max_width <= len(ELLIPSIS) else max_width - len(ELLIPSIS)
    kept: list[str] = []
    used = 0
    for unit in units:
        if used + len(unit) > budget:
            break
        kept.append(unit)
        used += len(unit)
    if max_width > len(ELLIPSIS):
        kept.append(ELLIPSIS)
    return "".join(kept)


def _pad(text: str, width: int, align: str) -> str:
    if align == "right":
        return text.rjust(width)
    if align == "center":
        return text.center(width)
    return text.ljust(width)


def _validate_columns(columns: Any) -> tuple[Column, ...]:
    if isinstance(columns, (str, bytes, bytearray)) or not isinstance(columns, Sequence):
        raise TypeError("columns must be a sequence of Column objects")
    cols = tuple(columns)
    if not cols:
        raise ValueError("at least one column is required")
    seen: set[str] = set()
    for col in cols:
        if not isinstance(col, Column):
            raise TypeError("columns must contain only Column objects")
        if col.key in seen:
            raise ValueError(f"duplicate column key: {col.key!r}")
        seen.add(col.key)
    return cols


def _validate_records(records: Any) -> list[Mapping[str, Any]]:
    if isinstance(records, (str, bytes, bytearray)) or not isinstance(records, Iterable):
        raise TypeError("records must be an iterable of mappings")
    rows: list[Mapping[str, Any]] = []
    for record in records:
        if not isinstance(record, Mapping):
            raise TypeError("each record must be a mapping")
        rows.append(record)
    return rows


def render_table(
    records: Iterable[Mapping[str, Any]],
    columns: Sequence[Column],
    *,
    fmt: Literal["ascii", "markdown"] = "ascii",
    sort_by: str | None = None,
) -> str:
    """Render ``records`` as a table with the given ``columns``.

    ``fmt`` selects ``"ascii"`` (bordered grid) or ``"markdown"`` (GFM pipe
    table).  ``sort_by``, when given, must name one of the column keys; rows are
    stably sorted by that column's formatted text.  Each record must contain
    every column key; extra keys are ignored.  Lines are joined with ``"\\n"``
    and the result has no trailing newline.

    Raises ``TypeError`` for wrong argument or value types, and ``ValueError``
    for empty or duplicate columns, unknown formats or sort keys, missing record
    keys, and non-finite floats.
    """
    cols = _validate_columns(columns)
    rows = _validate_records(records)
    if type(fmt) is not str:
        raise TypeError("fmt must be a str")
    if fmt not in FORMATS:
        raise ValueError(f"fmt must be one of {FORMATS}")
    if sort_by is not None:
        if type(sort_by) is not str:
            raise TypeError("sort_by must be a str or None")
        if sort_by not in {c.key for c in cols}:
            raise ValueError(f"sort_by must name a column key: {sort_by!r}")

    # Format every cell first so that malformed input fails before layout.
    # Every key and value of every record is checked, even keys no column uses.
    formatted: list[dict[str, str]] = []
    for record in rows:
        cells: dict[str, str] = {}
        for key, value in record.items():
            if type(key) is not str:
                raise TypeError("record keys must be str")
            cells[key] = format_cell(value)
        values: dict[str, str] = {}
        for col in cols:
            if col.key not in cells:
                raise ValueError(f"record is missing key {col.key!r}")
            values[col.key] = cells[col.key]
        formatted.append(values)

    if sort_by is not None:
        formatted.sort(key=lambda values: values[sort_by])

    headers = [_fit(col.header, fmt, col.max_width) for col in cols]
    body: list[list[str]] = [
        [_fit(values[col.key], fmt, col.max_width) for col in cols]
        for values in formatted
    ]

    widths = []
    for idx, col in enumerate(cols):
        width = max([len(headers[idx])] + [len(row[idx]) for row in body])
        widths.append(max(width, _MIN_WIDTH))

    if fmt == "markdown":
        return _render_markdown(cols, headers, body, widths)
    return _render_ascii(cols, headers, body, widths)


def _render_markdown(
    cols: tuple[Column, ...],
    headers: list[str],
    body: list[list[str]],
    widths: list[int],
) -> str:
    def line(cells: list[str]) -> str:
        padded = [
            _pad(cell, widths[i], cols[i].align) for i, cell in enumerate(cells)
        ]
        return "| " + " | ".join(padded) + " |"

    separators = []
    for i, col in enumerate(cols):
        width = max(widths[i], _MD_MIN_SEPARATOR)
        if col.align == "left":
            sep = ":" + "-" * (width - 1)
        elif col.align == "right":
            sep = "-" * (width - 1) + ":"
        else:
            sep = ":" + "-" * (width - 2) + ":"
        separators.append(sep)

    lines = [line(headers), "| " + " | ".join(separators) + " |"]
    lines.extend(line(row) for row in body)
    return "\n".join(lines)


def _render_ascii(
    cols: tuple[Column, ...],
    headers: list[str],
    body: list[list[str]],
    widths: list[int],
) -> str:
    border = "+" + "+".join("-" * (w + 2) for w in widths) + "+"

    def line(cells: list[str]) -> str:
        padded = [
            " " + _pad(cell, widths[i], cols[i].align) + " "
            for i, cell in enumerate(cells)
        ]
        return "|" + "|".join(padded) + "|"

    lines = [border, line(headers), border]
    lines.extend(line(row) for row in body)
    lines.append(border)
    return "\n".join(lines)
