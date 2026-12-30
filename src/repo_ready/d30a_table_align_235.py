"""Format structured records into deterministic ASCII or Markdown tables.

Pure standard library.  :func:`format_table` takes an iterable of mappings
and a sequence of :class:`Column` definitions and renders them as either a
GitHub-flavoured Markdown table (``style="markdown"``) or a boxed ASCII table
(``style="ascii"``).

- Cell values may be ``str``, ``int``, ``float`` (finite), ``bool`` or
  ``None``; a missing key or ``None`` renders as the ``missing`` placeholder.
- Control characters are escaped (``\\n``, ``\\r``, ``\\t``, ``\\xNN``) so every
  record stays on one line; Markdown output also escapes ``|`` as ``\\|``.
- A column with ``max_width`` truncates longer cells (and its header) with a
  trailing ``...``; escape sequences are never split, so the rendered width
  never exceeds ``max_width``.
- Rows keep their input order unless ``sort_by`` names columns to sort on;
  the sort is stable, numbers order before strings and empty values last.

Widths are measured in code points, so East Asian wide characters are not
accounted for.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass

__all__ = [
    "ALIGNMENTS",
    "ELLIPSIS",
    "STYLES",
    "Column",
    "format_table",
]

ALIGNMENTS = ("left", "right", "center")
STYLES = ("markdown", "ascii")
ELLIPSIS = "..."

_MARKDOWN_MIN_WIDTH = 3
_NAMED_ESCAPES = {"\n": "\\n", "\r": "\\r", "\t": "\\t"}

CellValue = str | int | float | bool | None


@dataclass(frozen=True)
class Column:
    """One table column: the record ``key`` it reads and how it is shown."""

    key: str
    header: str | None = None
    align: str = "left"
    max_width: int | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.key, str) or not self.key.strip():
            raise ValueError(f"column key must be a non-empty string, got {self.key!r}")
        if self.header is not None and not isinstance(self.header, str):
            raise TypeError(f"column header must be a string or None, got {self.header!r}")
        if self.align not in ALIGNMENTS:
            raise ValueError(f"column align must be one of {ALIGNMENTS}, got {self.align!r}")
        if self.max_width is not None:
            if isinstance(self.max_width, bool) or not isinstance(self.max_width, int):
                raise TypeError(f"column max_width must be an int or None, got {self.max_width!r}")
            if self.max_width < 1:
                raise ValueError(f"column max_width must be at least 1, got {self.max_width}")

    @property
    def title(self) -> str:
        """The header text, defaulting to the key."""
        return self.key if self.header is None else self.header


def format_table(
    records: Iterable[Mapping[str, CellValue]],
    columns: Sequence[Column | str],
    *,
    style: str = "markdown",
    sort_by: Sequence[str] = (),
    missing: str = "",
) -> str:
    """Render ``records`` as a table with one line per record.

    ``columns`` may mix :class:`Column` objects and plain keys.  Raises
    :class:`TypeError` for values of the wrong type and :class:`ValueError`
    for invalid options, duplicate columns or unknown ``sort_by`` keys.
    """
    if style not in STYLES:
        raise ValueError(f"style must be one of {STYLES}, got {style!r}")
    if not isinstance(missing, str):
        raise TypeError(f"missing must be a string, got {missing!r}")
    cols = _normalize_columns(columns)
    sort_keys = _validate_sort_by(sort_by, cols)
    rows = _validate_records(records)
    if sort_keys:
        rows.sort(key=lambda row: tuple(_sort_key(row.get(key)) for key in sort_keys))

    header = [_fit(col.title, col, style) for col in cols]
    body = [[_fit(_cell_text(row.get(col.key), missing), col, style) for col in cols] for row in rows]
    minimum = _MARKDOWN_MIN_WIDTH if style == "markdown" else 1
    widths = [
        max([minimum, len(header[i])] + [len(line[i]) for line in body])
        for i in range(len(cols))
    ]

    if style == "markdown":
        lines = [_row(header, cols, widths), _markdown_rule(cols, widths)]
        lines.extend(_row(line, cols, widths) for line in body)
    else:
        border = "+" + "+".join("-" * (width + 2) for width in widths) + "+"
        lines = [border, _row(header, cols, widths), border]
        lines.extend(_row(line, cols, widths) for line in body)
        if body:
            lines.append(border)
    return "\n".join(lines) + "\n"


def _normalize_columns(columns: Sequence[Column | str]) -> list[Column]:
    if isinstance(columns, (str, bytes)) or not isinstance(columns, Sequence):
        raise TypeError("columns must be a sequence of Column objects or keys")
    if not columns:
        raise ValueError("at least one column is required")
    cols: list[Column] = []
    seen: set[str] = set()
    for item in columns:
        if isinstance(item, str):
            item = Column(item)
        elif not isinstance(item, Column):
            raise TypeError(f"column must be a Column or a key string, got {item!r}")
        if item.key in seen:
            raise ValueError(f"duplicate column key {item.key!r}")
        seen.add(item.key)
        cols.append(item)
    return cols


def _validate_sort_by(sort_by: Sequence[str], cols: list[Column]) -> list[str]:
    if isinstance(sort_by, (str, bytes)) or not isinstance(sort_by, Sequence):
        raise TypeError("sort_by must be a sequence of column keys")
    known = {col.key for col in cols}
    keys: list[str] = []
    for key in sort_by:
        if not isinstance(key, str) or key not in known:
            raise ValueError(f"sort_by key {key!r} is not a table column")
        if key in keys:
            raise ValueError(f"duplicate sort_by key {key!r}")
        keys.append(key)
    return keys


def _validate_records(records: Iterable[Mapping[str, CellValue]]) -> list[Mapping[str, CellValue]]:
    if isinstance(records, (str, bytes, Mapping)) or not isinstance(records, Iterable):
        raise TypeError("records must be an iterable of mappings")
    rows: list[Mapping[str, CellValue]] = []
    for index, record in enumerate(records):
        if not isinstance(record, Mapping):
            raise TypeError(f"record {index} must be a mapping, got {type(record).__name__}")
        for key, value in record.items():
            if not isinstance(key, str):
                raise TypeError(f"record {index} has non-string key {key!r}")
            if value is not None and not isinstance(value, (str, int, float)):
                raise TypeError(
                    f"record {index} field {key!r} has unsupported type {type(value).__name__}"
                )
            if isinstance(value, float) and not math.isfinite(value):
                raise ValueError(f"record {index} field {key!r} is not finite: {value!r}")
        rows.append(record)
    return rows


def _cell_text(value: CellValue, missing: str) -> str:
    if value is None:
        return missing
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float):
        return repr(value)
    return str(value)


def _sort_key(value: CellValue) -> tuple[int, float | str]:
    if value is None or value == "":
        return (2, "")
    if isinstance(value, str):
        return (1, value)
    return (0, value)


def _escape_units(text: str, style: str) -> list[str]:
    """Split ``text`` into rendered units, one per source character."""
    units: list[str] = []
    for char in text:
        if char in _NAMED_ESCAPES:
            units.append(_NAMED_ESCAPES[char])
        elif ord(char) < 0x20 or ord(char) == 0x7F:
            units.append(f"\\x{ord(char):02x}")
        elif style == "markdown" and char == "|":
            units.append("\\|")
        else:
            units.append(char)
    return units


def _fit(text: str, col: Column, style: str) -> str:
    units = _escape_units(text, style)
    limit = col.max_width
    if limit is None or sum(len(unit) for unit in units) <= limit:
        return "".join(units)
    suffix = ELLIPSIS if limit > len(ELLIPSIS) else ""
    budget = limit - len(suffix)
    kept: list[str] = []
    for unit in units:
        if len(unit) > budget:
            break
        kept.append(unit)
        budget -= len(unit)
    return "".join(kept) + suffix


def _pad(text: str, width: int, align: str) -> str:
    if align == "right":
        return text.rjust(width)
    if align == "center":
        return text.center(width)
    return text.ljust(width)


def _row(cells: list[str], cols: list[Column], widths: list[int]) -> str:
    padded = (_pad(cell, width, col.align) for cell, col, width in zip(cells, cols, widths))
    return "| " + " | ".join(padded) + " |"


def _markdown_rule(cols: list[Column], widths: list[int]) -> str:
    parts = []
    for col, width in zip(cols, widths):
        if col.align == "left":
            parts.append(":" + "-" * (width - 1))
        elif col.align == "right":
            parts.append("-" * (width - 1) + ":")
        else:
            parts.append(":" + "-" * (width - 2) + ":")
    return "| " + " | ".join(parts) + " |"
