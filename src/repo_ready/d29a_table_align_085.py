"""Deterministic ASCII and Markdown tables from structured records.

``format_table`` renders a sequence of mappings as a table whose columns are
padded to a common width and aligned left, right or centered.  Two styles are
supported:

* ``"markdown"`` -- a pipe table with an alignment row such as ``:---:``;
  ``\\`` and ``|`` inside cells are escaped so they cannot break the layout;
* ``"ascii"`` -- a box table bordered with ``+``, ``-`` and ``|``.

Each column may cap its rendered width with ``max_width``; longer cells are
truncated with ``...`` (or cut without dots when the cap is 3 or less).
Records keep their input order unless ``sort_by`` names columns to sort by;
the sort is stable and orders ``None`` < ``bool`` < numbers < strings, so
mixed-type columns never raise.

Every argument and every record is validated before any rendering happens:
records must be mappings whose keys are exactly the column keys, cell values
must be ``None``, ``bool``, ``int``, finite ``float`` or ``str``, and text may
not contain control characters other than tab, carriage return and newline.
Only the standard library is used.
"""

from __future__ import annotations

import enum
import math
import unicodedata
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Union

__all__ = [
    "Align",
    "CellValue",
    "Column",
    "ELLIPSIS",
    "MARKDOWN",
    "ASCII",
    "escape_markdown",
    "format_table",
    "truncate_text",
]

CellValue = Union[None, bool, int, float, str]

ELLIPSIS = "..."
MARKDOWN = "markdown"
ASCII = "ascii"
_STYLES = (MARKDOWN, ASCII)
_MIN_MARKDOWN_WIDTH = 3  # shortest possible markdown alignment marker: ``---``
_KEEP_TEXT_CHARS = "\t\r\n"


class Align(enum.Enum):
    """Horizontal alignment of a column."""

    LEFT = "left"
    RIGHT = "right"
    CENTER = "center"


def _check_text(value: object, name: str) -> str:
    if type(value) is not str:
        raise TypeError(f"{name} must be a str, got {type(value).__name__}")
    for ch in value:
        if ch in _KEEP_TEXT_CHARS:
            continue
        if unicodedata.category(ch) == "Cc":
            raise ValueError(f"{name} contains a control character: {ord(ch):#04x}")
    return value


def _check_max_width(value: object) -> int | None:
    if value is None:
        return None
    if type(value) is not int:
        raise TypeError(f"max_width must be an int or None, got {type(value).__name__}")
    if value < 1:
        raise ValueError(f"max_width must be at least 1, got {value}")
    return value


@dataclass(frozen=True)
class Column:
    """One table column: record ``key``, header ``title``, alignment and width cap."""

    key: str
    title: str
    align: Align = Align.LEFT
    max_width: int | None = None

    def __post_init__(self) -> None:
        if type(self.key) is not str:
            raise TypeError(f"Column.key must be a str, got {type(self.key).__name__}")
        if not self.key:
            raise ValueError("Column.key must not be empty")
        _check_text(self.key, "Column.key")
        _check_text(self.title, "Column.title")
        if not isinstance(self.align, Align):
            raise TypeError(f"Column.align must be an Align, got {type(self.align).__name__}")
        _check_max_width(self.max_width)


def escape_markdown(text: str) -> str:
    """Escape backslashes and pipes so ``text`` fits in one Markdown table cell."""
    _check_text(text, "text")
    return "".join(_escape_unit(ch, MARKDOWN) for ch in text)


def _escape_unit(ch: str, style: str) -> str:
    if style == MARKDOWN:
        if ch == "\\":
            return "\\\\"
        if ch == "|":
            return "\\|"
    if ch in _KEEP_TEXT_CHARS:
        return " "
    return ch


def _units(text: str, style: str) -> list[str]:
    return [_escape_unit(ch, style) for ch in text]


def _cut(units: list[str], width: int) -> str:
    """Return the longest prefix of ``units`` whose rendered length fits ``width``."""
    if width <= 0:
        return ""
    total = sum(len(u) for u in units)
    if total <= width:
        return "".join(units)
    if width <= len(ELLIPSIS):
        budget = width
        suffix = ""
    else:
        budget = width - len(ELLIPSIS)
        suffix = ELLIPSIS
    kept: list[str] = []
    used = 0
    for unit in units:
        if used + len(unit) > budget:
            break
        kept.append(unit)
        used += len(unit)
    return "".join(kept) + suffix


def truncate_text(text: str, width: int) -> str:
    """Cut ``text`` to at most ``width`` characters, marking a cut with ``...``.

    Width 3 or less cuts without the ellipsis.  Text that already fits is
    returned unchanged.
    """
    _check_text(text, "text")
    if type(width) is not int:
        raise TypeError(f"width must be an int, got {type(width).__name__}")
    if width < 1:
        raise ValueError(f"width must be at least 1, got {width}")
    return _cut(list(text), width)


def _format_value(value: object, name: str) -> str:
    """Return the plain text for one cell value, validating its type."""
    if value is None:
        return ""
    if type(value) is bool:
        return "true" if value else "false"
    if type(value) is int:
        return str(value)
    if type(value) is float:
        if not math.isfinite(value):
            raise ValueError(f"{name} must be a finite float")
        return repr(value)
    if type(value) is str:
        return _check_text(value, name)
    raise TypeError(f"{name} has unsupported type {type(value).__name__}")


def _sort_key(value: object) -> tuple[int, Any]:
    """Total order over cell values: None < bool < numbers < strings."""
    if value is None:
        return (0, 0)
    if type(value) is bool:
        return (1, int(value))
    if type(value) in (int, float):
        return (2, value)
    return (3, value)


def _validate_columns(columns: object) -> tuple[Column, ...]:
    if isinstance(columns, (str, bytes)) or not isinstance(columns, Sequence):
        raise TypeError("columns must be a sequence of Column")
    if len(columns) == 0:
        raise ValueError("columns must not be empty")
    seen: set[str] = set()
    for column in columns:
        if type(column) is not Column:
            raise TypeError(f"columns must contain Column objects, got {type(column).__name__}")
        if column.key in seen:
            raise ValueError(f"duplicate column key: {column.key!r}")
        seen.add(column.key)
    return tuple(columns)


def _validate_sort_by(sort_by: object, keys: set[str]) -> tuple[str, ...]:
    if not isinstance(sort_by, (tuple, list)):
        raise TypeError("sort_by must be a tuple or list of column keys")
    names: list[str] = []
    for name in sort_by:
        if type(name) is not str:
            raise TypeError(f"sort_by entries must be str, got {type(name).__name__}")
        if name not in keys:
            raise ValueError(f"sort_by names an unknown column: {name!r}")
        if name in names:
            raise ValueError(f"sort_by repeats column: {name!r}")
        names.append(name)
    return tuple(names)


def _validate_records(
    records: object, keys: set[str]
) -> list[tuple[dict[str, object], dict[str, str]]]:
    """Validate every record; return (typed values, cell texts) per record."""
    if isinstance(records, (str, bytes, Mapping)) or not isinstance(records, Sequence):
        raise TypeError("records must be a sequence of mappings")
    rows: list[tuple[dict[str, object], dict[str, str]]] = []
    for index, record in enumerate(records):
        if not isinstance(record, Mapping):
            raise TypeError(f"record {index} must be a mapping, got {type(record).__name__}")
        for key in record:
            if type(key) is not str:
                raise TypeError(f"record {index} has a non-str key: {key!r}")
            if key not in keys:
                raise ValueError(f"record {index} has an unknown key: {key!r}")
        missing = [key for key in sorted(keys) if key not in record]
        if missing:
            raise ValueError(f"record {index} is missing keys: {missing}")
        typed = {key: record[key] for key in keys}
        texts = {
            key: _format_value(typed[key], f"record {index} field {key!r}") for key in keys
        }
        rows.append((typed, texts))
    return rows


def _render_cell(text: str, style: str, width: int | None) -> str:
    units = _units(text, style)
    if width is None:
        return "".join(units)
    return _cut(units, width)


def _pad(text: str, width: int, align: Align) -> str:
    gap = width - len(text)
    if align is Align.RIGHT:
        return " " * gap + text
    if align is Align.CENTER:
        left = gap // 2
        return " " * left + text + " " * (gap - left)
    return text + " " * gap


def _separator(align: Align, width: int) -> str:
    if align is Align.CENTER:
        return ":" + "-" * (width - 2) + ":"
    if align is Align.RIGHT:
        return "-" * (width - 1) + ":"
    if align is Align.LEFT:
        return ":" + "-" * (width - 1)
    return "-" * width


def format_table(
    records: Sequence[Mapping[str, object]],
    columns: Sequence[Column],
    *,
    style: str = MARKDOWN,
    sort_by: tuple[str, ...] | list[str] = (),
) -> str:
    """Render ``records`` as a table with one column per entry of ``columns``.

    ``records`` must be a sequence of mappings whose keys are exactly the
    column keys.  ``style`` is ``"markdown"`` or ``"ascii"``.  ``sort_by``
    lists column keys to order the rows by (stable).  Returns the table text
    without a trailing newline.
    """
    cols = _validate_columns(columns)
    keys = {column.key for column in cols}
    if type(style) is not str:
        raise TypeError(f"style must be a str, got {type(style).__name__}")
    if style not in _STYLES:
        raise ValueError(f"style must be one of {_STYLES}, got {style!r}")
    order = _validate_sort_by(sort_by, keys)
    rows = _validate_records(records, keys)
    if order:
        # Sort on the typed values so numbers order numerically, not as text.
        rows.sort(key=lambda pair: tuple(_sort_key(pair[0][name]) for name in order))
    rendered_headers = [_render_cell(c.title, style, c.max_width) for c in cols]
    body = [
        [_render_cell(texts[c.key], style, c.max_width) for c in cols] for _, texts in rows
    ]

    widths = []
    for i, column in enumerate(cols):
        floor = _MIN_MARKDOWN_WIDTH if style == MARKDOWN else 1
        width = max([floor, len(rendered_headers[i])] + [len(r[i]) for r in body])
        widths.append(width)

    if style == MARKDOWN:
        return _markdown_lines(cols, rendered_headers, body, widths)
    return _ascii_lines(cols, rendered_headers, body, widths)


def _markdown_lines(
    cols: tuple[Column, ...],
    headers: list[str],
    body: list[list[str]],
    widths: list[int],
) -> str:
    def line(cells: list[str]) -> str:
        parts = [_pad(cell, widths[i], cols[i].align) for i, cell in enumerate(cells)]
        return "| " + " | ".join(parts) + " |"

    sep = "| " + " | ".join(_separator(c.align, widths[i]) for i, c in enumerate(cols)) + " |"
    lines = [line(headers), sep] + [line(r) for r in body]
    return "\n".join(lines)


def _ascii_lines(
    cols: tuple[Column, ...],
    headers: list[str],
    body: list[list[str]],
    widths: list[int],
) -> str:
    border = "+" + "+".join("-" * (w + 2) for w in widths) + "+"

    def line(cells: list[str], aligns: list[Align]) -> str:
        parts = [" " + _pad(cell, widths[i], aligns[i]) + " " for i, cell in enumerate(cells)]
        return "|" + "|".join(parts) + "|"

    aligns = [c.align for c in cols]
    lines = [border, line(headers, aligns), border]
    lines += [line(r, aligns) for r in body]
    lines.append(border)
    return "\n".join(lines)
