"""Render structured records as deterministic ASCII or Markdown tables.

Pure standard library (variant d30b-155, ``table_align``).

:func:`render_table` takes a sequence of :class:`Column` definitions and an
iterable of records (mappings from column key to scalar value) and returns a
single string:

- ``"ascii"``: a grid with ``+``, ``-`` and ``|`` borders; non-ASCII characters
  are replaced with ``?`` so the output is pure ASCII;
- ``"markdown"``: a GitHub-flavoured pipe table whose separator row encodes
  each column's alignment.

Cell values must be ``None`` (rendered empty), ``str``, ``int``, ``float``
(finite only) or ``bool``.  Anything else raises :class:`TypeError`; a
missing column key, a non-finite float or a malformed argument value raises
:class:`ValueError`.

Output is deterministic: rows keep their input order unless ``sort_by`` names
a column, in which case rows are stably sorted by that column's value (numbers
numerically, then strings, then booleans, then empty cells).  Line breaks in
cells are folded to spaces, and text longer than a column's ``max_width`` is
truncated with ``...`` (or cut hard when the width is 3 or less).
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

__all__ = [
    "ALIGNMENTS",
    "FORMATS",
    "Column",
    "escape_markdown_cell",
    "format_cell",
    "render_table",
    "truncate_text",
]

#: Supported column alignments.
ALIGNMENTS = ("left", "right", "center")

#: Supported output formats.
FORMATS = ("ascii", "markdown")

ELLIPSIS = "..."
MIN_COLUMN_WIDTH = 3
_LINE_BREAKS = ("\r\n", "\n", "\r")


@dataclass(frozen=True)
class Column:
    """One table column.

    ``key`` names the record field, ``header`` is the heading (defaults to
    ``key``), ``align`` is one of :data:`ALIGNMENTS` and ``max_width`` (a
    positive ``int`` or ``None``) caps the rendered width of cell text.
    """

    key: str
    header: str | None = None
    align: str = "left"
    max_width: int | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.key, str):
            raise TypeError(f"column key must be str, not {type(self.key).__name__}")
        if not self.key:
            raise ValueError("column key must not be empty")
        if self.header is None:
            object.__setattr__(self, "header", self.key)
        elif not isinstance(self.header, str):
            raise TypeError(
                f"column header must be str or None, not {type(self.header).__name__}"
            )
        if not isinstance(self.align, str):
            raise TypeError(f"column align must be str, not {type(self.align).__name__}")
        if self.align not in ALIGNMENTS:
            raise ValueError(f"column align must be one of {ALIGNMENTS}, got {self.align!r}")
        if self.max_width is not None:
            if isinstance(self.max_width, bool) or not isinstance(self.max_width, int):
                raise TypeError(
                    "column max_width must be int or None, "
                    f"not {type(self.max_width).__name__}"
                )
            if self.max_width < 1:
                raise ValueError(f"column max_width must be >= 1, got {self.max_width}")


def format_cell(value: object) -> str:
    """Return the text for one scalar cell value.

    ``None`` becomes ``""``; ``bool`` becomes ``"true"``/``"false"``; ``int``
    and ``str`` use their text form; finite ``float`` uses ``repr``.
    """
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"non-finite float cell value: {value!r}")
        return repr(value)
    if isinstance(value, str):
        return value
    raise TypeError(f"unsupported cell value type: {type(value).__name__}")


def truncate_text(text: str, width: int) -> str:
    """Return ``text`` cut to at most ``width`` characters.

    Text that already fits is returned unchanged.  Longer text keeps
    ``width - 3`` characters followed by ``...``; when ``width`` is 3 or less
    the text is cut hard with no ellipsis.
    """
    if not isinstance(text, str):
        raise TypeError(f"text must be str, not {type(text).__name__}")
    if isinstance(width, bool) or not isinstance(width, int):
        raise TypeError(f"width must be int, not {type(width).__name__}")
    if width < 1:
        raise ValueError(f"width must be >= 1, got {width}")
    if len(text) <= width:
        return text
    if width <= len(ELLIPSIS):
        return text[:width]
    return text[: width - len(ELLIPSIS)] + ELLIPSIS


def escape_markdown_cell(text: str) -> str:
    """Escape ``text`` for use inside a Markdown table cell.

    Backslashes and pipes are backslash-escaped and line breaks become spaces.
    """
    if not isinstance(text, str):
        raise TypeError(f"text must be str, not {type(text).__name__}")
    for lb in _LINE_BREAKS:
        text = text.replace(lb, " ")
    return text.replace("\\", "\\\\").replace("|", "\\|")


def _fold_line_breaks(text: str) -> str:
    for lb in _LINE_BREAKS:
        text = text.replace(lb, " ")
    return text


def _to_ascii(text: str) -> str:
    return "".join(ch if ord(ch) < 128 else "?" for ch in text)


def _validate_columns(columns: object) -> tuple[Column, ...]:
    if isinstance(columns, (str, bytes)) or not isinstance(columns, Sequence):
        raise TypeError("columns must be a sequence of Column")
    cols = tuple(columns)
    if not cols:
        raise ValueError("at least one column is required")
    seen: set[str] = set()
    for col in cols:
        if not isinstance(col, Column):
            raise TypeError(f"every column must be a Column, not {type(col).__name__}")
        if col.key in seen:
            raise ValueError(f"duplicate column key: {col.key!r}")
        seen.add(col.key)
    return cols


def _validate_record(record: object, index: int) -> Mapping[str, Any]:
    if not isinstance(record, Mapping):
        raise TypeError(f"record {index} must be a mapping, not {type(record).__name__}")
    for key, value in record.items():
        if not isinstance(key, str):
            raise TypeError(f"record {index} has a non-str key: {type(key).__name__}")
        try:
            format_cell(value)
        except TypeError as exc:
            raise TypeError(f"record {index} field {key!r}: {exc}") from None
        except ValueError as exc:
            raise ValueError(f"record {index} field {key!r}: {exc}") from None
    return record


def _sort_key(value: object) -> tuple[int, Any]:
    if value is None:
        return (3, "")
    if isinstance(value, bool):
        return (2, value)
    if isinstance(value, (int, float)):
        return (0, value)
    return (1, str(value))


def render_table(
    columns: Sequence[Column],
    records: Iterable[Mapping[str, object]],
    *,
    fmt: str = "markdown",
    sort_by: str | None = None,
) -> str:
    """Render ``records`` as a table with the given ``columns``.

    Every record must contain each column key.  ``fmt`` is one of
    :data:`FORMATS`.  ``sort_by`` optionally names a column whose value orders
    the rows (stable, so ties keep input order).  Returns the table text
    without a trailing newline.
    """
    cols = _validate_columns(columns)
    if not isinstance(fmt, str):
        raise TypeError(f"fmt must be str, not {type(fmt).__name__}")
    if fmt not in FORMATS:
        raise ValueError(f"fmt must be one of {FORMATS}, got {fmt!r}")
    if sort_by is not None:
        if not isinstance(sort_by, str):
            raise TypeError(f"sort_by must be str or None, not {type(sort_by).__name__}")
        if sort_by not in {c.key for c in cols}:
            raise ValueError(f"sort_by {sort_by!r} is not a column key")
    if isinstance(records, (str, bytes, Mapping)) or not isinstance(records, Iterable):
        raise TypeError("records must be an iterable of mappings")

    rows_in: list[Mapping[str, Any]] = []
    for index, record in enumerate(records):
        rows_in.append(_validate_record(record, index))

    for index, record in enumerate(rows_in):
        for col in cols:
            if col.key not in record:
                raise ValueError(f"record {index} is missing column {col.key!r}")

    if sort_by is not None:
        rows_in.sort(key=lambda r: _sort_key(r[sort_by]))

    grid: list[list[str]] = []
    for record in rows_in:
        row = []
        for col in cols:
            text = _fold_line_breaks(format_cell(record[col.key]))
            if col.max_width is not None:
                text = truncate_text(text, col.max_width)
            row.append(text)
        grid.append(row)

    headers = [_fold_line_breaks(str(c.header)) for c in cols]
    if fmt == "markdown":
        headers = [escape_markdown_cell(h) for h in headers]
        grid = [[escape_markdown_cell(cell) for cell in row] for row in grid]
    else:
        headers = [_to_ascii(h) for h in headers]
        grid = [[_to_ascii(cell) for cell in row] for row in grid]

    widths = [MIN_COLUMN_WIDTH] * len(cols)
    for line in [headers, *grid]:
        for i, cell in enumerate(line):
            widths[i] = max(widths[i], len(cell))

    if fmt == "markdown":
        return _render_markdown(cols, widths, headers, grid)
    return _render_ascii(cols, widths, headers, grid)


def _pad(text: str, width: int, align: str) -> str:
    gap = width - len(text)
    if align == "right":
        return " " * gap + text
    if align == "center":
        left = gap // 2
        return " " * left + text + " " * (gap - left)
    return text + " " * gap


def _render_markdown(
    cols: tuple[Column, ...],
    widths: list[int],
    headers: list[str],
    grid: list[list[str]],
) -> str:
    def line(cells: list[str]) -> str:
        return "| " + " | ".join(
            _pad(cell, widths[i], cols[i].align) for i, cell in enumerate(cells)
        ) + " |"

    separator = []
    for i, col in enumerate(cols):
        w = widths[i]
        if col.align == "right":
            separator.append("-" * (w - 1) + ":")
        elif col.align == "center":
            separator.append(":" + "-" * (w - 2) + ":")
        else:
            separator.append(":" + "-" * (w - 1))
    out = [line(headers), "| " + " | ".join(separator) + " |"]
    out.extend(line(row) for row in grid)
    return "\n".join(out)


def _render_ascii(
    cols: tuple[Column, ...],
    widths: list[int],
    headers: list[str],
    grid: list[list[str]],
) -> str:
    border = "+" + "+".join("-" * (w + 2) for w in widths) + "+"

    def line(cells: list[str]) -> str:
        return "|" + "|".join(
            " " + _pad(cell, widths[i], cols[i].align) + " " for i, cell in enumerate(cells)
        ) + "|"

    out = [border, line(headers), border]
    out.extend(line(row) for row in grid)
    out.append(border)
    return "\n".join(out)
