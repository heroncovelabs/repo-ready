"""Deterministic ASCII and Markdown tables from structured records (d30b-125).

``render_table`` takes a list of records (mappings from column key to cell
value) and a list of :class:`ColumnSpec` describing the columns, and returns
a table as one string.  Two styles are supported:

- ``"ascii"``: ``+---+`` borders, every cell padded to its column width.
  Non-ASCII characters are replaced with ``?`` so the output is pure ASCII,
  and ``|`` is written as ``\\|`` so it cannot be mistaken for a column edge.
- ``"markdown"``: a GitHub-flavoured pipe table with an alignment row
  (``:---``, ``---:``, ``:---:``).  ``\\`` and ``|`` in cells are escaped.

Cell processing, in order:

1. ``None`` renders as an empty cell, ``True``/``False`` as ``true``/``false``,
   ints as decimal, and finite floats as ``repr``.  Other types are rejected.
2. Control characters (code points below 32 and DEL) become spaces, so every
   cell stays on one line.
3. In ``"ascii"`` style, non-ASCII characters become ``?``.
4. If the column has ``max_width``, the text is truncated to at most that many
   characters, ending in ``...`` when there is room for it.  The limit counts
   source characters, before Markdown escaping.
5. In ``"markdown"`` style, ``\\`` and ``|`` are escaped; in ``"ascii"``
   style, ``|`` is escaped.

Column width is the widest rendered cell or header (at least 1, or 3 for
Markdown).  Rows keep input order unless ``sort_by`` names a column; then rows
are stably sorted by that column's rendered text, so identical input always
yields identical output.  The result has no trailing newline.

Invalid arguments raise ``TypeError`` when the type is wrong and ``ValueError``
when the value is wrong for the documented rules.  Only the standard library
is used.
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Literal

__all__ = [
    "ALIGNMENTS",
    "ELLIPSIS",
    "STYLES",
    "CellValue",
    "ColumnSpec",
    "escape_markdown_cell",
    "render_table",
]

Alignment = Literal["left", "right", "center"]
Style = Literal["ascii", "markdown"]
CellValue = None | bool | int | float | str

ALIGNMENTS: tuple[str, ...] = ("left", "right", "center")
STYLES: tuple[str, ...] = ("ascii", "markdown")
ELLIPSIS = "..."

_MIN_MARKDOWN_WIDTH = 3
_CONTROL_RE = re.compile(r"[\x00-\x1f\x7f]")
_NON_ASCII_RE = re.compile(r"[^\x00-\x7f]")
_PIPE_RE = re.compile(r"\|")


@dataclass(frozen=True)
class ColumnSpec:
    """One table column.

    ``key`` names the field in each record, ``header`` is the heading text,
    ``align`` is one of :data:`ALIGNMENTS`, and ``max_width`` (if not ``None``)
    is the maximum number of source characters a cell may show.
    """

    key: str
    header: str
    align: Alignment = "left"
    max_width: int | None = None

    def __post_init__(self) -> None:
        _check_text(self.key, "ColumnSpec.key")
        if self.key == "":
            raise ValueError("ColumnSpec.key must not be empty")
        _check_text(self.header, "ColumnSpec.header")
        if not isinstance(self.align, str):
            raise TypeError("ColumnSpec.align must be a str")
        if self.align not in ALIGNMENTS:
            raise ValueError(f"ColumnSpec.align must be one of {ALIGNMENTS}, got {self.align!r}")
        if self.max_width is not None:
            if not isinstance(self.max_width, int) or isinstance(self.max_width, bool):
                raise TypeError("ColumnSpec.max_width must be an int or None")
            if self.max_width < 1:
                raise ValueError("ColumnSpec.max_width must be at least 1")


def escape_markdown_cell(text: str) -> str:
    """Escape ``\\`` and ``|`` so ``text`` can sit inside a Markdown table cell."""
    _check_text(text, "text")
    return text.replace("\\", "\\\\").replace("|", "\\|")


def render_table(
    records: list[Mapping[str, CellValue]] | tuple[Mapping[str, CellValue], ...],
    columns: list[ColumnSpec] | tuple[ColumnSpec, ...],
    *,
    style: Style = "ascii",
    sort_by: str | None = None,
) -> str:
    """Render ``records`` as a table with one column per ``columns`` entry.

    Each record must have exactly the keys named by the columns: a missing or
    extra key raises ``ValueError``.  ``sort_by`` must be ``None`` or a column
    key.  Empty ``records`` give a header-only table.
    """
    if not isinstance(records, (list, tuple)):
        raise TypeError("records must be a list or tuple of mappings")
    if not isinstance(columns, (list, tuple)):
        raise TypeError("columns must be a list or tuple of ColumnSpec")
    if not isinstance(style, str):
        raise TypeError("style must be a str")
    if style not in STYLES:
        raise ValueError(f"style must be one of {STYLES}, got {style!r}")
    if sort_by is not None:
        _check_text(sort_by, "sort_by")
    if len(columns) == 0:
        raise ValueError("at least one column is required")

    keys: list[str] = []
    for column in columns:
        if not isinstance(column, ColumnSpec):
            raise TypeError("columns must contain only ColumnSpec instances")
        if column.key in keys:
            raise ValueError(f"duplicate column key: {column.key!r}")
        keys.append(column.key)
    if sort_by is not None and sort_by not in keys:
        raise ValueError(f"sort_by {sort_by!r} is not a column key")

    key_set = set(keys)
    rows: list[list[str]] = []
    for index, record in enumerate(records):
        if not isinstance(record, Mapping):
            raise TypeError(f"record {index} must be a mapping")
        for field in record:
            if not isinstance(field, str):
                raise TypeError(f"record {index} has a non-str key: {field!r}")
        missing = [key for key in keys if key not in record]
        if missing:
            raise ValueError(f"record {index} is missing keys: {missing}")
        extra = sorted(field for field in record if field not in key_set)
        if extra:
            raise ValueError(f"record {index} has unknown keys: {extra}")
        rows.append([_normalize(record[column.key]) for column in columns])

    if sort_by is not None:
        position = keys.index(sort_by)
        rows.sort(key=lambda row: row[position])

    headers = [_normalize_text(column.header) for column in columns]
    if style == "ascii":
        headers = [_NON_ASCII_RE.sub("?", cell) for cell in headers]
        rows = [[_NON_ASCII_RE.sub("?", cell) for cell in row] for row in rows]
    display_rows = [
        [_truncate(cell, column.max_width) for cell, column in zip(row, columns)]
        for row in rows
    ]
    if style == "markdown":
        display_rows = [[escape_markdown_cell(cell) for cell in row] for row in display_rows]
        headers = [escape_markdown_cell(cell) for cell in headers]
    else:
        display_rows = [[_PIPE_RE.sub(r"\\|", cell) for cell in row] for row in display_rows]
        headers = [_PIPE_RE.sub(r"\\|", cell) for cell in headers]

    min_width = _MIN_MARKDOWN_WIDTH if style == "markdown" else 1
    widths = []
    for position, column in enumerate(columns):
        width = max([len(headers[position])] + [len(row[position]) for row in display_rows])
        widths.append(max(width, min_width))

    if style == "ascii":
        return _render_ascii(headers, display_rows, columns, widths)
    return _render_markdown(headers, display_rows, columns, widths)


def _render_ascii(
    headers: list[str],
    rows: list[list[str]],
    columns: list[ColumnSpec],
    widths: list[int],
) -> str:
    border = "+" + "+".join("-" * (width + 2) for width in widths) + "+"
    lines = [border, _ascii_line(headers, columns, widths), border]
    lines.extend(_ascii_line(row, columns, widths) for row in rows)
    lines.append(border)
    return "\n".join(lines)


def _ascii_line(cells: list[str], columns: list[ColumnSpec], widths: list[int]) -> str:
    padded = [
        " " + _pad(cell, width, column.align) + " "
        for cell, width, column in zip(cells, widths, columns)
    ]
    return "|" + "|".join(padded) + "|"


def _render_markdown(
    headers: list[str],
    rows: list[list[str]],
    columns: list[ColumnSpec],
    widths: list[int],
) -> str:
    lines = [_ascii_line(headers, columns, widths)]
    lines.append(_markdown_separator(columns, widths))
    lines.extend(_ascii_line(row, columns, widths) for row in rows)
    return "\n".join(lines)


def _markdown_separator(columns: list[ColumnSpec], widths: list[int]) -> str:
    parts = []
    for column, width in zip(columns, widths):
        if column.align == "left":
            marker = ":" + "-" * (width + 1)
        elif column.align == "right":
            marker = "-" * (width + 1) + ":"
        else:
            marker = ":" + "-" * width + ":"
        parts.append(marker)
    return "|" + "|".join(parts) + "|"


def _pad(text: str, width: int, align: str) -> str:
    gap = width - len(text)
    if align == "right":
        return " " * gap + text
    if align == "center":
        left = gap // 2
        return " " * left + text + " " * (gap - left)
    return text + " " * gap


def _truncate(text: str, max_width: int | None) -> str:
    if max_width is None or len(text) <= max_width:
        return text
    if max_width <= len(ELLIPSIS):
        return text[:max_width]
    return text[: max_width - len(ELLIPSIS)] + ELLIPSIS


def _normalize(value: object) -> str:
    """Turn one record value into its sanitized text (before truncation)."""
    if value is None:
        text = ""
    elif isinstance(value, bool):
        text = "true" if value else "false"
    elif isinstance(value, int):
        try:
            text = str(value)
        except ValueError as exc:  # Python's int-to-str digit limit
            raise ValueError(f"integer cell is too large to render: {exc}") from exc
    elif isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"float cell must be finite, got {value!r}")
        text = repr(value)
    elif isinstance(value, str):
        text = value
    else:
        raise TypeError(f"unsupported cell type: {type(value).__name__}")
    return _normalize_text(text)


def _normalize_text(text: str) -> str:
    _check_text(text, "cell text")
    text = _CONTROL_RE.sub(" ", text)
    return text


def _check_text(value: object, name: str) -> None:
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a str")
    try:
        value.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise ValueError(f"{name} contains characters that cannot be encoded") from exc
