"""Format structured records into deterministic ASCII or Markdown tables.

Pure standard library (variant d30a-095).  :func:`render_table` takes records
as mappings and a sequence of :class:`Column` definitions and returns a
string.  Cells are formatted, escaped, truncated and aligned so that the same
input always produces byte-identical output.

- Cell values may be ``str``, ``int``, ``float`` (finite), ``bool``, or
  ``None`` (rendered as an empty cell).  Any other type raises ``TypeError``.
- Control characters are rendered as escapes (``\\n``, ``\\r``, ``\\t``,
  ``\\xNN``).  In Markdown output ``|`` and ``\\`` are backslash-escaped too.
- A column with ``max_width`` is truncated after escaping, ending with
  ``truncate_marker`` when the text is cut.
- Rows keep input order unless ``sort_by`` names columns to sort by.

Malformed input raises :class:`TableAlignError`, a ``ValueError`` subclass.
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
    "TableAlignError",
    "escape_cell",
    "format_value",
    "render_table",
    "truncate_text",
]

ALIGNMENTS: tuple[str, ...] = ("left", "right", "center")
FORMATS: tuple[str, ...] = ("ascii", "markdown")

_CONTROL_ESCAPES = {"\n": "\\n", "\r": "\\r", "\t": "\\t"}
_MARKDOWN_ESCAPES = {"|": "\\|", "\\": "\\\\"}


class TableAlignError(ValueError):
    """Raised when table input is malformed."""


@dataclass(frozen=True)
class Column:
    """One table column.

    ``key`` names the record field, ``header`` is the heading (defaults to
    ``key``), ``align`` is one of :data:`ALIGNMENTS`, and ``max_width`` caps
    the rendered cell width (``None`` means unlimited).
    """

    key: str
    header: str | None = None
    align: str = "left"
    max_width: int | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.key, str) or not self.key:
            raise TableAlignError("column key must be a non-empty str")
        if self.header is not None and not isinstance(self.header, str):
            raise TableAlignError("column header must be a str or None")
        if not isinstance(self.align, str) or self.align not in ALIGNMENTS:
            raise TableAlignError(f"column align must be one of {ALIGNMENTS}")
        if self.max_width is not None:
            if isinstance(self.max_width, bool) or not isinstance(self.max_width, int):
                raise TableAlignError("column max_width must be an int or None")
            if self.max_width < 1:
                raise TableAlignError("column max_width must be at least 1")
        if self.header is None:
            object.__setattr__(self, "header", self.key)


def format_value(value: Any) -> str:
    """Return the plain text of a cell value (before escaping)."""
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, str):
        return value
    if isinstance(value, int):
        try:
            return str(value)
        except ValueError as exc:  # int exceeds the str digit limit
            raise TableAlignError("integer cell value is too large to format") from exc
    if isinstance(value, float):
        if not math.isfinite(value):
            raise TableAlignError("float cell values must be finite")
        return repr(value)
    raise TypeError(f"unsupported cell value type: {type(value).__name__}")


def escape_cell(text: str, *, markdown: bool = False) -> str:
    """Escape control characters, and Markdown syntax when ``markdown`` is set."""
    if not isinstance(text, str):
        raise TypeError("text must be a str")
    if not isinstance(markdown, bool):
        raise TypeError("markdown must be a bool")
    out: list[str] = []
    for ch in text:
        if markdown and ch in _MARKDOWN_ESCAPES:
            out.append(_MARKDOWN_ESCAPES[ch])
        elif ch in _CONTROL_ESCAPES:
            out.append(_CONTROL_ESCAPES[ch])
        elif ord(ch) < 0x20 or ord(ch) == 0x7F:
            out.append(f"\\x{ord(ch):02x}")
        else:
            out.append(ch)
    return "".join(out)


def truncate_text(text: str, width: int | None, marker: str = "...") -> str:
    """Cut ``text`` to at most ``width`` characters, ending with ``marker``."""
    if not isinstance(text, str):
        raise TypeError("text must be a str")
    if width is None:
        return text
    if isinstance(width, bool) or not isinstance(width, int):
        raise TypeError("width must be an int or None")
    if width < 1:
        raise TableAlignError("width must be at least 1")
    if not isinstance(marker, str):
        raise TypeError("marker must be a str")
    if len(text) <= width:
        return text
    if len(marker) >= width:
        return text[:width]
    return text[: width - len(marker)] + marker


def _validate_columns(columns: Any) -> tuple[Column, ...]:
    if isinstance(columns, (str, bytes, Mapping)) or not isinstance(columns, Sequence):
        raise TableAlignError("columns must be a sequence of Column")
    cols = tuple(columns)
    if not cols:
        raise TableAlignError("at least one column is required")
    seen: set[str] = set()
    for col in cols:
        if not isinstance(col, Column):
            raise TableAlignError("every column must be a Column")
        if col.key in seen:
            raise TableAlignError(f"duplicate column key: {col.key!r}")
        seen.add(col.key)
    return cols


def _validate_records(records: Any) -> list[Mapping[str, Any]]:
    if isinstance(records, (str, bytes, Mapping)) or not isinstance(records, Iterable):
        raise TableAlignError("records must be an iterable of mappings")
    out: list[Mapping[str, Any]] = []
    for index, record in enumerate(records):
        if not isinstance(record, Mapping):
            raise TableAlignError(f"record {index} is not a mapping")
        out.append(record)
    return out


def _cell_text(record: Mapping[str, Any], col: Column, index: int) -> str:
    if col.key not in record:
        raise TableAlignError(f"record {index} is missing field {col.key!r}")
    try:
        return format_value(record[col.key])
    except TableAlignError as exc:
        raise TableAlignError(f"record {index} field {col.key!r}: {exc}") from exc
    except TypeError as exc:
        raise TypeError(f"record {index} field {col.key!r}: {exc}") from exc


def _pad(text: str, width: int, align: str) -> str:
    gap = width - len(text)
    if align == "right":
        return " " * gap + text
    if align == "center":
        left = gap // 2
        return " " * left + text + " " * (gap - left)
    return text + " " * gap


def render_table(
    records: Iterable[Mapping[str, Any]],
    columns: Sequence[Column],
    *,
    fmt: str = "ascii",
    sort_by: Sequence[str] | None = None,
    truncate_marker: str = "...",
) -> str:
    """Render ``records`` as a table in ``fmt`` (``"ascii"`` or ``"markdown"``).

    ``sort_by`` lists column keys to sort rows by (stable, compared on the
    formatted cell text).  Output has no trailing newline.
    """
    cols = _validate_columns(columns)
    if not isinstance(fmt, str) or fmt not in FORMATS:
        raise TableAlignError(f"fmt must be one of {FORMATS}")
    if not isinstance(truncate_marker, str):
        raise TypeError("truncate_marker must be a str")
    markdown = fmt == "markdown"
    rows_src = _validate_records(records)

    keys = {c.key: c for c in cols}
    if sort_by is not None:
        if isinstance(sort_by, (str, bytes)) or not isinstance(sort_by, Sequence):
            raise TableAlignError("sort_by must be a sequence of column keys")
        for key in sort_by:
            if not isinstance(key, str) or key not in keys:
                raise TableAlignError(f"sort_by names unknown column: {key!r}")

    # Format every cell once, validating each record against every column.
    texts: list[list[str]] = []
    for index, record in enumerate(rows_src):
        texts.append([_cell_text(record, col, index) for col in cols])

    if sort_by:
        positions = [next(i for i, c in enumerate(cols) if c.key == k) for k in sort_by]
        order = sorted(
            range(len(texts)), key=lambda r: tuple(texts[r][p] for p in positions)
        )
        texts = [texts[r] for r in order]

    headers = [escape_cell(c.header or c.key, markdown=markdown) for c in cols]
    body: list[list[str]] = []
    for row in texts:
        rendered = []
        for col, text in zip(cols, row):
            escaped = escape_cell(text, markdown=markdown)
            rendered.append(truncate_text(escaped, col.max_width, truncate_marker))
        body.append(rendered)
    headers = [truncate_text(h, c.max_width, truncate_marker) for h, c in zip(headers, cols)]

    widths = [len(h) for h in headers]
    for row in body:
        for i, cell in enumerate(row):
            widths[i] = max(widths[i], len(cell))
    widths = [max(w, 3) if markdown else w for w in widths]
    aligns = [c.align for c in cols]

    def line(cells: list[str], align_list: list[str]) -> str:
        padded = [_pad(cell, widths[i], align_list[i]) for i, cell in enumerate(cells)]
        return "| " + " | ".join(padded) + " |"

    if markdown:
        sep_cells = []
        for w, align in zip(widths, aligns):
            if align == "center":
                sep_cells.append(":" + "-" * (w - 2) + ":")
            elif align == "right":
                sep_cells.append("-" * (w - 1) + ":")
            else:
                sep_cells.append(":" + "-" * (w - 1))
        out = [line(headers, ["left"] * len(cols)), "| " + " | ".join(sep_cells) + " |"]
        out.extend(line(row, aligns) for row in body)
        return "\n".join(out)

    border = "+" + "+".join("-" * (w + 2) for w in widths) + "+"
    out = [border, line(headers, ["left"] * len(cols)), border]
    out.extend(line(row, aligns) for row in body)
    out.append(border)
    return "\n".join(out)
