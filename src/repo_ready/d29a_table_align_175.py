"""Format structured records as deterministic ASCII or Markdown tables.

Variant d29a-175 of the table_align utility.  Pure standard library.

:func:`render_table` takes a sequence of :class:`Column` definitions and a
sequence of records (mappings from column key to value) and returns the table
as a string.  Rendering is deterministic: rows keep their input order unless
``sort_by`` names columns to sort by (stable sort on the rendered cell text).

Cell values may be ``None`` (rendered empty), ``str``, ``bool`` (``true`` /
``false``), ``int``, or finite ``float``.  Any other type raises
:class:`TypeError`; a non-finite float or a record that lacks a column key
raises :class:`ValueError`.

Cell text is sanitised before layout: control characters (including newlines
and tabs) become spaces.  In Markdown output ``\\`` and ``|`` are backslash
escaped so they cannot break the table.  A column may cap its width with
``max_width``; longer text is cut and ends with ``...``.
"""

from __future__ import annotations

import math
import unicodedata
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass

__all__ = [
    "ALIGNMENTS",
    "FORMATS",
    "Column",
    "escape_markdown",
    "render_table",
    "truncate_text",
]

#: Supported column alignments.
ALIGNMENTS = ("left", "right", "center")

#: Supported output formats.
FORMATS = ("ascii", "markdown")

ELLIPSIS = "..."
_MIN_MARKDOWN_WIDTH = 3


def _check_int_width(value: object, field: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{field} must be an int, got {type(value).__name__}")
    if value < 1:
        raise ValueError(f"{field} must be at least 1, got {value}")
    return value


@dataclass(frozen=True)
class Column:
    """One table column: the record ``key``, the ``header`` text, alignment
    (one of :data:`ALIGNMENTS`) and an optional ``max_width`` cap."""

    key: str
    header: str
    align: str = "left"
    max_width: int | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.key, str):
            raise TypeError(f"Column key must be a str, got {type(self.key).__name__}")
        if not self.key:
            raise ValueError("Column key must not be empty")
        if not isinstance(self.header, str):
            raise TypeError(
                f"Column header must be a str, got {type(self.header).__name__}"
            )
        if not isinstance(self.align, str):
            raise TypeError(f"Column align must be a str, got {type(self.align).__name__}")
        if self.align not in ALIGNMENTS:
            raise ValueError(f"Column align must be one of {ALIGNMENTS}, got {self.align!r}")
        if self.max_width is not None:
            _check_int_width(self.max_width, "Column max_width")


def truncate_text(text: str, width: int) -> str:
    """Return ``text`` cut to at most ``width`` characters.

    Text longer than ``width`` ends with ``...`` when there is room for it;
    otherwise it is cut hard to ``width`` characters.
    """
    if not isinstance(text, str):
        raise TypeError(f"text must be a str, got {type(text).__name__}")
    _check_int_width(width, "width")
    if len(text) <= width:
        return text
    if width <= len(ELLIPSIS):
        return text[:width]
    return text[: width - len(ELLIPSIS)] + ELLIPSIS


def _cell_text(value: object) -> str:
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, str):
        return value
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"cell float must be finite, got {value!r}")
        return repr(value)
    raise TypeError(f"unsupported cell value type: {type(value).__name__}")


def _strip_controls(text: str) -> str:
    return "".join(" " if unicodedata.category(ch) == "Cc" else ch for ch in text)


def escape_markdown(text: str) -> str:
    """Make ``text`` safe for one Markdown table cell.

    Control characters become spaces, then ``\\`` and ``|`` are backslash
    escaped.
    """
    if not isinstance(text, str):
        raise TypeError(f"text must be a str, got {type(text).__name__}")
    return _strip_controls(text).replace("\\", "\\\\").replace("|", "\\|")


def _sanitize(text: str, output: str) -> str:
    if output == "markdown":
        return escape_markdown(text)
    return _strip_controls(text)


def _pad(text: str, width: int, align: str) -> str:
    gap = width - len(text)
    if align == "right":
        return " " * gap + text
    if align == "center":
        left = gap // 2
        return " " * left + text + " " * (gap - left)
    return text + " " * gap


def _validate_columns(columns: object) -> tuple[Column, ...]:
    if isinstance(columns, (str, bytes, bytearray, Mapping)) or not isinstance(
        columns, Iterable
    ):
        raise TypeError("columns must be a sequence of Column")
    cols = tuple(columns)
    if not cols:
        raise ValueError("at least one column is required")
    seen: set[str] = set()
    for col in cols:
        if not isinstance(col, Column):
            raise TypeError(f"columns must hold Column instances, got {type(col).__name__}")
        if col.key in seen:
            raise ValueError(f"duplicate column key: {col.key!r}")
        seen.add(col.key)
    return cols


def _validate_records(records: object) -> list[dict[str, object]]:
    if isinstance(records, (str, bytes, bytearray, Mapping)) or not isinstance(
        records, Iterable
    ):
        raise TypeError("records must be an iterable of mappings")
    out: list[dict[str, object]] = []
    for index, record in enumerate(records):
        if not isinstance(record, Mapping):
            raise TypeError(
                f"record {index} must be a mapping, got {type(record).__name__}"
            )
        for key in record:
            if not isinstance(key, str):
                raise TypeError(f"record {index} has a non-str key: {key!r}")
        out.append(dict(record))
    return out


def _validate_sort_by(sort_by: object, columns: tuple[Column, ...]) -> tuple[str, ...]:
    if isinstance(sort_by, (str, bytes, bytearray, Mapping)) or not isinstance(
        sort_by, Iterable
    ):
        raise TypeError("sort_by must be a sequence of column keys")
    keys = tuple(sort_by)
    known = {col.key for col in columns}
    for key in keys:
        if not isinstance(key, str):
            raise TypeError(f"sort_by entries must be str, got {type(key).__name__}")
        if key not in known:
            raise ValueError(f"sort_by names an unknown column: {key!r}")
    return keys


def render_table(
    columns: Sequence[Column],
    records: Iterable[Mapping[str, object]],
    *,
    output: str = "ascii",
    sort_by: Sequence[str] = (),
) -> str:
    """Render ``records`` as a table with the given ``columns``.

    ``output`` is ``"ascii"`` (a ``+---+`` grid) or ``"markdown"`` (a pipe
    table with alignment markers).  ``sort_by`` lists column keys to sort the
    rows by, in priority order; rows are otherwise kept in input order.

    Raises :class:`TypeError` for wrong argument or value types and
    :class:`ValueError` for empty or inconsistent columns, unknown sort keys,
    unknown output formats, or missing record keys.
    """
    cols = _validate_columns(columns)
    rows_in = _validate_records(records)
    sort_keys = _validate_sort_by(sort_by, cols)
    if not isinstance(output, str):
        raise TypeError(f"output must be a str, got {type(output).__name__}")
    if output not in FORMATS:
        raise ValueError(f"output must be one of {FORMATS}, got {output!r}")

    rows: list[list[str]] = []
    for index, record in enumerate(rows_in):
        cells: list[str] = []
        for col in cols:
            if col.key not in record:
                raise ValueError(f"record {index} is missing column {col.key!r}")
            text = _sanitize(_cell_text(record[col.key]), output)
            cells.append(text)
        rows.append(cells)

    if sort_keys:
        positions = [next(i for i, c in enumerate(cols) if c.key == k) for k in sort_keys]
        rows.sort(key=lambda cells: tuple(cells[p] for p in positions))

    headers = [_sanitize(col.header, output) for col in cols]
    for j, col in enumerate(cols):
        if col.max_width is not None:
            headers[j] = truncate_text(headers[j], col.max_width)
            for row in rows:
                row[j] = truncate_text(row[j], col.max_width)

    widths = [max([len(headers[j])] + [len(row[j]) for row in rows]) for j in range(len(cols))]
    if output == "markdown":
        widths = [max(w, _MIN_MARKDOWN_WIDTH) for w in widths]

    if output == "markdown":
        return _render_markdown(cols, headers, rows, widths)
    return _render_ascii(cols, headers, rows, widths)


def _render_ascii(
    cols: tuple[Column, ...],
    headers: list[str],
    rows: list[list[str]],
    widths: list[int],
) -> str:
    rule = "+" + "+".join("-" * (w + 2) for w in widths) + "+"

    def line(cells: list[str], aligns: list[str]) -> str:
        parts = [" " + _pad(c, w, a) + " " for c, w, a in zip(cells, widths, aligns)]
        return "|" + "|".join(parts) + "|"

    aligns = [c.align for c in cols]
    out = [rule, line(headers, ["left"] * len(cols)), rule]
    out += [line(row, aligns) for row in rows]
    out.append(rule)
    return "\n".join(out) + "\n"


def _render_markdown(
    cols: tuple[Column, ...],
    headers: list[str],
    rows: list[list[str]],
    widths: list[int],
) -> str:
    def line(cells: list[str], aligns: list[str]) -> str:
        return "| " + " | ".join(_pad(c, w, a) for c, w, a in zip(cells, widths, aligns)) + " |"

    def marker(col: Column, width: int) -> str:
        if col.align == "right":
            return "-" * (width - 1) + ":"
        if col.align == "center":
            return ":" + "-" * (width - 2) + ":"
        return ":" + "-" * (width - 1)

    aligns = [c.align for c in cols]
    separator = "| " + " | ".join(marker(c, w) for c, w in zip(cols, widths)) + " |"
    out = [line(headers, ["left"] * len(cols)), separator]
    out += [line(row, aligns) for row in rows]
    return "\n".join(out) + "\n"
