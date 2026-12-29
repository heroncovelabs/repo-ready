"""Render structured records as deterministic ASCII or Markdown tables.

Pure standard library.  :func:`render_table` takes a sequence of
:class:`Column` definitions and a sequence of records (mappings keyed by
column ``key``) and returns a string.

- Columns may align ``left``, ``right`` or ``center``.
- A column ``max_width`` truncates cells (and the header) to that many
  characters, ending with ``...`` when there is room for it.
- Cell text is normalised: control characters (including newlines and tabs)
  become spaces, non-ASCII characters become ``?``.  In ``markdown`` output
  ``\\`` and ``|`` are backslash-escaped so they cannot break the table.
- Rows keep their input order unless ``sort_by`` names columns, in which case
  rows are stably sorted by the rendered text of those columns.

Records are validated completely: every record must map exactly the declared
column keys (no missing or unknown keys) to ``str``, ``int``, finite ``float``,
``bool`` or ``None`` (rendered as an empty cell).  Any violation raises
:class:`TableAlignError`.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

__all__ = [
    "ALIGNMENTS",
    "FORMATS",
    "Column",
    "TableAlignError",
    "render_table",
]

ALIGNMENTS = ("left", "right", "center")
FORMATS = ("ascii", "markdown")

ELLIPSIS = "..."
_MARKDOWN_MIN_WIDTH = 3


class TableAlignError(ValueError):
    """Raised for invalid columns, records, or options."""


@dataclass(frozen=True)
class Column:
    """A table column.

    ``key`` names the record field; ``header`` defaults to ``key``;
    ``max_width`` (optional) truncates the column to that many characters.
    """

    key: str
    header: str | None = None
    align: str = "left"
    max_width: int | None = None

    def __post_init__(self) -> None:
        if type(self.key) is not str or not self.key:
            raise TableAlignError("column key must be a non-empty str")
        if self.header is not None and (type(self.header) is not str or not self.header):
            raise TableAlignError(f"column {self.key!r}: header must be a non-empty str or None")
        if type(self.align) is not str or self.align not in ALIGNMENTS:
            raise TableAlignError(
                f"column {self.key!r}: align must be one of {', '.join(ALIGNMENTS)}"
            )
        if self.max_width is not None:
            if type(self.max_width) is not int or self.max_width < 1:
                raise TableAlignError(
                    f"column {self.key!r}: max_width must be a positive int or None"
                )

    @property
    def title(self) -> str:
        return self.key if self.header is None else self.header


def _cell_pieces(value: object, key: str) -> list[str]:
    """Return one display character per piece of a cell value, sanitised."""
    if value is None:
        return []
    if type(value) is bool:
        text = "true" if value else "false"
    elif type(value) is int:
        text = str(value)
    elif type(value) is float:
        if not math.isfinite(value):
            raise TableAlignError(f"record field {key!r}: float must be finite")
        text = repr(value)
    elif type(value) is str:
        text = value
    else:
        raise TableAlignError(
            f"record field {key!r}: unsupported type {type(value).__name__}"
        )
    pieces: list[str] = []
    for ch in text:
        code = ord(ch)
        if code < 0x20 or code == 0x7F:
            pieces.append(" ")
        elif code > 0x7E:
            pieces.append("?")
        else:
            pieces.append(ch)
    return pieces


def _escape(pieces: list[str], fmt: str) -> list[str]:
    """Return one on-screen unit per character, escaping Markdown specials."""
    if fmt != "markdown":
        return pieces
    return ["\\" + ch if ch in ("\\", "|") else ch for ch in pieces]


def _fit(units: list[str], max_width: int | None) -> list[str]:
    """Truncate escaped display units to ``max_width`` columns.

    Each unit is the on-screen text of one source character (one or two
    characters long once escaped), so an escape pair is never split.
    """
    total = sum(len(unit) for unit in units)
    if max_width is None or total <= max_width:
        return units
    if max_width <= len(ELLIPSIS):
        kept: list[str] = []
        used = 0
        for unit in units:
            if used + len(unit) > max_width:
                break
            kept.append(unit)
            used += len(unit)
        return kept
    budget = max_width - len(ELLIPSIS)
    kept = []
    used = 0
    for unit in units:
        if used + len(unit) > budget:
            break
        kept.append(unit)
        used += len(unit)
    return kept + list(ELLIPSIS)


def _text(pieces: list[str]) -> str:
    return "".join(pieces)


def _pad(text: str, width: int, align: str) -> str:
    gap = width - len(text)
    if align == "right":
        return " " * gap + text
    if align == "center":
        left = gap // 2
        return " " * left + text + " " * (gap - left)
    return text + " " * gap


def _line(texts: list[str], widths: list[int], aligns: list[str]) -> str:
    padded = [_pad(t, w, a) for t, w, a in zip(texts, widths, aligns)]
    return "| " + " | ".join(padded) + " |"


def _validate_columns(columns: object) -> tuple[Column, ...]:
    if isinstance(columns, (str, bytes)) or not isinstance(columns, Sequence):
        raise TableAlignError("columns must be a sequence of Column")
    cols = tuple(columns)
    if not cols:
        raise TableAlignError("at least one column is required")
    seen: set[str] = set()
    for col in cols:
        if type(col) is not Column:
            raise TableAlignError("columns must contain only Column instances")
        if col.key in seen:
            raise TableAlignError(f"duplicate column key {col.key!r}")
        seen.add(col.key)
    return cols


def _validate_record(record: object, keys: frozenset[str], index: int) -> Mapping[str, object]:
    if not isinstance(record, Mapping):
        raise TableAlignError(f"record {index} must be a mapping")
    for name in record:
        if type(name) is not str:
            raise TableAlignError(f"record {index}: field names must be str")
    missing = sorted(keys - set(record))
    if missing:
        raise TableAlignError(f"record {index}: missing field(s) {', '.join(missing)}")
    unknown = sorted(set(record) - keys)
    if unknown:
        raise TableAlignError(f"record {index}: unknown field(s) {', '.join(unknown)}")
    return record


def render_table(
    columns: Sequence[Column],
    records: Sequence[Mapping[str, object]],
    *,
    fmt: str = "ascii",
    sort_by: Sequence[str] | None = None,
) -> str:
    """Render ``records`` as a table with the given ``columns``.

    ``fmt`` is ``"ascii"`` (grid borders) or ``"markdown"`` (pipe table).
    ``sort_by`` optionally names column keys to stably sort rows by.
    Returns the table as a string without a trailing newline.  Empty
    ``records`` yield a header-only table.
    """
    cols = _validate_columns(columns)
    if type(fmt) is not str or fmt not in FORMATS:
        raise TableAlignError(f"fmt must be one of {', '.join(FORMATS)}")
    if isinstance(records, (str, bytes, Mapping)) or not isinstance(records, Sequence):
        raise TableAlignError("records must be a sequence of mappings")

    keys = frozenset(col.key for col in cols)
    sort_keys: tuple[str, ...] = ()
    if sort_by is not None:
        if isinstance(sort_by, (str, bytes)) or not isinstance(sort_by, Sequence):
            raise TableAlignError("sort_by must be a sequence of column keys")
        sort_keys = tuple(sort_by)
        for name in sort_keys:
            if type(name) is not str or name not in keys:
                raise TableAlignError(f"sort_by names unknown column {name!r}")

    # Validate and convert every record before rendering anything.
    rows: list[list[list[str]]] = []
    for index, record in enumerate(records):
        checked = _validate_record(record, keys, index)
        rows.append([_cell_pieces(checked[col.key], col.key) for col in cols])

    if sort_keys:
        positions = [cols.index(next(c for c in cols if c.key == name)) for name in sort_keys]
        rows.sort(key=lambda row: tuple(_text(row[p]) for p in positions))

    # Escape first so widths and truncation count on-screen characters.
    headers = [_text(_fit(_escape(list(col.title), fmt), col.max_width)) for col in cols]
    cells: list[list[str]] = []
    for row in rows:
        cells.append(
            [
                _text(_fit(_escape(pieces, fmt), col.max_width))
                for col, pieces in zip(cols, row)
            ]
        )

    widths = [len(h) for h in headers]
    for rendered in cells:
        for i, text in enumerate(rendered):
            widths[i] = max(widths[i], len(text))
    aligns = [col.align for col in cols]

    if fmt == "markdown":
        widths = [max(w, _MARKDOWN_MIN_WIDTH) for w in widths]
        out = [_line(headers, widths, aligns)]
        sep = []
        for w, a in zip(widths, aligns):
            if a == "right":
                sep.append("-" * (w - 1) + ":")
            elif a == "center":
                sep.append(":" + "-" * (w - 2) + ":")
            else:
                sep.append("-" * w)
        out.append("| " + " | ".join(sep) + " |")
        out.extend(_line(rendered, widths, aligns) for rendered in cells)
        return "\n".join(out)

    border = "+" + "+".join("-" * (w + 2) for w in widths) + "+"
    out = [border, _line(headers, widths, aligns), border]
    out.extend(_line(rendered, widths, aligns) for rendered in cells)
    out.append(border)
    return "\n".join(out)
