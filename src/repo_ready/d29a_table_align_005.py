"""Deterministic ASCII and Markdown tables with alignment, truncation and escaping.

``format_table`` takes a sequence of records (mappings from column key to
value) and a sequence of :class:`Column` definitions and renders them either as
a boxed ASCII table or as a GitHub-flavoured Markdown table.

Rules:

* Cell values may be ``str``, ``int``, ``float`` (must be finite), ``bool``
  (rendered ``true``/``false``) or ``None`` (rendered as an empty cell).
  Anything else raises :class:`TypeError`.
* Every record must be a mapping whose keys are exactly the column keys; a
  missing or unknown key raises :class:`ValueError`.
* Newlines and tabs inside cells become single spaces.  Other control
  characters and surrogates raise :class:`ValueError`.
* Markdown cells escape ``\\`` and ``|``.  ASCII tables reject non-ASCII text.
* A column with ``max_width`` is truncated with ``...`` after escaping, so an
  escape sequence is never split.
* Rows keep input order unless ``sort_by`` names columns; sorting uses the
  rendered cell text, so the result depends only on the input.

Only the standard library is used.
"""

from __future__ import annotations

import math
import unicodedata
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

__all__ = [
    "ALIGNMENTS",
    "ELLIPSIS",
    "MIN_TRUNCATED_WIDTH",
    "STYLES",
    "Column",
    "format_table",
]

Alignment = Literal["left", "right", "center"]
Style = Literal["ascii", "markdown"]

ALIGNMENTS: tuple[str, ...] = ("left", "right", "center")
STYLES: tuple[str, ...] = ("ascii", "markdown")
ELLIPSIS = "..."
MIN_TRUNCATED_WIDTH = len(ELLIPSIS) + 1

_NEWLINE_LIKE = {"\n": " ", "\r": " ", "\t": " "}
_CELL_TYPES = (str, int, float, bool, type(None))


@dataclass(frozen=True)
class Column:
    """One table column: the record ``key``, its ``header`` text and layout."""

    key: str
    header: str
    align: Alignment = "left"
    max_width: int | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.key, str):
            raise TypeError("Column.key must be a str")
        if not self.key:
            raise ValueError("Column.key must not be empty")
        if not isinstance(self.header, str):
            raise TypeError("Column.header must be a str")
        if not self.header:
            raise ValueError("Column.header must not be empty")
        if not isinstance(self.align, str):
            raise TypeError("Column.align must be a str")
        if self.align not in ALIGNMENTS:
            raise ValueError(f"Column.align must be one of {ALIGNMENTS}")
        if self.max_width is not None:
            if isinstance(self.max_width, bool) or not isinstance(self.max_width, int):
                raise TypeError("Column.max_width must be an int or None")
            if self.max_width < MIN_TRUNCATED_WIDTH:
                raise ValueError(
                    f"Column.max_width must be at least {MIN_TRUNCATED_WIDTH} or None"
                )


def format_table(
    records: Sequence[Mapping[str, Any]],
    columns: Sequence[Column],
    *,
    style: Style = "ascii",
    sort_by: Sequence[str] = (),
) -> str:
    """Render ``records`` as a table with one line per row.

    ``sort_by`` lists column keys to sort rows by, in priority order (ties keep
    input order).  Empty ``records`` yields a header-only table.  The result has
    no trailing newline.
    """
    cols = _validate_columns(columns)
    if not isinstance(style, str):
        raise TypeError("style must be a str")
    if style not in STYLES:
        raise ValueError(f"style must be one of {STYLES}")
    sort_keys = _validate_sort_by(sort_by, cols)
    rows = _validate_records(records, cols)

    rendered: list[list[str]] = []
    for record in rows:
        rendered.append([_render_cell(record[col.key], col, style) for col in cols])
    header = [_render_text(col.header, col, style) for col in cols]

    if sort_keys:
        position = {col.key: i for i, col in enumerate(cols)}
        indexes = [position[k] for k in sort_keys]
        rendered.sort(key=lambda row: tuple(row[i] for i in indexes))

    if style == "markdown":
        return _markdown(header, rendered, cols)
    return _ascii(header, rendered, cols)


def _validate_columns(columns: Sequence[Column]) -> list[Column]:
    if isinstance(columns, (str, bytes, Mapping)) or not isinstance(columns, Sequence):
        raise TypeError("columns must be a sequence of Column")
    cols = list(columns)
    if not cols:
        raise ValueError("at least one column is required")
    seen: set[str] = set()
    for col in cols:
        if not isinstance(col, Column):
            raise TypeError("columns must contain only Column instances")
        if col.key in seen:
            raise ValueError(f"duplicate column key: {col.key!r}")
        seen.add(col.key)
    return cols


def _validate_sort_by(sort_by: Sequence[str], cols: list[Column]) -> list[str]:
    if isinstance(sort_by, (str, bytes, Mapping)) or not isinstance(sort_by, Sequence):
        raise TypeError("sort_by must be a sequence of column keys")
    keys = list(sort_by)
    known = {col.key for col in cols}
    for key in keys:
        if not isinstance(key, str):
            raise TypeError("sort_by must contain only str keys")
        if key not in known:
            raise ValueError(f"sort_by names unknown column: {key!r}")
    if len(set(keys)) != len(keys):
        raise ValueError("sort_by must not repeat a column key")
    return keys


def _validate_records(
    records: Sequence[Mapping[str, Any]], cols: list[Column]
) -> list[Mapping[str, Any]]:
    if isinstance(records, (str, bytes, Mapping)) or not isinstance(records, Sequence):
        raise TypeError("records must be a sequence of mappings")
    expected = {col.key for col in cols}
    checked: list[Mapping[str, Any]] = []
    for index, record in enumerate(records):
        if not isinstance(record, Mapping):
            raise TypeError(f"record {index} must be a mapping")
        keys = set(record.keys())
        if not all(isinstance(k, str) for k in keys):
            raise TypeError(f"record {index} has non-str keys")
        missing = expected - keys
        if missing:
            raise ValueError(f"record {index} is missing keys: {sorted(missing)}")
        extra = keys - expected
        if extra:
            raise ValueError(f"record {index} has unknown keys: {sorted(extra)}")
        for col in cols:
            _check_value(record[col.key], index, col.key)
        checked.append(record)
    return checked


def _check_value(value: object, index: int, key: str) -> None:
    if not isinstance(value, _CELL_TYPES):
        raise TypeError(f"record {index} field {key!r} has unsupported type {type(value).__name__}")
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError(f"record {index} field {key!r} is not a finite float")


def _plain_text(value: object) -> str:
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        return repr(value)
    return str(value)


def _normalise(text: str) -> str:
    out: list[str] = []
    for char in text:
        if char in _NEWLINE_LIKE:
            out.append(_NEWLINE_LIKE[char])
            continue
        category = unicodedata.category(char)
        if category in ("Cc", "Cs"):
            raise ValueError(f"text contains a control or surrogate character: {char!r}")
        out.append(char)
    return "".join(out)


def _escape_token(char: str, style: str) -> str:
    if style == "markdown":
        if char == "\\":
            return "\\\\"
        if char == "|":
            return "\\|"
    return char


def _render_text(text: str, col: Column, style: str) -> str:
    """Normalise, escape and (if needed) truncate ``text`` for one cell."""
    normalised = _normalise(text)
    if style == "ascii" and not normalised.isascii():
        raise ValueError("ASCII tables only accept ASCII text")
    tokens = [_escape_token(char, style) for char in normalised]
    total = sum(len(tok) for tok in tokens)
    limit = col.max_width
    if limit is None or total <= limit:
        return "".join(tokens)
    budget = limit - len(ELLIPSIS)
    kept: list[str] = []
    used = 0
    for tok in tokens:
        if used + len(tok) > budget:
            break
        kept.append(tok)
        used += len(tok)
    return "".join(kept) + ELLIPSIS


def _render_cell(value: object, col: Column, style: str) -> str:
    return _render_text(_plain_text(value), col, style)


def _pad(text: str, width: int, align: str) -> str:
    gap = width - len(text)
    if align == "right":
        return " " * gap + text
    if align == "center":
        left = gap // 2
        return " " * left + text + " " * (gap - left)
    return text + " " * gap


def _widths(header: list[str], rows: list[list[str]]) -> list[int]:
    widths = [len(h) for h in header]
    for row in rows:
        for i, cell in enumerate(row):
            widths[i] = max(widths[i], len(cell))
    return widths


def _ascii(header: list[str], rows: list[list[str]], cols: list[Column]) -> str:
    widths = _widths(header, rows)
    border = "+" + "+".join("-" * (w + 2) for w in widths) + "+"
    heavy = "+" + "+".join("=" * (w + 2) for w in widths) + "+"

    def line(cells: list[str], aligns: list[str]) -> str:
        parts = [f" {_pad(c, w, a)} " for c, w, a in zip(cells, widths, aligns)]
        return "|" + "|".join(parts) + "|"

    # Header cells are always left aligned.
    out = [border, line(header, ["left"] * len(cols)), heavy]
    out.extend(line(row, [c.align for c in cols]) for row in rows)
    out.append(border)
    return "\n".join(out)


def _markdown(header: list[str], rows: list[list[str]], cols: list[Column]) -> str:
    widths = _widths(header, rows)
    widths = [max(w, 3) for w in widths]

    def line(cells: list[str], aligns: list[str]) -> str:
        parts = [_pad(c, w, a) for c, w, a in zip(cells, widths, aligns)]
        return "| " + " | ".join(parts) + " |"

    def separator(col: Column, width: int) -> str:
        if col.align == "left":
            return ":" + "-" * (width - 1)
        if col.align == "right":
            return "-" * (width - 1) + ":"
        return ":" + "-" * (width - 2) + ":"

    sep = "| " + " | ".join(separator(c, w) for c, w in zip(cols, widths)) + " |"
    out = [line(header, ["left"] * len(cols)), sep]
    out.extend(line(row, [c.align for c in cols]) for row in rows)
    return "\n".join(out)
