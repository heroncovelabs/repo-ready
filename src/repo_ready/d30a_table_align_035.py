"""Format structured records as deterministic ASCII or Markdown tables.

Pure standard library.  The public entry points are:

- :func:`render_markdown_table` -- GitHub-flavoured Markdown pipe table;
- :func:`render_ascii_table` -- boxed plain-text table with ``+``/``-``/``|``
  borders.

Both take ``headers`` (a non-empty sequence of unique strings) and ``rows``.
A row is either a sequence with exactly one value per header, or a mapping
whose keys are exactly the headers.  Cell values may be ``str``, ``int``,
``float`` (finite), ``bool`` or ``None`` (rendered as an empty cell).  Any
other type, and any malformed row, raises an error before anything is
rendered.

Options (all keyword-only):

- ``align``: one of ``"left"``, ``"right"``, ``"center"`` per column, or
  ``None`` for left alignment everywhere;
- ``max_width``: maximum number of characters of a cell's content; longer
  content is truncated, ending in ``...`` when there is room for it;
- ``sort_by``: index of the column used to order rows.  Rows are sorted by
  the cell text, stably, so equal keys keep their input order.  ``None``
  keeps the input order.

Control characters are made visible: newlines, carriage returns and tabs
become spaces, other control characters become ``\\xNN``.  Markdown output
additionally escapes backslashes and pipes so that no cell can add a column.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

__all__ = [
    "ALIGNMENTS",
    "Cell",
    "escape_markdown",
    "format_cell",
    "render_ascii_table",
    "render_markdown_table",
]

#: Accepted column alignments.
ALIGNMENTS = ("left", "right", "center")

#: Marker appended to truncated content.
ELLIPSIS = "..."

Cell = str | int | float | bool | None

_WHITESPACE_CONTROL = {"\n": " ", "\r": " ", "\t": " "}


@dataclass(frozen=True)
class _Table:
    headers: tuple[str, ...]
    rows: tuple[tuple[str, ...], ...]
    align: tuple[str, ...]
    max_width: int | None


def format_cell(value: Cell) -> str:
    """Return the display text of one cell value, validating its type."""
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"cell float must be finite, got {value!r}")
        return repr(value)
    if isinstance(value, str):
        return value
    raise TypeError(f"unsupported cell type {type(value).__name__}: {value!r}")


def _sanitize(text: str) -> str:
    out: list[str] = []
    for ch in text:
        if ch in _WHITESPACE_CONTROL:
            out.append(_WHITESPACE_CONTROL[ch])
        elif ord(ch) < 32 or ord(ch) == 127:
            out.append(f"\\x{ord(ch):02x}")
        else:
            out.append(ch)
    return "".join(out)


def _truncate(text: str, max_width: int | None) -> str:
    if max_width is None or len(text) <= max_width:
        return text
    if max_width >= len(ELLIPSIS) + 1:
        return text[: max_width - len(ELLIPSIS)] + ELLIPSIS
    return text[:max_width]


def escape_markdown(text: str) -> str:
    """Escape ``text`` for use inside one Markdown table cell."""
    if not isinstance(text, str):
        raise TypeError(f"text must be str, got {type(text).__name__}")
    return _sanitize(text).replace("\\", "\\\\").replace("|", "\\|")


def _validate_headers(headers: object) -> tuple[str, ...]:
    if isinstance(headers, (str, bytes)) or not isinstance(headers, Sequence):
        raise TypeError("headers must be a sequence of strings")
    if len(headers) == 0:
        raise ValueError("headers must not be empty")
    for h in headers:
        if not isinstance(h, str):
            raise TypeError(f"header must be str, got {type(h).__name__}")
        if h == "":
            raise ValueError("header must not be empty")
    names = tuple(headers)
    if len(set(names)) != len(names):
        raise ValueError(f"headers must be unique: {list(names)!r}")
    return names


def _validate_row(row: object, headers: tuple[str, ...], index: int) -> tuple[str, ...]:
    if isinstance(row, Mapping):
        for key in row:
            if not isinstance(key, str):
                raise TypeError(f"row {index}: keys must be str, got {key!r}")
        unknown = [k for k in row if k not in headers]
        if unknown:
            raise ValueError(f"row {index}: unknown keys {unknown!r}")
        missing = [h for h in headers if h not in row]
        if missing:
            raise ValueError(f"row {index}: missing keys {missing!r}")
        values: list[Any] = [row[h] for h in headers]
    elif isinstance(row, Sequence) and not isinstance(row, (str, bytes)):
        if len(row) != len(headers):
            raise ValueError(
                f"row {index} has {len(row)} values, expected {len(headers)}"
            )
        values = list(row)
    else:
        raise TypeError(f"row {index} must be a sequence or mapping")
    return tuple(_sanitize(format_cell(v)) for v in values)


def _validate_align(align: object, width: int) -> tuple[str, ...]:
    if align is None:
        return ("left",) * width
    if isinstance(align, (str, bytes)) or not isinstance(align, Sequence):
        raise TypeError("align must be a sequence of alignment names or None")
    if len(align) != width:
        raise ValueError(f"align has {len(align)} entries, expected {width}")
    for a in align:
        if not isinstance(a, str) or a not in ALIGNMENTS:
            raise ValueError(f"align entries must be one of {ALIGNMENTS}, got {a!r}")
    return tuple(align)


def _validate_max_width(max_width: object) -> int | None:
    if max_width is None:
        return None
    if isinstance(max_width, bool) or not isinstance(max_width, int):
        raise TypeError("max_width must be an int or None")
    if max_width < 1:
        raise ValueError(f"max_width must be at least 1, got {max_width}")
    return max_width


def _validate_sort_by(sort_by: object, width: int) -> int | None:
    if sort_by is None:
        return None
    if isinstance(sort_by, bool) or not isinstance(sort_by, int):
        raise TypeError("sort_by must be an int column index or None")
    if not 0 <= sort_by < width:
        raise ValueError(f"sort_by must be in range 0..{width - 1}, got {sort_by}")
    return sort_by


def _build(
    headers: object,
    rows: object,
    align: object,
    max_width: object,
    sort_by: object,
) -> _Table:
    names = _validate_headers(headers)
    if isinstance(rows, (str, bytes)) or not isinstance(rows, Sequence):
        raise TypeError("rows must be a sequence of rows")
    cells = [_validate_row(r, names, i) for i, r in enumerate(rows)]
    width_limit = _validate_max_width(max_width)
    key_col = _validate_sort_by(sort_by, len(names))
    if key_col is not None:
        cells.sort(key=lambda r: r[key_col])
    return _Table(
        headers=names,
        rows=tuple(cells),
        align=_validate_align(align, len(names)),
        max_width=width_limit,
    )


def _shown(table: _Table) -> tuple[list[str], list[list[str]]]:
    head = [_truncate(h, table.max_width) for h in table.headers]
    body = [[_truncate(c, table.max_width) for c in row] for row in table.rows]
    return head, body


def render_markdown_table(
    headers: Sequence[str],
    rows: Sequence[object],
    *,
    align: Sequence[str] | None = None,
    max_width: int | None = None,
    sort_by: int | None = None,
) -> str:
    """Render a Markdown pipe table; see the module docstring for options."""
    table = _build(headers, rows, align, max_width, sort_by)
    head, body = _shown(table)
    markers = {
        "left": ":---",
        "right": "---:",
        "center": ":---:",
    }
    lines = [
        "| " + " | ".join(escape_markdown(h) for h in head) + " |",
        "| " + " | ".join(markers[a] for a in table.align) + " |",
    ]
    for row in body:
        lines.append("| " + " | ".join(escape_markdown(c) for c in row) + " |")
    return "\n".join(lines) + "\n"


def _pad(text: str, width: int, align: str) -> str:
    if align == "right":
        return text.rjust(width)
    if align == "center":
        return text.center(width)
    return text.ljust(width)


def render_ascii_table(
    headers: Sequence[str],
    rows: Sequence[object],
    *,
    align: Sequence[str] | None = None,
    max_width: int | None = None,
    sort_by: int | None = None,
) -> str:
    """Render a boxed ASCII table; see the module docstring for options."""
    table = _build(headers, rows, align, max_width, sort_by)
    head, body = _shown(table)
    widths = [len(h) for h in head]
    for row in body:
        for i, c in enumerate(row):
            widths[i] = max(widths[i], len(c))
    border = "+" + "+".join("-" * (w + 2) for w in widths) + "+"

    def line(cells: list[str], aligns: Sequence[str]) -> str:
        parts = [f" {_pad(c, widths[i], aligns[i])} " for i, c in enumerate(cells)]
        return "|" + "|".join(parts) + "|"

    header_aligns = ("left",) * len(head)
    out = [border, line(head, header_aligns), border]
    out.extend(line(row, table.align) for row in body)
    out.append(border)
    return "\n".join(out) + "\n"
