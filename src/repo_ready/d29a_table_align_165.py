"""Deterministic ASCII and Markdown table rendering (variant d29a-165).

``render_table`` turns a sequence of mapping records into a table.  Each
:class:`Column` names the record key it reads, the header text, its alignment
and an optional maximum display width.  Cell values may be ``str``, ``int``,
``bool``, finite ``float`` or ``None`` (rendered as an empty cell); anything
else is rejected with ``TypeError``.

Rendering is deterministic: the same input always yields the same text.  Rows
keep their input order unless ``sort_by`` names a column, in which case rows
are stably sorted by that column's rendered text (ties keep input order).
Cells are escaped for their output format and newlines are folded to spaces,
so every row stays on one line.  Only the standard library is used.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

__all__ = [
    "ALIGNMENTS",
    "ELLIPSIS",
    "FORMATS",
    "Column",
    "render_table",
]

Alignment = Literal["left", "right", "center"]
ALIGNMENTS: tuple[str, ...] = ("left", "right", "center")
FORMATS: tuple[str, ...] = ("ascii", "markdown")
ELLIPSIS = "..."
_MIN_COLUMN_WIDTH = 3
_CELL_TYPES = "str, int, bool, finite float or None"


def _check_positive_int(name: str, value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, not {type(value).__name__}")
    if value < 1:
        raise ValueError(f"{name} must be at least 1, got {value}")
    return value


@dataclass(frozen=True)
class Column:
    """One table column.

    ``key`` is the record key whose value fills the column, ``header`` is the
    heading text, ``align`` is one of :data:`ALIGNMENTS` and ``max_width``
    (when set, at least 1) truncates longer cell text with ``...``.
    """

    key: str
    header: str
    align: Alignment = "left"
    max_width: int | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.key, str):
            raise TypeError(f"column key must be a str, not {type(self.key).__name__}")
        if not self.key:
            raise ValueError("column key must not be empty")
        if not isinstance(self.header, str):
            raise TypeError(f"column header must be a str, not {type(self.header).__name__}")
        if not isinstance(self.align, str):
            raise TypeError(f"column align must be a str, not {type(self.align).__name__}")
        if self.align not in ALIGNMENTS:
            raise ValueError(f"column align must be one of {ALIGNMENTS}, got {self.align!r}")
        if self.max_width is not None:
            _check_positive_int("max_width", self.max_width)


def _cell_text(value: object, key: str) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        try:
            return str(value)
        except ValueError as exc:  # integer exceeds the interpreter's digit limit
            raise ValueError(f"value for {key!r} is too large to render") from exc
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"value for {key!r} must be finite, got {value!r}")
        return repr(value)
    raise TypeError(f"value for {key!r} must be {_CELL_TYPES}, not {type(value).__name__}")


def _escape_units(text: str, fmt: str) -> list[str]:
    """Split ``text`` into escaped units so truncation never splits an escape."""
    # Fold every line break and tab to a space so a cell never spans lines.
    text = text.replace("\r\n", " ").replace("\r", " ").replace("\n", " ").replace("\t", " ")
    units: list[str] = []
    for ch in text:
        if fmt == "markdown":
            if ch == "\\":
                units.append("\\\\")
            elif ch == "|":
                units.append("\\|")
            else:
                units.append(ch)
        else:
            # ASCII: printable ASCII only; anything else becomes "?".
            units.append(ch if 32 <= ord(ch) < 127 else "?")
    return units


def _render_cell(text: str, fmt: str, max_width: int | None) -> str:
    units = _escape_units(text, fmt)
    if max_width is None or sum(len(u) for u in units) <= max_width:
        return "".join(units)
    if max_width <= len(ELLIPSIS):
        budget = max_width
        suffix = ""
    else:
        budget = max_width - len(ELLIPSIS)
        suffix = ELLIPSIS
    out: list[str] = []
    used = 0
    for unit in units:
        if used + len(unit) > budget:
            break
        out.append(unit)
        used += len(unit)
    return "".join(out) + suffix


def _validate_columns(columns: object) -> tuple[Column, ...]:
    if isinstance(columns, (str, bytes)) or not isinstance(columns, Sequence):
        raise TypeError("columns must be a sequence of Column objects")
    cols = tuple(columns)
    if not cols:
        raise ValueError("at least one column is required")
    seen: set[str] = set()
    for col in cols:
        if not isinstance(col, Column):
            raise TypeError(f"every column must be a Column, not {type(col).__name__}")
        if col.key in seen:
            raise ValueError(f"duplicate column key {col.key!r}")
        seen.add(col.key)
    return cols


def _validate_records(records: object) -> tuple[Mapping[str, Any], ...]:
    if isinstance(records, (str, bytes, Mapping)) or not isinstance(records, Sequence):
        raise TypeError("records must be a sequence of mappings")
    rows = tuple(records)
    for index, record in enumerate(rows):
        if not isinstance(record, Mapping):
            raise TypeError(f"record {index} must be a mapping, not {type(record).__name__}")
    return rows


def _pad(text: str, width: int, align: str) -> str:
    gap = width - len(text)
    if align == "right":
        return " " * gap + text
    if align == "center":
        left = gap // 2
        return " " * left + text + " " * (gap - left)
    return text + " " * gap


def _separator_cell(width: int, align: str) -> str:
    if align == "right":
        return "-" * (width - 1) + ":"
    if align == "center":
        return ":" + "-" * (width - 2) + ":"
    return ":" + "-" * (width - 1)


def render_table(
    records: Sequence[Mapping[str, Any]],
    columns: Sequence[Column],
    *,
    fmt: str = "markdown",
    sort_by: str | None = None,
    descending: bool = False,
) -> str:
    """Render ``records`` as a table in ``fmt`` (``"markdown"`` or ``"ascii"``).

    Every record must contain every ``column.key``; a missing key raises
    ``ValueError``.  ``sort_by`` must name one of the column
    keys.  The result has no trailing newline; an empty ``records`` yields a
    header-only table.
    """
    cols = _validate_columns(columns)
    rows = _validate_records(records)
    if not isinstance(fmt, str):
        raise TypeError(f"fmt must be a str, not {type(fmt).__name__}")
    if fmt not in FORMATS:
        raise ValueError(f"fmt must be one of {FORMATS}, got {fmt!r}")
    if sort_by is not None:
        if not isinstance(sort_by, str):
            raise TypeError(f"sort_by must be a str or None, not {type(sort_by).__name__}")
        if sort_by not in {c.key for c in cols}:
            raise ValueError(f"sort_by {sort_by!r} is not a column key")
    if not isinstance(descending, bool):
        raise TypeError(f"descending must be a bool, not {type(descending).__name__}")

    body: list[list[str]] = []
    for index, record in enumerate(rows):
        cells: list[str] = []
        for col in cols:
            if col.key not in record:
                raise ValueError(f"record {index} is missing key {col.key!r}")
            cells.append(_render_cell(_cell_text(record[col.key], col.key), fmt, col.max_width))
        body.append(cells)

    if sort_by is not None:
        sort_index = next(i for i, c in enumerate(cols) if c.key == sort_by)
        body.sort(key=lambda cells: cells[sort_index], reverse=descending)

    headers = [_render_cell(col.header, fmt, None) for col in cols]
    widths = [
        max([_MIN_COLUMN_WIDTH, len(headers[i])] + [len(row[i]) for row in body])
        for i in range(len(cols))
    ]
    aligns = [col.align for col in cols]

    if fmt == "markdown":
        head_line = "| " + " | ".join(
            _pad(headers[i], widths[i], aligns[i]) for i in range(len(cols))
        ) + " |"
        sep_line = "| " + " | ".join(
            _separator_cell(widths[i], aligns[i]) for i in range(len(cols))
        ) + " |"
        lines = [head_line, sep_line]
        lines += [
            "| " + " | ".join(_pad(row[i], widths[i], aligns[i]) for i in range(len(cols))) + " |"
            for row in body
        ]
    else:
        rule = "+" + "+".join("-" * (w + 2) for w in widths) + "+"
        lines = [rule]
        lines.append(
            "|" + "|".join(f" {_pad(headers[i], widths[i], aligns[i])} " for i in range(len(cols))) + "|"
        )
        lines.append(rule)
        lines += [
            "|" + "|".join(f" {_pad(row[i], widths[i], aligns[i])} " for i in range(len(cols))) + "|"
            for row in body
        ]
        lines.append(rule)
    return "\n".join(lines)
