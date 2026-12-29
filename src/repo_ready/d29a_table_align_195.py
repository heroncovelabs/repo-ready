"""Render structured records as deterministic, aligned Markdown tables.

Pure standard library.  :func:`render_table` takes a sequence of
:class:`Column` definitions and an iterable of mappings.  Each mapping must
contain exactly the column keys; values must be ``str``, ``int``, ``float``,
``bool`` or ``None`` (``None`` renders as an empty cell).

Cells are rendered as follows:

- newlines are replaced by a space;
- ``\\`` and ``|`` are escaped as ``\\\\`` and ``\\|``;
- when ``max_width`` is set, the rendered cell is at most ``max_width``
  characters wide, ending with ``...`` when it had to be shortened (or cut
  without the marker when ``max_width`` is 3 or less).

Rows keep input order unless ``sort_by`` names a column, in which case they are
stably sorted by that column's plain text.  Output lines are joined with
``"\\n"`` and carry no trailing newline.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

__all__ = ["ALIGNMENTS", "Column", "render_table"]

Align = Literal["left", "right", "center"]

#: Supported column alignments.
ALIGNMENTS: tuple[str, ...] = ("left", "right", "center")

ELLIPSIS = "..."
MIN_WIDTH = 3

_NEWLINES = {"\r": " ", "\n": " "}
_ESCAPES = {"\\": "\\\\", "|": "\\|", "\r": " ", "\n": " "}


@dataclass(frozen=True)
class Column:
    """One table column: record ``key``, ``header`` text, ``align`` and ``max_width``."""

    key: str
    header: str
    align: Align = "left"
    max_width: int | None = None

    def __post_init__(self) -> None:
        _check_text(self.key, "key")
        _check_text(self.header, "header")
        if self.align not in ALIGNMENTS:
            raise ValueError(f"align must be one of {', '.join(ALIGNMENTS)}; got {self.align!r}")
        if self.max_width is not None:
            if not isinstance(self.max_width, int) or isinstance(self.max_width, bool):
                raise TypeError("max_width must be an int or None")
            if self.max_width < 1:
                raise ValueError("max_width must be at least 1")


def render_table(
    records: Iterable[Mapping[str, object]],
    columns: Sequence[Column],
    *,
    sort_by: str | None = None,
) -> str:
    """Return a Markdown table for ``records`` laid out by ``columns``.

    Raises ``TypeError`` for malformed columns, records or values and
    ``ValueError`` for empty or duplicate columns, records with missing or
    unknown keys, or an unknown ``sort_by`` key.
    """
    cols = _validate_columns(columns)
    keys = [column.key for column in cols]
    if sort_by is not None and sort_by not in keys:
        raise ValueError(f"sort_by {sort_by!r} is not a column key")
    if isinstance(records, (str, bytes, Mapping)):
        raise TypeError("records must be an iterable of mappings")

    rows = [_validate_record(index, record, keys) for index, record in enumerate(records)]
    if sort_by is not None:
        position = keys.index(sort_by)
        rows.sort(key=lambda row: row[position])

    headers = [_render_cell(column.header, column.max_width) for column in cols]
    cells = [[_render_cell(text, column.max_width) for text, column in zip(row, cols)] for row in rows]
    widths = [
        max([MIN_WIDTH, len(headers[i])] + [len(row[i]) for row in cells])
        for i in range(len(cols))
    ]

    lines = [
        _line([_pad(h, w, c.align) for h, w, c in zip(headers, widths, cols)]),
        _line([_separator(w, c.align) for w, c in zip(widths, cols)]),
    ]
    lines.extend(_line([_pad(v, w, c.align) for v, w, c in zip(row, widths, cols)]) for row in cells)
    return "\n".join(lines)


def _check_text(value: object, field: str) -> None:
    if not isinstance(value, str):
        raise TypeError(f"{field} must be a str")
    if not value.strip():
        raise ValueError(f"{field} must not be empty")


def _validate_columns(columns: Sequence[Column]) -> tuple[Column, ...]:
    if isinstance(columns, (str, bytes)) or not isinstance(columns, Sequence):
        raise TypeError("columns must be a sequence of Column")
    cols = tuple(columns)
    if not cols:
        raise ValueError("at least one column is required")
    for column in cols:
        if not isinstance(column, Column):
            raise TypeError("columns must contain only Column instances")
    keys = [column.key for column in cols]
    duplicates = sorted({key for key in keys if keys.count(key) > 1})
    if duplicates:
        raise ValueError(f"duplicate column keys: {', '.join(duplicates)}")
    return cols


def _validate_record(index: int, record: object, keys: list[str]) -> list[str]:
    """Return the plain (unescaped, untruncated) text of each field, in column order."""
    if not isinstance(record, Mapping):
        raise TypeError(f"record {index} must be a mapping")
    missing = [key for key in keys if key not in record]
    if missing:
        raise ValueError(f"record {index} is missing keys: {', '.join(missing)}")
    extra = sorted(str(key) for key in record if key not in keys)
    if extra:
        raise ValueError(f"record {index} has unknown keys: {', '.join(extra)}")
    texts = []
    for key in keys:
        value = record[key]
        if value is not None and not isinstance(value, (str, int, float)):
            raise TypeError(f"record {index} field {key!r} must be str, int, float, bool or None")
        text = "" if value is None else str(value).replace("\r\n", "\n")
        texts.append(text.translate(str.maketrans(_NEWLINES)))
    return texts


def _render_cell(text: str, max_width: int | None) -> str:
    pieces = [_ESCAPES.get(char, char) for char in text]
    if max_width is None or sum(len(piece) for piece in pieces) <= max_width:
        return "".join(pieces)
    marker = ELLIPSIS if max_width > len(ELLIPSIS) else ""
    budget = max_width - len(marker)
    out: list[str] = []
    used = 0
    for piece in pieces:
        if used + len(piece) > budget:
            break
        out.append(piece)
        used += len(piece)
    return "".join(out) + marker


def _pad(text: str, width: int, align: str) -> str:
    if align == "right":
        return text.rjust(width)
    if align == "center":
        return text.center(width)
    return text.ljust(width)


def _separator(width: int, align: str) -> str:
    if align == "right":
        return "-" * (width - 1) + ":"
    if align == "center":
        return ":" + "-" * (width - 2) + ":"
    return ":" + "-" * (width - 1)


def _line(cells: list[str]) -> str:
    return "| " + " | ".join(cells) + " |"
