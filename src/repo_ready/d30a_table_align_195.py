"""Format structured records as deterministic ASCII or Markdown tables.

Pure standard library (variant d30a-195).  :func:`format_table` takes an
iterable of mappings and a sequence of :class:`Column` definitions (a bare
string is shorthand for ``Column(key)``) and renders one row per record:

- ``style="markdown"``: a GitHub-flavoured pipe table whose separator row
  carries the column alignment (``:---``, ``---:``, ``:---:``);
- ``style="ascii"``: a boxed table drawn with ``+``, ``-`` and ``|``.

Cells may be ``str``, ``int``, finite ``float``, ``bool`` or ``None``; ``None``
renders as the ``missing`` placeholder.  Newlines and tabs collapse to a
single space, other control characters are rejected, and Markdown cells
escape ``\\`` and ``|``.  A column's ``max_width`` truncates longer text,
ending with ``...`` when the width allows it.  Widths count code points.

Rows keep their input order unless ``sort_by`` names columns to sort on;
numbers sort numerically before text, ``None`` sorts last and ties keep
their input order, so the output is fully deterministic.
"""

from __future__ import annotations

import math
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

__all__ = [
    "ALIGNMENTS",
    "STYLES",
    "Column",
    "format_table",
]

Alignment = Literal["left", "right", "center"]
Style = Literal["markdown", "ascii"]
Cell = str | int | float | bool | None

ALIGNMENTS: tuple[str, ...] = ("left", "right", "center")
STYLES: tuple[str, ...] = ("markdown", "ascii")

ELLIPSIS = "..."
_LINE_BREAK = re.compile(r"\r\n|[\r\n\t]")
_CONTROL = re.compile(r"[\x00-\x1f\x7f-\x9f]")


@dataclass(frozen=True)
class Column:
    """One table column: the record ``key`` to read and how to show it."""

    key: str
    header: str | None = None
    align: Alignment = "left"
    max_width: int | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.key, str) or not self.key.strip():
            raise ValueError(f"column key must be a non-empty string, got {self.key!r}")
        if self.header is not None and not isinstance(self.header, str):
            raise ValueError(f"column header must be a string or None, got {self.header!r}")
        if self.align not in ALIGNMENTS:
            raise ValueError(f"column align must be one of {ALIGNMENTS}, got {self.align!r}")
        if self.max_width is not None and (
            isinstance(self.max_width, bool) or not isinstance(self.max_width, int) or self.max_width < 1
        ):
            raise ValueError(f"column max_width must be a positive integer or None, got {self.max_width!r}")

    @property
    def title(self) -> str:
        """The header text, defaulting to the key."""
        return self.key if self.header is None else self.header


def format_table(
    records: Iterable[Mapping[str, Cell]],
    columns: Sequence[Column | str],
    *,
    style: Style = "markdown",
    sort_by: Sequence[str] = (),
    missing: str = "",
) -> str:
    """Render ``records`` as a table; the result ends with a newline.

    Raises ``TypeError`` for a record that is not a mapping or a cell of an
    unsupported type, and ``ValueError`` for invalid columns, options, a
    record missing a column key, a non-finite float or a control character.
    """
    if style not in STYLES:
        raise ValueError(f"style must be one of {STYLES}, got {style!r}")
    if not isinstance(missing, str):
        raise ValueError(f"missing must be a string, got {missing!r}")
    cols = _normalize_columns(columns)
    keys = [col.key for col in cols]
    sort_keys = _validate_sort_by(sort_by, keys)

    rows: list[list[Cell]] = []
    for index, record in enumerate(records):
        if not isinstance(record, Mapping):
            raise TypeError(f"record {index} must be a mapping, got {type(record).__name__}")
        absent = [key for key in keys if key not in record]
        if absent:
            raise ValueError(f"record {index} is missing column(s): {', '.join(absent)}")
        rows.append([_check_cell(record[key], index, key) for key in keys])

    for key in reversed(sort_keys):
        position = keys.index(key)
        rows.sort(key=lambda row: _sort_key(row[position]))

    markdown = style == "markdown"
    placeholder = _clean(missing, "missing")
    headers = [_render(_clean(col.title, "header"), col, markdown) for col in cols]
    body = [
        [
            _render(placeholder if value is None else _to_text(value), col, markdown)
            for col, value in zip(cols, row)
        ]
        for row in rows
    ]
    minimum = 3 if markdown else 1
    widths = [max([minimum, len(headers[i])] + [len(row[i]) for row in body]) for i in range(len(cols))]

    if markdown:
        lines = [_line(headers, cols, widths), _markdown_separator(cols, widths)]
        lines.extend(_line(row, cols, widths) for row in body)
    else:
        border = "+" + "+".join("-" * (width + 2) for width in widths) + "+"
        lines = [border, _line(headers, cols, widths), border]
        lines.extend(_line(row, cols, widths) for row in body)
        if body:
            lines.append(border)
    return "\n".join(lines) + "\n"


def _normalize_columns(columns: Sequence[Column | str]) -> list[Column]:
    if isinstance(columns, (str, bytes)) or not isinstance(columns, Sequence):
        raise ValueError("columns must be a sequence of Column or str")
    if not columns:
        raise ValueError("columns must not be empty")
    cols: list[Column] = []
    for column in columns:
        if isinstance(column, str):
            column = Column(column)
        elif not isinstance(column, Column):
            raise ValueError(f"column must be a Column or str, got {column!r}")
        cols.append(column)
    seen: set[str] = set()
    for col in cols:
        if col.key in seen:
            raise ValueError(f"duplicate column key: {col.key!r}")
        seen.add(col.key)
    return cols


def _validate_sort_by(sort_by: Sequence[str], keys: list[str]) -> list[str]:
    if isinstance(sort_by, (str, bytes)) or not isinstance(sort_by, Sequence):
        raise ValueError("sort_by must be a sequence of column keys")
    result: list[str] = []
    for key in sort_by:
        if key not in keys:
            raise ValueError(f"sort_by key is not a column: {key!r}")
        if key in result:
            raise ValueError(f"duplicate sort_by key: {key!r}")
        result.append(key)
    return result


def _check_cell(value: object, index: int, key: str) -> Cell:
    where = f"record {index} column {key!r}"
    if value is None or isinstance(value, int):
        return value  # type: ignore[return-value]
    if isinstance(value, str):
        return _clean(value, where)
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"{where}: float must be finite, got {value!r}")
        return value
    raise TypeError(f"{where}: unsupported cell type {type(value).__name__}")


def _to_text(value: str | int | float | bool) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, str):
        return value
    return repr(value)


def _clean(text: str, where: str) -> str:
    text = _LINE_BREAK.sub(" ", text)
    if _CONTROL.search(text):
        raise ValueError(f"{where}: control characters are not allowed in {text!r}")
    return text


def _render(text: str, col: Column, markdown: bool) -> str:
    if col.max_width is not None and len(text) > col.max_width:
        if col.max_width > len(ELLIPSIS):
            text = text[: col.max_width - len(ELLIPSIS)] + ELLIPSIS
        else:
            text = text[: col.max_width]
    if markdown:
        text = text.replace("\\", "\\\\").replace("|", "\\|")
    return text


def _sort_key(value: Cell) -> tuple[int, float, str]:
    if value is None:
        return (2, 0.0, "")
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return (0, value, "")
    return (1, 0.0, _to_text(value))


def _pad(text: str, align: str, width: int) -> str:
    if align == "right":
        return text.rjust(width)
    if align == "center":
        return text.center(width)
    return text.ljust(width)


def _line(cells: list[str], cols: list[Column], widths: list[int]) -> str:
    padded = [_pad(cell, col.align, width) for cell, col, width in zip(cells, cols, widths)]
    return "| " + " | ".join(padded) + " |"


def _markdown_separator(cols: list[Column], widths: list[int]) -> str:
    parts = []
    for col, width in zip(cols, widths):
        if col.align == "left":
            parts.append(":" + "-" * (width - 1))
        elif col.align == "right":
            parts.append("-" * (width - 1) + ":")
        else:
            parts.append(":" + "-" * (width - 2) + ":")
    return "| " + " | ".join(parts) + " |"
