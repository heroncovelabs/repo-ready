"""Format structured records as deterministic ASCII or Markdown tables.

Pure standard library.  :func:`format_table` takes an iterable of mappings
(records) and a sequence of :class:`Column` definitions, and renders one row
per record:

- ``style="markdown"`` emits a GitHub-flavoured pipe table whose separator row
  encodes the alignment (``:---``, ``---:``, ``:---:``);
- ``style="ascii"`` emits a ``+---+`` bordered grid.

Cell values may be ``str``, ``int``, ``float`` (finite only), ``bool`` or
``None`` (rendered empty).  Every record must provide every column key; extra
keys are ignored.  Control characters are replaced by spaces, and in Markdown
backslashes and pipes are escaped so a cell can never break the table.  A
column's ``max_width`` truncates the cell text (before escaping) and marks the
cut with ``...``.  Rows keep their input order unless ``sort_by`` names
columns to sort on; sorting is stable, places ``None`` first, then numbers,
then strings, so the output is deterministic.  Widths count code points.
"""

from __future__ import annotations

import math
import unicodedata
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass

__all__ = [
    "ALIGNMENTS",
    "STYLES",
    "Column",
    "format_table",
]

#: Supported cell alignments.
ALIGNMENTS = ("left", "right", "center")

#: Supported output styles.
STYLES = ("markdown", "ascii")

ELLIPSIS = "..."

# Markdown separator cells need room for ``:-:``.
_MARKDOWN_MIN_WIDTH = 3

# Unicode categories replaced by a space: control characters (C0, DEL, C1)
# and the line/paragraph separators, any of which could split a row.
_BREAKING = frozenset({"Cc", "Zl", "Zp"})

CellValue = str | int | float | bool | None


@dataclass(frozen=True)
class Column:
    """One table column: the record ``key`` it reads and how to show it."""

    key: str
    header: str | None = None
    align: str = "left"
    max_width: int | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.key, str) or not self.key.strip():
            raise ValueError("column key must be a non-empty string")
        if self.header is not None and not isinstance(self.header, str):
            raise TypeError(f"column {self.key!r}: header must be a string or None")
        if self.align not in ALIGNMENTS:
            raise ValueError(
                f"column {self.key!r}: align must be one of {', '.join(ALIGNMENTS)}"
            )
        if self.max_width is not None:
            if isinstance(self.max_width, bool) or not isinstance(self.max_width, int):
                raise TypeError(f"column {self.key!r}: max_width must be an int or None")
            if self.max_width < 1:
                raise ValueError(f"column {self.key!r}: max_width must be at least 1")

    @property
    def title(self) -> str:
        """The header text, defaulting to the key."""
        return self.key if self.header is None else self.header


def format_table(
    records: Iterable[Mapping[str, CellValue]],
    columns: Sequence[Column | str],
    *,
    style: str = "markdown",
    sort_by: Sequence[str] = (),
    descending: bool = False,
) -> str:
    """Render ``records`` as a table; lines are joined by ``\\n`` with no trailing newline.

    ``columns`` entries may be :class:`Column` objects or bare keys.  Raises
    :class:`TypeError` for wrongly typed arguments, records or cell values and
    :class:`ValueError` for invalid options or records missing a column.
    """
    if style not in STYLES:
        raise ValueError(f"style must be one of {', '.join(STYLES)}")
    if not isinstance(descending, bool):
        raise TypeError("descending must be a bool")
    cols = _normalize_columns(columns)
    keys = [col.key for col in cols]
    sort_keys = _normalize_sort_by(sort_by, keys)
    rows = _validate_records(records, keys)

    if sort_keys:
        rows.sort(
            key=lambda row: tuple(_sort_key(row[key]) for key in sort_keys),
            reverse=descending,
        )

    markdown = style == "markdown"
    header = [_cell_text(col.title, col, markdown) for col in cols]
    body = [[_cell_text(row[col.key], col, markdown) for col in cols] for row in rows]

    min_width = _MARKDOWN_MIN_WIDTH if markdown else 1
    widths = [
        max([min_width, len(header[i])] + [len(line[i]) for line in body])
        for i in range(len(cols))
    ]
    aligns = [col.align for col in cols]

    if markdown:
        lines = [_row_line(header, widths, aligns)]
        lines.append(
            "| " + " | ".join(_markdown_rule(w, a) for w, a in zip(widths, aligns)) + " |"
        )
        lines.extend(_row_line(line, widths, aligns) for line in body)
        return "\n".join(lines)

    border = "+" + "+".join("-" * (w + 2) for w in widths) + "+"
    lines = [border, _row_line(header, widths, aligns), border]
    if body:
        lines.extend(_row_line(line, widths, aligns) for line in body)
        lines.append(border)
    return "\n".join(lines)


def _normalize_columns(columns: Sequence[Column | str]) -> list[Column]:
    if isinstance(columns, (str, bytes)) or not isinstance(columns, Sequence):
        raise TypeError("columns must be a sequence of Column objects or keys")
    if not columns:
        raise ValueError("at least one column is required")
    cols: list[Column] = []
    for entry in columns:
        if isinstance(entry, str):
            entry = Column(entry)
        elif not isinstance(entry, Column):
            raise TypeError("columns must contain only Column objects or keys")
        cols.append(entry)
    seen: set[str] = set()
    for col in cols:
        if col.key in seen:
            raise ValueError(f"duplicate column key {col.key!r}")
        seen.add(col.key)
    return cols


def _normalize_sort_by(sort_by: Sequence[str], keys: list[str]) -> list[str]:
    if isinstance(sort_by, (str, bytes)) or not isinstance(sort_by, Sequence):
        raise TypeError("sort_by must be a sequence of column keys")
    result: list[str] = []
    for key in sort_by:
        if not isinstance(key, str):
            raise TypeError("sort_by must contain only column keys")
        if key not in keys:
            raise ValueError(f"sort_by key {key!r} is not a column")
        if key in result:
            raise ValueError(f"duplicate sort_by key {key!r}")
        result.append(key)
    return result


def _validate_records(
    records: Iterable[Mapping[str, CellValue]], keys: list[str]
) -> list[Mapping[str, CellValue]]:
    if isinstance(records, (str, bytes, Mapping)) or not isinstance(records, Iterable):
        raise TypeError("records must be an iterable of mappings")
    rows: list[Mapping[str, CellValue]] = []
    for index, record in enumerate(records):
        if not isinstance(record, Mapping):
            raise TypeError(f"record {index} is not a mapping")
        for key in keys:
            if key not in record:
                raise ValueError(f"record {index} is missing column {key!r}")
            value = record[key]
            if value is not None and not isinstance(value, (str, int, float)):
                raise TypeError(
                    f"record {index}, column {key!r}: unsupported value type "
                    f"{type(value).__name__}"
                )
            if isinstance(value, float) and not math.isfinite(value):
                raise ValueError(f"record {index}, column {key!r}: value must be finite")
        rows.append(record)
    return rows


def _sort_key(value: CellValue) -> tuple[int, int | float | str]:
    if value is None:
        return (0, 0)
    if isinstance(value, str):
        return (2, value)
    return (1, value)


def _cell_text(value: CellValue, column: Column, markdown: bool) -> str:
    if value is None:
        text = ""
    elif isinstance(value, bool):
        text = "true" if value else "false"
    else:
        text = str(value)
    text = "".join(" " if unicodedata.category(ch) in _BREAKING else ch for ch in text)
    if column.max_width is not None and len(text) > column.max_width:
        if column.max_width > len(ELLIPSIS):
            text = text[: column.max_width - len(ELLIPSIS)] + ELLIPSIS
        else:
            text = text[: column.max_width]
    if markdown:
        text = text.replace("\\", "\\\\").replace("|", "\\|")
    return text


def _pad(text: str, width: int, align: str) -> str:
    gap = width - len(text)
    if align == "right":
        return " " * gap + text
    if align == "center":
        left = gap // 2
        return " " * left + text + " " * (gap - left)
    return text + " " * gap


def _row_line(cells: list[str], widths: list[int], aligns: list[str]) -> str:
    padded = (_pad(c, w, a) for c, w, a in zip(cells, widths, aligns))
    return "| " + " | ".join(padded) + " |"


def _markdown_rule(width: int, align: str) -> str:
    if align == "right":
        return "-" * (width - 1) + ":"
    if align == "center":
        return ":" + "-" * (width - 2) + ":"
    return ":" + "-" * (width - 1)
