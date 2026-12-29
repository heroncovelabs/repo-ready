"""Format structured records as deterministic ASCII/Markdown tables.

Pure standard library.  :func:`format_table` takes records as mappings and a
sequence of :class:`Column` specifications and returns a GitHub-flavoured
Markdown table in which every column is padded to its widest cell:

- each :class:`Column` selects a record ``key``, an optional ``header``
  (defaults to the key), an ``align`` of ``"left"``, ``"right"`` or
  ``"center"``, and an optional ``max_width`` that truncates longer cells
  with an ellipsis;
- cell values must be ``str``, ``int``, ``float``, ``bool`` or ``None``
  (``None`` renders as an empty cell), so the output never depends on object
  reprs;
- ``|`` and ``\\`` are escaped and line breaks are flattened to spaces so a
  value cannot break the table structure;
- rows keep their input order unless ``sort_by`` names a column, in which
  case a stable sort on the rendered text is applied, with empty cells last.

``max_width`` counts characters of the source text before escaping.
Output has no trailing newline.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

__all__ = [
    "ALIGNMENTS",
    "DEFAULT_ELLIPSIS",
    "Column",
    "escape_cell",
    "format_table",
    "truncate_text",
]

#: Accepted values for :attr:`Column.align`.
ALIGNMENTS = ("left", "right", "center")

#: Marker appended to truncated text.
DEFAULT_ELLIPSIS = "..."

_MIN_WIDTH = 3  # the narrowest Markdown separator is ``:-:``


def _check_max_width(value: object) -> None:
    if value is None:
        return
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError("max_width must be an int or None")
    if value < 1:
        raise ValueError("max_width must be at least 1")


@dataclass(frozen=True)
class Column:
    """One table column: the record ``key`` it shows and how it is laid out."""

    key: str
    header: str | None = None
    align: str = "left"
    max_width: int | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.key, str) or not self.key:
            raise ValueError("column key must be a non-empty string")
        if self.header is not None and not isinstance(self.header, str):
            raise TypeError("column header must be a string or None")
        if self.align not in ALIGNMENTS:
            raise ValueError(f"unknown alignment: {self.align!r}")
        _check_max_width(self.max_width)

    @property
    def title(self) -> str:
        """Header text shown above the column."""
        return self.key if self.header is None else self.header


def escape_cell(text: str) -> str:
    """Escape ``text`` for use inside a Markdown table cell.

    Backslashes and pipes are escaped, and line breaks become single spaces.
    """
    if not isinstance(text, str):
        raise TypeError("cell text must be a string")
    flat = text.replace("\r\n", " ").replace("\r", " ").replace("\n", " ")
    return flat.replace("\\", "\\\\").replace("|", "\\|")


def truncate_text(text: str, max_width: int, ellipsis: str = DEFAULT_ELLIPSIS) -> str:
    """Return ``text`` cut to at most ``max_width`` characters.

    When truncation happens the ellipsis is kept at the end, if it fits.
    """
    if not isinstance(text, str):
        raise TypeError("text must be a string")
    if not isinstance(ellipsis, str):
        raise TypeError("ellipsis must be a string")
    if max_width is None:
        raise TypeError("max_width must be an int")
    _check_max_width(max_width)
    if len(text) <= max_width:
        return text
    if len(ellipsis) >= max_width:
        return text[:max_width]
    return text[: max_width - len(ellipsis)] + ellipsis


def _cell_text(value: object) -> str:
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, str):
        return value
    if isinstance(value, (int, float)):
        return str(value)
    raise TypeError(f"unsupported cell value type: {type(value).__name__}")


def _render_cell(value: object, column: Column, ellipsis: str) -> str:
    text = _cell_text(value)
    if column.max_width is not None:
        text = truncate_text(text, column.max_width, ellipsis)
    return escape_cell(text)


def _pad(text: str, width: int, align: str) -> str:
    gap = width - len(text)
    if align == "right":
        return " " * gap + text
    if align == "center":
        left = gap // 2
        return " " * left + text + " " * (gap - left)
    return text + " " * gap


def _separator(width: int, align: str) -> str:
    if align == "right":
        return "-" * (width - 1) + ":"
    if align == "center":
        return ":" + "-" * (width - 2) + ":"
    return ":" + "-" * (width - 1)


def _validate_columns(columns: object) -> tuple[Column, ...]:
    if isinstance(columns, (str, bytes, Mapping)) or not isinstance(columns, Sequence):
        raise TypeError("columns must be a sequence of Column")
    cols = tuple(columns)
    if not cols:
        raise ValueError("at least one column is required")
    for column in cols:
        if not isinstance(column, Column):
            raise TypeError("columns must contain only Column instances")
    keys = [column.key for column in cols]
    if len(set(keys)) != len(keys):
        raise ValueError("column keys must be unique")
    return cols


def format_table(
    records: Sequence[Mapping[str, Any]],
    columns: Sequence[Column],
    *,
    sort_by: str | None = None,
    ellipsis: str = DEFAULT_ELLIPSIS,
) -> str:
    """Render ``records`` as a Markdown table with aligned columns.

    ``records`` must be a sequence of mappings that each contain every
    ``Column.key``; extra keys are ignored.  ``sort_by`` names a column key to
    order rows by (stable, empty cells last).  Raises ``TypeError`` for wrong
    types and ``ValueError`` for empty or inconsistent specifications.
    """
    if isinstance(records, (str, bytes, Mapping)) or not isinstance(records, Sequence):
        raise TypeError("records must be a sequence of mappings")
    if not isinstance(ellipsis, str):
        raise TypeError("ellipsis must be a string")
    cols = _validate_columns(columns)
    if sort_by is not None and sort_by not in {column.key for column in cols}:
        raise ValueError(f"sort_by {sort_by!r} is not a column key")

    rows: list[list[str]] = []
    raw_rows: list[Mapping[str, Any]] = []
    for index, record in enumerate(records):
        if not isinstance(record, Mapping):
            raise TypeError(f"record {index} must be a mapping")
        for column in cols:
            if column.key not in record:
                raise ValueError(f"record {index} is missing key {column.key!r}")
        raw_rows.append(record)
        rows.append([_render_cell(record[c.key], c, ellipsis) for c in cols])

    if sort_by is not None:
        position = next(i for i, c in enumerate(cols) if c.key == sort_by)
        order = sorted(
            range(len(rows)),
            key=lambda i: (raw_rows[i][sort_by] is None, rows[i][position]),
        )
        rows = [rows[i] for i in order]

    titles = [_render_cell(c.title, c, ellipsis) for c in cols]
    widths = [
        max([_MIN_WIDTH, len(titles[i])] + [len(row[i]) for row in rows])
        for i in range(len(cols))
    ]

    def line(cells: Sequence[str]) -> str:
        padded = [_pad(cell, widths[i], cols[i].align) for i, cell in enumerate(cells)]
        return "| " + " | ".join(padded) + " |"

    lines = [line(titles)]
    lines.append(
        "| "
        + " | ".join(_separator(widths[i], c.align) for i, c in enumerate(cols))
        + " |"
    )
    lines.extend(line(row) for row in rows)
    return "\n".join(lines)
