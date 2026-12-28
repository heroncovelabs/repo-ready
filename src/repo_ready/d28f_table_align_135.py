"""Format structured records into deterministic ASCII or Markdown tables.

Pure standard library.  A table is described by a sequence of :class:`Column`
definitions and a sequence of records.  Each record is a mapping from column
key to value, or a sequence of values in column order.

- Column alignment: ``"left"``, ``"right"`` or ``"center"``.
- Truncation: a cell wider than ``max_width`` is cut and ends in ``...``.
- Escaping: Markdown output escapes ``|`` and ``\\``; newlines in any cell
  become spaces in both formats so each record stays on one line.

Values are rendered with :func:`str`; ``None`` renders as an empty cell.
Output is deterministic: rows keep the order of the input records, and
columns keep the order of the column definitions.

:func:`render_ascii_table` draws a ``+---+`` grid; :func:`render_markdown_table`
draws a GitHub-flavoured Markdown table with an alignment row.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

__all__ = [
    "ALIGNMENTS",
    "Column",
    "render_ascii_table",
    "render_markdown_table",
    "format_cell",
]

ALIGNMENTS = ("left", "right", "center")

ELLIPSIS = "..."


@dataclass(frozen=True)
class Column:
    """One table column.

    ``key`` selects the value from mapping records; ``header`` is the title
    shown in the first row; ``align`` is one of :data:`ALIGNMENTS`;
    ``max_width`` (``None`` for unlimited) truncates longer cells.
    """

    key: str
    header: str = ""
    align: str = "left"
    max_width: int | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.key, str) or not self.key:
            raise ValueError("column key must be a non-empty string")
        if not isinstance(self.header, str):
            raise ValueError("column header must be a string")
        if self.align not in ALIGNMENTS:
            raise ValueError(
                f"column align must be one of {ALIGNMENTS}, got {self.align!r}"
            )
        if self.max_width is not None:
            if isinstance(self.max_width, bool) or not isinstance(self.max_width, int):
                raise ValueError("column max_width must be an int or None")
            if self.max_width < len(ELLIPSIS) + 1:
                raise ValueError(
                    f"column max_width must be at least {len(ELLIPSIS) + 1}"
                )


def _flatten(text: str) -> str:
    return " ".join(text.replace("\r", "\n").split("\n")) if text else text


def format_cell(value: Any, max_width: int | None = None) -> str:
    """Render one value as single-line text, truncated to ``max_width``."""
    if value is None:
        text = ""
    else:
        text = _flatten(str(value))
    if max_width is not None and len(text) > max_width:
        text = text[: max_width - len(ELLIPSIS)].rstrip() + ELLIPSIS
    return text


def _validate_columns(columns: Sequence[Column]) -> list[Column]:
    cols = list(columns)
    if not cols:
        raise ValueError("at least one column is required")
    for column in cols:
        if not isinstance(column, Column):
            raise ValueError(f"columns must be Column instances, got {column!r}")
    keys = [c.key for c in cols]
    if len(set(keys)) != len(keys):
        raise ValueError(f"duplicate column keys: {keys!r}")
    return cols


def _extract(record: Any, columns: list[Column], index: int) -> list[Any]:
    if isinstance(record, Mapping):
        missing = [c.key for c in columns if c.key not in record]
        if missing:
            raise ValueError(f"record {index} is missing keys: {missing!r}")
        return [record[c.key] for c in columns]
    if isinstance(record, (str, bytes)) or not isinstance(record, Sequence):
        raise ValueError(f"record {index} must be a mapping or a sequence")
    if len(record) != len(columns):
        raise ValueError(
            f"record {index} has {len(record)} values, expected {len(columns)}"
        )
    return list(record)


def _grid(columns: list[Column], records: Sequence[Any]) -> tuple[list[str], list[list[str]]]:
    headers = [c.header or c.key for c in columns]
    rows: list[list[str]] = []
    for index, record in enumerate(records):
        values = _extract(record, columns, index)
        rows.append(
            [format_cell(v, c.max_width) for v, c in zip(values, columns, strict=True)]
        )
    return headers, rows


def _pad(text: str, width: int, align: str) -> str:
    if align == "right":
        return text.rjust(width)
    if align == "center":
        return text.center(width)
    return text.ljust(width)


def _widths(headers: list[str], rows: list[list[str]]) -> list[int]:
    widths = [len(h) for h in headers]
    for row in rows:
        for i, cell in enumerate(row):
            widths[i] = max(widths[i], len(cell))
    return [max(w, 1) for w in widths]


def render_ascii_table(
    columns: Sequence[Column], records: Sequence[Any]
) -> str:
    """Render ``records`` as a ``+---+`` grid table with a header row.

    Returns the table without a trailing newline.  Raises :class:`ValueError`
    for invalid columns or malformed records.
    """
    cols = _validate_columns(columns)
    headers, rows = _grid(cols, list(records))
    widths = _widths(headers, rows)
    rule = "+" + "+".join("-" * (w + 2) for w in widths) + "+"

    def line(cells: list[str], aligns: list[str]) -> str:
        parts = [
            " " + _pad(cell, w, a) + " "
            for cell, w, a in zip(cells, widths, aligns, strict=True)
        ]
        return "|" + "|".join(parts) + "|"

    header_aligns = ["center"] * len(cols)
    out = [rule, line(headers, header_aligns), rule]
    out.extend(line(row, [c.align for c in cols]) for row in rows)
    out.append(rule)
    return "\n".join(out)


def _escape_markdown(text: str) -> str:
    return text.replace("\\", "\\\\").replace("|", "\\|")


def render_markdown_table(
    columns: Sequence[Column], records: Sequence[Any]
) -> str:
    """Render ``records`` as a Markdown table with an alignment row.

    Pipes and backslashes in cells are escaped.  Returns the table without a
    trailing newline.  Raises :class:`ValueError` for invalid columns or
    malformed records.
    """
    cols = _validate_columns(columns)
    headers, rows = _grid(cols, list(records))
    markers = {
        "left": ":---",
        "right": "---:",
        "center": ":---:",
    }
    header_line = "| " + " | ".join(_escape_markdown(h) for h in headers) + " |"
    align_line = "| " + " | ".join(markers[c.align] for c in cols) + " |"
    body = [
        "| " + " | ".join(_escape_markdown(cell) for cell in row) + " |" for row in rows
    ]
    return "\n".join([header_line, align_line, *body])
