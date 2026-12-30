"""Format structured records into deterministic ASCII or Markdown tables.

Pure standard library.  :func:`render_table` takes an iterable of mappings and
a sequence of columns (plain keys or :class:`Column` objects) and returns the
table as text ending in a newline.

- Cell values may be ``str``, ``int``, ``float`` (finite), ``bool`` or
  ``None``; ``None`` renders as ``null_text``.  Any other type is rejected.
- Every record must be a mapping holding every column key; extra keys are
  ignored.
- Backslashes and control characters are escaped (``\\n``, ``\\t``, ``\\x07``)
  so each record stays on one line; Markdown also escapes ``|``.
- A column's ``max_width`` truncates longer cells (header included) with
  ``...``, never splitting an escape sequence.  Widths count code points.
- Rows keep input order unless ``sort_by`` names columns to sort on; the sort
  is stable, numbers come before strings and ``None`` sorts last.

Invalid arguments raise :class:`ValueError`.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass

__all__ = [
    "ALIGNMENTS",
    "STYLES",
    "Column",
    "render_table",
]

ALIGNMENTS = ("left", "right", "center")
STYLES = ("markdown", "ascii")

ELLIPSIS = "..."

_ESCAPES = {"\\": "\\\\", "\n": "\\n", "\r": "\\r", "\t": "\\t"}

# Markdown needs at least three dashes in a separator cell.
_MIN_WIDTH = {"markdown": 3, "ascii": 1}


@dataclass(frozen=True)
class Column:
    """One table column: the record ``key`` it shows and how to lay it out."""

    key: str
    header: str | None = None
    align: str = "left"
    max_width: int | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.key, str) or not self.key.strip():
            raise ValueError(f"column key must be a non-empty string, got {self.key!r}")
        if self.header is not None and (not isinstance(self.header, str) or not self.header.strip()):
            raise ValueError(f"column header must be a non-empty string or None, got {self.header!r}")
        if self.align not in ALIGNMENTS:
            raise ValueError(f"column align must be one of {ALIGNMENTS}, got {self.align!r}")
        if self.max_width is not None and (
            not isinstance(self.max_width, int) or isinstance(self.max_width, bool) or self.max_width < 1
        ):
            raise ValueError(f"column max_width must be a positive integer or None, got {self.max_width!r}")

    @property
    def title(self) -> str:
        """The header text, defaulting to the key."""
        return self.key if self.header is None else self.header


def render_table(
    records: Iterable[Mapping[str, object]],
    columns: Sequence[Column | str],
    *,
    style: str = "markdown",
    sort_by: Sequence[str] = (),
    null_text: str = "",
) -> str:
    """Render ``records`` as a ``style`` table with one row per record."""
    if style not in STYLES:
        raise ValueError(f"style must be one of {STYLES}, got {style!r}")
    if not isinstance(null_text, str):
        raise ValueError(f"null_text must be a string, got {null_text!r}")
    cols = _normalize_columns(columns)
    sort_keys = _normalize_sort_by(sort_by, cols)

    rows = [_extract_row(index, record, cols) for index, record in enumerate(_iter_records(records))]
    for key in reversed(sort_keys):
        position = [col.key for col in cols].index(key)
        rows.sort(key=lambda row: _sort_key(row[position]))

    header = [_fit(_escape(col.title, style), col.max_width) for col in cols]
    body = [
        [_fit(_escape(_stringify(value, null_text), style), col.max_width) for value, col in zip(row, cols)]
        for row in rows
    ]
    widths = [
        max([_MIN_WIDTH[style], len(header[i])] + [len(cells[i]) for cells in body]) for i in range(len(cols))
    ]

    if style == "markdown":
        lines = [_line(header, cols, widths), _markdown_separator(cols, widths)]
        lines += [_line(cells, cols, widths) for cells in body]
    else:
        border = "+" + "+".join("-" * (width + 2) for width in widths) + "+"
        lines = [border, _line(header, cols, widths), border]
        lines += [_line(cells, cols, widths) for cells in body]
        lines.append(border)
    return "\n".join(lines) + "\n"


def _normalize_columns(columns: Sequence[Column | str]) -> list[Column]:
    if isinstance(columns, str) or not isinstance(columns, Sequence):
        raise ValueError(f"columns must be a sequence of Column or str, got {columns!r}")
    if not columns:
        raise ValueError("columns must not be empty")
    cols: list[Column] = []
    for column in columns:
        if isinstance(column, str):
            column = Column(column)
        elif not isinstance(column, Column):
            raise ValueError(f"column must be a Column or str, got {column!r}")
        if any(existing.key == column.key for existing in cols):
            raise ValueError(f"duplicate column key {column.key!r}")
        cols.append(column)
    return cols


def _normalize_sort_by(sort_by: Sequence[str], cols: list[Column]) -> list[str]:
    if isinstance(sort_by, str) or not isinstance(sort_by, Sequence):
        raise ValueError(f"sort_by must be a sequence of column keys, got {sort_by!r}")
    known = {col.key for col in cols}
    keys: list[str] = []
    for key in sort_by:
        if not isinstance(key, str) or key not in known:
            raise ValueError(f"sort_by key {key!r} is not a column key")
        if key in keys:
            raise ValueError(f"duplicate sort_by key {key!r}")
        keys.append(key)
    return keys


def _iter_records(records: Iterable[Mapping[str, object]]) -> Iterable[Mapping[str, object]]:
    if isinstance(records, (str, bytes, Mapping)) or not isinstance(records, Iterable):
        raise ValueError(f"records must be an iterable of mappings, got {records!r}")
    return records


def _extract_row(index: int, record: object, cols: list[Column]) -> list[object]:
    if not isinstance(record, Mapping):
        raise ValueError(f"record {index} must be a mapping, got {record!r}")
    row: list[object] = []
    for col in cols:
        if col.key not in record:
            raise ValueError(f"record {index} is missing key {col.key!r}")
        value = record[col.key]
        if value is not None and not isinstance(value, (str, int, float)):
            raise ValueError(f"record {index} key {col.key!r} has unsupported value {value!r}")
        if isinstance(value, float) and not math.isfinite(value):
            raise ValueError(f"record {index} key {col.key!r} has non-finite value {value!r}")
        row.append(value)
    return row


def _sort_key(value: object) -> tuple[int, float | str]:
    if value is None:
        return (2, "")
    if isinstance(value, str):
        return (1, value)
    return (0, value)  # type: ignore[return-value]


def _stringify(value: object, null_text: str) -> str:
    if value is None:
        return null_text
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float):
        return repr(value)
    return str(value)


def _escape(text: str, style: str) -> list[str]:
    """Split ``text`` into escaped tokens, one per source character."""
    tokens = []
    for char in text:
        if char in _ESCAPES:
            tokens.append(_ESCAPES[char])
        elif ord(char) < 0x20 or ord(char) == 0x7F:
            tokens.append(f"\\x{ord(char):02x}")
        elif char == "|" and style == "markdown":
            tokens.append("\\|")
        else:
            tokens.append(char)
    return tokens


def _fit(tokens: list[str], max_width: int | None) -> str:
    """Join ``tokens``, truncating to ``max_width`` without splitting a token."""
    text = "".join(tokens)
    if max_width is None or len(text) <= max_width:
        return text
    marker = ELLIPSIS if max_width > len(ELLIPSIS) else ""
    budget = max_width - len(marker)
    kept: list[str] = []
    used = 0
    for token in tokens:
        if used + len(token) > budget:
            break
        kept.append(token)
        used += len(token)
    return "".join(kept) + marker


def _pad(text: str, width: int, align: str) -> str:
    gap = width - len(text)
    if align == "right":
        return " " * gap + text
    if align == "center":
        left = gap // 2
        return " " * left + text + " " * (gap - left)
    return text + " " * gap


def _line(cells: list[str], cols: list[Column], widths: list[int]) -> str:
    padded = (_pad(cell, width, col.align) for cell, col, width in zip(cells, cols, widths))
    return "| " + " | ".join(padded) + " |"


def _markdown_separator(cols: list[Column], widths: list[int]) -> str:
    parts = []
    for col, width in zip(cols, widths):
        if col.align == "right":
            parts.append("-" * (width - 1) + ":")
        elif col.align == "center":
            parts.append(":" + "-" * (width - 2) + ":")
        else:
            parts.append(":" + "-" * (width - 1))
    return "| " + " | ".join(parts) + " |"
