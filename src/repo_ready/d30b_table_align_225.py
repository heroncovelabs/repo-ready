"""Deterministic ASCII and Markdown tables from structured records (variant d30b-225).

``format_table`` turns a sequence of mappings into a table.  Columns are either
given explicitly as :class:`Column` objects or inferred from the keys of the
first record.  Each column has an alignment (``left``, ``right`` or
``center``) and an optional ``max_width``; longer cells are cut and end in
:data:`TRUNCATION_MARKER`.

Validation is strict: every record must be a mapping holding exactly the
inferred keys (or at least every explicit column key), cell values must be
``str``, ``int``, ``float``, ``bool`` or ``None``, floats must be finite and
text must not contain control characters.  Markdown output escapes ``\\`` and
``|`` so cell content can never break the table structure.  Rows keep their
input order unless ``sort_by`` names a column, in which case a stable sort is
used.  Width is measured in code points.  Only the standard library is used.
"""

from __future__ import annotations

import math
import unicodedata
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

__all__ = [
    "ALIGNMENTS",
    "STYLES",
    "TRUNCATION_MARKER",
    "Align",
    "Cell",
    "Column",
    "Style",
    "format_table",
    "render_cell",
    "truncate",
]

Align = Literal["left", "right", "center"]
Style = Literal["ascii", "markdown"]
Cell = str | int | float | bool | None

ALIGNMENTS: tuple[str, ...] = ("left", "right", "center")
STYLES: tuple[str, ...] = ("ascii", "markdown")
TRUNCATION_MARKER = "..."
_MARKDOWN_MIN_WIDTH = 3


@dataclass(frozen=True)
class Column:
    """A table column: the record ``key`` to read, its header text and layout."""

    key: str
    header: str | None = None
    align: Align = "left"
    max_width: int | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.key, str) or not self.key:
            raise ValueError("column key must be a non-empty string")
        _check_text(self.key)
        if self.header is not None:
            if not isinstance(self.header, str):
                raise ValueError(f"column {self.key!r}: header must be a string")
            _check_text(self.header)
        if self.align not in ALIGNMENTS:
            raise ValueError(f"column {self.key!r}: align must be one of {', '.join(ALIGNMENTS)}")
        if self.max_width is not None:
            if isinstance(self.max_width, bool) or not isinstance(self.max_width, int):
                raise ValueError(f"column {self.key!r}: max_width must be an integer")
            if self.max_width < 1:
                raise ValueError(f"column {self.key!r}: max_width must be at least 1")

    @property
    def title(self) -> str:
        """The header text shown for this column (the key when no header is set)."""
        return self.key if self.header is None else self.header


def _check_text(text: str) -> None:
    for char in text:
        if unicodedata.category(char) in ("Cc", "Cs"):
            raise ValueError(f"text contains a control character: {char!r}")


def render_cell(value: object) -> str:
    """Return the display text of a single cell value.

    ``None`` becomes an empty string and booleans become ``true``/``false``.
    Raises ``ValueError`` for unsupported types, non-finite floats and text
    containing control characters.
    """
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"float cell values must be finite, got {value!r}")
        return repr(value)
    if isinstance(value, str):
        _check_text(value)
        return value
    raise ValueError(f"unsupported cell value type: {type(value).__name__}")


def truncate(text: str, width: int | None) -> str:
    """Cut ``text`` to at most ``width`` characters, ending in the marker when cut."""
    if width is not None and (isinstance(width, bool) or not isinstance(width, int) or width < 1):
        raise ValueError("width must be a positive integer or None")
    if width is None or len(text) <= width:
        return text
    if width <= len(TRUNCATION_MARKER):
        return text[:width]
    return text[: width - len(TRUNCATION_MARKER)] + TRUNCATION_MARKER


def _markdown_escape(text: str) -> str:
    return text.replace("\\", "\\\\").replace("|", "\\|")


def _pad(text: str, width: int, align: str) -> str:
    if align == "right":
        return text.rjust(width)
    if align == "center":
        return text.center(width)
    return text.ljust(width)


def _validate_records(records: object) -> list[Mapping[str, object]]:
    if isinstance(records, (str, bytes)) or not isinstance(records, Sequence):
        raise ValueError("records must be a sequence of mappings")
    result: list[Mapping[str, object]] = []
    for index, record in enumerate(records):
        if not isinstance(record, Mapping):
            raise ValueError(f"record {index} is not a mapping")
        for key in record:
            if not isinstance(key, str) or not key:
                raise ValueError(f"record {index} has a key that is not a non-empty string: {key!r}")
        result.append(record)
    return result


def _resolve_columns(
    records: list[Mapping[str, object]], columns: Sequence[Column] | None
) -> list[Column]:
    if columns is None:
        if not records:
            return []
        keys = list(records[0])
        if not keys:
            raise ValueError("record 0 has no keys to infer columns from")
        for index, record in enumerate(records[1:], start=1):
            if set(record) != set(keys):
                raise ValueError(f"record {index} keys differ from record 0")
        return [Column(key) for key in keys]

    if isinstance(columns, (str, bytes)) or not isinstance(columns, Sequence):
        raise ValueError("columns must be a sequence of Column objects")
    if not columns:
        raise ValueError("columns must not be empty")
    seen: set[str] = set()
    for column in columns:
        if not isinstance(column, Column):
            raise ValueError("columns must contain only Column objects")
        if column.key in seen:
            raise ValueError(f"duplicate column key: {column.key!r}")
        seen.add(column.key)
    for index, record in enumerate(records):
        missing = [column.key for column in columns if column.key not in record]
        if missing:
            raise ValueError(f"record {index} is missing column(s): {', '.join(missing)}")
    return list(columns)


def _sort_key(value: object) -> tuple[int, object]:
    # None sorts last; the caller guarantees all other values share one kind.
    if value is None:
        return (1, 0)
    return (0, value)


def _value_kind(value: object) -> str:
    if isinstance(value, bool):
        return "bool"
    if isinstance(value, (int, float)):
        return "number"
    return "str"


def _sorted(records: list[Mapping[str, object]], key: str) -> list[Mapping[str, object]]:
    kinds = {_value_kind(record[key]) for record in records if record[key] is not None}
    if len(kinds) > 1:
        raise ValueError(f"cannot sort by {key!r}: values mix {', '.join(sorted(kinds))}")
    return sorted(records, key=lambda record: _sort_key(record[key]))


def format_table(
    records: Sequence[Mapping[str, Cell]],
    columns: Sequence[Column] | None = None,
    *,
    style: Style = "ascii",
    sort_by: str | None = None,
) -> str:
    """Render ``records`` as an ASCII or Markdown table without a trailing newline.

    With no columns and no records the result is an empty string; with
    explicit columns and no records only the header is rendered.  Raises
    ``ValueError`` for malformed records, columns, styles or sort keys.
    """
    if style not in STYLES:
        raise ValueError(f"style must be one of {', '.join(STYLES)}")
    rows = _validate_records(records)
    cols = _resolve_columns(rows, columns)
    if not cols:
        return ""
    if sort_by is not None:
        if sort_by not in {column.key for column in cols}:
            raise ValueError(f"sort_by {sort_by!r} is not a column key")
        rows = _sorted(rows, sort_by)

    escape = _markdown_escape if style == "markdown" else (lambda text: text)
    header = [escape(truncate(column.title, column.max_width)) for column in cols]
    body = [
        [escape(truncate(render_cell(row[column.key]), column.max_width)) for column in cols]
        for row in rows
    ]
    minimum = _MARKDOWN_MIN_WIDTH if style == "markdown" else 1
    widths = [
        max([minimum, len(header[i])] + [len(line[i]) for line in body]) for i in range(len(cols))
    ]

    def line(cells: list[str]) -> str:
        padded = [_pad(cell, widths[i], cols[i].align) for i, cell in enumerate(cells)]
        return "| " + " | ".join(padded) + " |"

    if style == "markdown":
        separators = []
        for column, width in zip(cols, widths):
            if column.align == "right":
                separators.append("-" * (width - 1) + ":")
            elif column.align == "center":
                separators.append(":" + "-" * (width - 2) + ":")
            else:
                separators.append(":" + "-" * (width - 1))
        lines = [line(header), "| " + " | ".join(separators) + " |"]
        lines.extend(line(cells) for cells in body)
        return "\n".join(lines)

    border = "+" + "+".join("-" * (width + 2) for width in widths) + "+"
    lines = [border, line(header), border]
    if body:
        lines.extend(line(cells) for cells in body)
        lines.append(border)
    return "\n".join(lines)
