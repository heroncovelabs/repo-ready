"""Deterministic ASCII/Markdown tables from structured records (variant d30b-045).

``render_table`` turns a sequence of mappings into a text table.  Each
:class:`Column` names the record key to read, an optional header, an alignment
(``left``, ``right`` or ``center``) and an optional maximum width; longer text
is cut and ends in :data:`ELLIPSIS`.

Cell values may be ``None`` (rendered empty), ``str``, ``bool`` (``true`` /
``false``), ``int`` or finite ``float`` (``repr``).  Anything else, missing
keys, non-string keys and non-mapping records are rejected with
:class:`TableError` instead of being guessed at.

Escaping keeps every cell on one line and unambiguous: a backslash becomes
``\\\\``, newline, carriage return and tab become ``\\n``, ``\\r`` and ``\\t``,
and the Markdown style also escapes ``|`` as ``\\|``.  Other control
characters are rejected.  Truncation applies to the text before escaping, so
an escape sequence is never split.

Rows keep their input order unless ``sort_by`` is given; sorting is stable
and uses a total order (``None`` < numbers < booleans < strings), so identical
input always yields identical output.  Widths are measured in code points.
Only the standard library is used.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Union

__all__ = [
    "ALIGNMENTS",
    "ELLIPSIS",
    "MAX_WIDTH",
    "MIN_WIDTH",
    "STYLES",
    "CellValue",
    "Column",
    "TableError",
    "escape_cell",
    "format_value",
    "render_table",
    "truncate",
]

CellValue = Union[None, str, bool, int, float]

ALIGNMENTS = ("left", "right", "center")
STYLES = ("ascii", "markdown")
ELLIPSIS = "..."
MIN_WIDTH = len(ELLIPSIS) + 1
MAX_WIDTH = 1000
MARKDOWN_MIN_RULE = 3

_ESCAPES = {"\\": "\\\\", "\n": "\\n", "\r": "\\r", "\t": "\\t"}


class TableError(ValueError):
    """Raised when columns, records or options are malformed."""


def _is_control(char: str) -> bool:
    code = ord(char)
    return code < 0x20 or 0x7F <= code < 0xA0


def _check_text(text: str, what: str) -> None:
    for char in text:
        if _is_control(char) and char not in _ESCAPES:
            raise TableError(f"{what} contains control character {char!r}")


@dataclass(frozen=True)
class Column:
    """One table column: the record ``key`` plus how to display it."""

    key: str
    header: str | None = None
    align: str = "left"
    max_width: int | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.key, str) or not self.key:
            raise TableError("column key must be a non-empty string")
        _check_text(self.key, "column key")
        if self.header is not None:
            if not isinstance(self.header, str):
                raise TableError(f"header of column {self.key!r} must be a string")
            _check_text(self.header, "column header")
        if self.align not in ALIGNMENTS:
            raise TableError(
                f"align of column {self.key!r} must be one of {', '.join(ALIGNMENTS)}"
            )
        if self.max_width is not None:
            if isinstance(self.max_width, bool) or not isinstance(self.max_width, int):
                raise TableError(f"max_width of column {self.key!r} must be an integer")
            if not MIN_WIDTH <= self.max_width <= MAX_WIDTH:
                raise TableError(
                    f"max_width of column {self.key!r} must be between "
                    f"{MIN_WIDTH} and {MAX_WIDTH}"
                )

    @property
    def title(self) -> str:
        """The header text, defaulting to the key."""
        return self.key if self.header is None else self.header


def format_value(value: CellValue) -> str:
    """Return the plain text for a cell value, rejecting unsupported types."""
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        if not math.isfinite(value):
            raise TableError(f"float cell value must be finite, got {value!r}")
        return repr(value)
    if isinstance(value, str):
        _check_text(value, "cell value")
        return value
    raise TableError(f"unsupported cell value type {type(value).__name__}")


def truncate(text: str, max_width: int | None) -> str:
    """Cut ``text`` to ``max_width`` code points, ending in :data:`ELLIPSIS`."""
    if max_width is None or len(text) <= max_width:
        return text
    return text[: max_width - len(ELLIPSIS)] + ELLIPSIS


def escape_cell(text: str, style: str) -> str:
    """Escape ``text`` so it stays on one line inside a table of ``style``."""
    if style not in STYLES:
        raise TableError(f"style must be one of {', '.join(STYLES)}")
    _check_text(text, "cell text")
    escaped = "".join(_ESCAPES.get(char, char) for char in text)
    if style == "markdown":
        escaped = escaped.replace("|", "\\|")
    return escaped


def _sort_key(value: CellValue) -> tuple[int, CellValue]:
    if value is None:
        return (0, 0)
    if isinstance(value, bool):
        return (2, value)
    if isinstance(value, (int, float)):
        return (1, value)
    return (3, value)


def _pad(text: str, width: int, align: str) -> str:
    extra = width - len(text)
    if align == "right":
        return " " * extra + text
    if align == "center":
        left = extra // 2
        return " " * left + text + " " * (extra - left)
    return text + " " * extra


def _validate_records(records: Sequence[Mapping[str, CellValue]]) -> None:
    if isinstance(records, (str, bytes)) or not isinstance(records, Sequence):
        raise TableError("records must be a sequence of mappings")
    for index, record in enumerate(records):
        if not isinstance(record, Mapping):
            raise TableError(f"record {index} must be a mapping")
        for key in record:
            if not isinstance(key, str):
                raise TableError(f"record {index} has non-string key {key!r}")


def _resolve_columns(
    columns: Sequence[Column | str] | None,
    records: Sequence[Mapping[str, CellValue]],
) -> list[Column]:
    if columns is None:
        return [Column(key) for key in sorted({k for r in records for k in r})]
    if isinstance(columns, (str, bytes)) or not isinstance(columns, Sequence):
        raise TableError("columns must be a sequence of Column objects or keys")
    resolved: list[Column] = []
    seen: set[str] = set()
    for column in columns:
        if isinstance(column, str):
            column = Column(column)
        elif not isinstance(column, Column):
            raise TableError("columns must contain Column objects or string keys")
        if column.key in seen:
            raise TableError(f"duplicate column key {column.key!r}")
        seen.add(column.key)
        resolved.append(column)
    return resolved


def render_table(
    records: Sequence[Mapping[str, CellValue]],
    columns: Sequence[Column | str] | None = None,
    *,
    style: str = "ascii",
    sort_by: str | None = None,
    descending: bool = False,
) -> str:
    """Render ``records`` as an ASCII grid or Markdown table.

    Without ``columns`` every key found in the records becomes a left-aligned
    column, in sorted key order.  Every record must provide every column key.
    The result has no trailing newline; with no columns it is ``""``.
    """
    if style not in STYLES:
        raise TableError(f"style must be one of {', '.join(STYLES)}")
    if not isinstance(descending, bool):
        raise TableError("descending must be a boolean")
    _validate_records(records)
    cols = _resolve_columns(columns, records)
    if not cols:
        if records:
            raise TableError("records have no keys to use as columns")
        return ""

    keys = [column.key for column in cols]
    for index, record in enumerate(records):
        missing = [key for key in keys if key not in record]
        if missing:
            raise TableError(f"record {index} is missing key(s) {', '.join(missing)}")

    rows = list(records)
    if sort_by is not None:
        if sort_by not in keys:
            raise TableError(f"sort_by {sort_by!r} is not a column key")
        for record in rows:
            format_value(record[sort_by])
        rows.sort(key=lambda record: _sort_key(record[sort_by]), reverse=descending)

    def cell(text: str, column: Column) -> str:
        return escape_cell(truncate(text, column.max_width), style)

    header = [cell(column.title, column) for column in cols]
    body = [[cell(format_value(row[c.key]), c) for c in cols] for row in rows]
    minimum = MARKDOWN_MIN_RULE if style == "markdown" else 1
    widths = [
        max([minimum, len(header[i])] + [len(line[i]) for line in body])
        for i in range(len(cols))
    ]

    def line(cells: list[str]) -> str:
        padded = (_pad(text, w, c.align) for text, w, c in zip(cells, widths, cols))
        return "| " + " | ".join(padded) + " |"

    if style == "markdown":
        rule = "| " + " | ".join(
            _markdown_rule(width, column.align) for width, column in zip(widths, cols)
        ) + " |"
        return "\n".join([line(header), rule] + [line(r) for r in body])

    border = "+" + "+".join("-" * (width + 2) for width in widths) + "+"
    lines = [border, line(header), border]
    if body:
        lines += [line(r) for r in body] + [border]
    return "\n".join(lines)


def _markdown_rule(width: int, align: str) -> str:
    if align == "left":
        return ":" + "-" * (width - 1)
    if align == "right":
        return "-" * (width - 1) + ":"
    return ":" + "-" * (width - 2) + ":"
