"""Format structured records as deterministic Markdown tables.

Pure standard library.  :func:`format_table` takes records as mappings and a
sequence of :class:`Column` definitions, and returns a GitHub-flavoured
Markdown table in which every cell is padded to its column width:

- ``align`` of each column is ``"left"``, ``"right"`` or ``"center"``; the
  separator row carries the matching ``:---``, ``---:`` or ``:---:`` marker.
- ``max_width`` truncates a cell (and its header) to that many source
  characters, ending in ``...`` when there is room for it.
- Newlines and tabs become spaces; ``\\`` and ``|`` are backslash-escaped so
  that a value can never break the table structure.
- Rows keep their input order unless ``sort_by`` names column keys; the sort
  is stable and compares the normalised text of those cells.

Missing keys, non-mapping records, unsupported value types and invalid column
definitions raise :class:`TypeError` or :class:`ValueError`.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass

__all__ = [
    "ALIGNMENTS",
    "ELLIPSIS",
    "Column",
    "escape_cell",
    "format_table",
    "truncate_cell",
]

#: Supported column alignments.
ALIGNMENTS = ("left", "right", "center")

#: Marker appended to truncated text.
ELLIPSIS = "..."

_MIN_WIDTH = 3  # Markdown separator cells need at least three characters.
_CONTROL_RE = re.compile(r"[\t\r\n\f\v]")


@dataclass(frozen=True)
class Column:
    """One table column: the record ``key`` it reads and how it is shown."""

    key: str
    header: str | None = None
    align: str = "left"
    max_width: int | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.key, str):
            raise TypeError("column key must be a str")
        if not self.key:
            raise ValueError("column key must not be empty")
        if self.header is None:
            object.__setattr__(self, "header", self.key)
        elif not isinstance(self.header, str):
            raise TypeError("column header must be a str or None")
        if not isinstance(self.align, str):
            raise TypeError("column align must be a str")
        if self.align not in ALIGNMENTS:
            raise ValueError(f"column align must be one of {ALIGNMENTS}, got {self.align!r}")
        if self.max_width is not None:
            _check_width(self.max_width, "max_width")


def _check_width(value: object, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int")
    if value < 1:
        raise ValueError(f"{name} must be at least 1, got {value}")


def _normalise(value: object) -> str:
    """Return the text of a scalar value with control whitespace flattened."""
    if value is None:
        text = ""
    elif isinstance(value, (str, int, float)):
        text = str(value)
    else:
        raise TypeError(f"unsupported cell value type: {type(value).__name__}")
    return _CONTROL_RE.sub(" ", text)


def _escape(text: str) -> str:
    return text.replace("\\", "\\\\").replace("|", "\\|")


def truncate_cell(text: str, max_width: int) -> str:
    """Return ``text`` cut to at most ``max_width`` characters.

    Text longer than ``max_width`` ends with :data:`ELLIPSIS` when
    ``max_width`` is 4 or more; shorter limits just cut the text.
    """
    if not isinstance(text, str):
        raise TypeError("text must be a str")
    _check_width(max_width, "max_width")
    if len(text) <= max_width:
        return text
    if max_width <= len(ELLIPSIS):
        return text[:max_width]
    return text[: max_width - len(ELLIPSIS)] + ELLIPSIS


def escape_cell(value: object) -> str:
    """Return ``value`` as Markdown cell text with ``|`` and ``\\`` escaped."""
    return _escape(_normalise(value))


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


def format_table(
    records: Iterable[Mapping[str, object]],
    columns: Sequence[Column],
    *,
    sort_by: Sequence[str] = (),
) -> str:
    """Render ``records`` as an aligned Markdown table and return it.

    The header row is always present, so an empty ``records`` yields just the
    header and separator.  The result has no trailing newline.
    """
    if isinstance(columns, str) or not isinstance(columns, Sequence):
        raise TypeError("columns must be a sequence of Column")
    if not columns:
        raise ValueError("at least one column is required")
    keys: list[str] = []
    for column in columns:
        if not isinstance(column, Column):
            raise TypeError("columns must contain only Column instances")
        if column.key in keys:
            raise ValueError(f"duplicate column key: {column.key!r}")
        keys.append(column.key)

    if isinstance(sort_by, str) or not isinstance(sort_by, Sequence):
        raise TypeError("sort_by must be a sequence of column keys")
    for key in sort_by:
        if key not in keys:
            raise ValueError(f"sort_by names an unknown column: {key!r}")

    rows: list[dict[str, str]] = []
    for index, record in enumerate(records):
        if not isinstance(record, Mapping):
            raise TypeError(f"record {index} must be a mapping")
        row: dict[str, str] = {}
        for column in columns:
            if column.key not in record:
                raise ValueError(f"record {index} is missing key {column.key!r}")
            row[column.key] = _normalise(record[column.key])
        rows.append(row)

    if sort_by:
        rows.sort(key=lambda row: tuple(row[key] for key in sort_by))

    body: list[list[str]] = []
    for row in rows:
        rendered = []
        for column in columns:
            text = row[column.key]
            if column.max_width is not None:
                text = truncate_cell(text, column.max_width)
            rendered.append(_escape(text))
        body.append(rendered)

    shown_headers = []
    for column in columns:
        header = _normalise(column.header)
        if column.max_width is not None:
            header = truncate_cell(header, column.max_width)
        shown_headers.append(_escape(header))

    widths = [
        max([_MIN_WIDTH, len(shown_headers[i])] + [len(line[i]) for line in body])
        for i in range(len(columns))
    ]

    def line(values: list[str]) -> str:
        padded = [
            _pad(value, widths[i], column.align)
            for i, (value, column) in enumerate(zip(values, columns))
        ]
        return "| " + " | ".join(padded) + " |"

    lines = [line(shown_headers)]
    lines.append("| " + " | ".join(_separator(w, c.align) for w, c in zip(widths, columns)) + " |")
    lines.extend(line(values) for values in body)
    return "\n".join(lines)
