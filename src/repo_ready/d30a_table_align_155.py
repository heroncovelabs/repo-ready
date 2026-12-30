"""Format structured records into deterministic ASCII or Markdown tables.

Pure standard library.  :func:`render_table` takes a list (or tuple) of
records, each a mapping from column key to a scalar value, and a sequence of
:class:`Column` definitions describing which keys to show and how:

- ``key``: the record key to read, required and unique per table;
- ``header``: the header text, defaulting to ``key``;
- ``align``: ``left``, ``right`` or ``center``;
- ``max_width``: optional cell width limit; longer cells are truncated and
  end with ``...``.

Cell values must be ``None`` (rendered empty), ``str``, ``bool`` (rendered
``true``/``false``), ``int`` or finite ``float``.  Every record must provide
every column key; extra keys are ignored.

Cell text is escaped so it can never break the table layout: control
characters become backslash escapes (``\\n``, ``\\t``, ``\\r``, ``\\xNN``)
and, in Markdown, ``|`` and ``\\`` are backslash-escaped as well.  Truncation
never splits an escape sequence.  Widths are measured in code points.

Rows keep their input order unless ``sort_by`` names columns to sort on; the
sort is stable and orders ``None`` before numbers before strings, so the
output is deterministic for any valid input.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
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
MIN_WIDTH = len(ELLIPSIS)

_NAMED_ESCAPES = {"\n": "\\n", "\r": "\\r", "\t": "\\t"}
_MARKDOWN_ESCAPES = {"|": "\\|", "\\": "\\\\"}


@dataclass(frozen=True)
class Column:
    """One table column: which record key to show, and how."""

    key: str
    header: str | None = None
    align: str = "left"
    max_width: int | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.key, str) or not self.key.strip():
            raise ValueError("column key must be a non-empty string")
        if self.header is not None and not isinstance(self.header, str):
            raise ValueError(f"column {self.key!r}: header must be a string or None")
        if self.align not in ALIGNMENTS:
            raise ValueError(
                f"column {self.key!r}: align must be one of {', '.join(ALIGNMENTS)}"
            )
        if self.max_width is not None:
            if isinstance(self.max_width, bool) or not isinstance(self.max_width, int):
                raise ValueError(f"column {self.key!r}: max_width must be an integer or None")
            if self.max_width < MIN_WIDTH:
                raise ValueError(
                    f"column {self.key!r}: max_width must be at least {MIN_WIDTH}"
                )

    @property
    def title(self) -> str:
        """The header text shown for this column."""
        return self.key if self.header is None else self.header


def _format_value(value: object, where: str) -> str:
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"{where}: float value must be finite")
        return repr(value)
    if isinstance(value, str):
        return value
    raise ValueError(f"{where}: unsupported value type {type(value).__name__}")


def _escape_char(char: str, markdown: bool) -> str:
    if char in _NAMED_ESCAPES:
        return _NAMED_ESCAPES[char]
    if markdown and char in _MARKDOWN_ESCAPES:
        return _MARKDOWN_ESCAPES[char]
    code = ord(char)
    if code < 0x20 or 0x7F <= code < 0xA0:
        return f"\\x{code:02x}"
    return char


def _cell_text(text: str, max_width: int | None, markdown: bool) -> str:
    pieces = [_escape_char(char, markdown) for char in text]
    if max_width is None or sum(map(len, pieces)) <= max_width:
        return "".join(pieces)
    budget = max_width - len(ELLIPSIS)
    kept: list[str] = []
    for piece in pieces:
        if len(piece) > budget:
            break
        kept.append(piece)
        budget -= len(piece)
    return "".join(kept) + ELLIPSIS


def _sort_key(value: object) -> tuple[int, object]:
    if value is None:
        return (0, 0)
    if isinstance(value, (int, float)):
        return (1, value)
    return (2, value)


def _pad(text: str, width: int, align: str) -> str:
    gap = width - len(text)
    if align == "right":
        return " " * gap + text
    if align == "center":
        left = gap // 2
        return " " * left + text + " " * (gap - left)
    return text + " " * gap


def _markdown_rule(width: int, align: str) -> str:
    if align == "right":
        return "-" * (width - 1) + ":"
    if align == "center":
        return ":" + "-" * (width - 2) + ":"
    return ":" + "-" * (width - 1)


def _validate_columns(columns: Sequence[Column]) -> tuple[Column, ...]:
    if isinstance(columns, (str, bytes)) or not isinstance(columns, Sequence):
        raise ValueError("columns must be a sequence of Column")
    if not columns:
        raise ValueError("columns must not be empty")
    seen: set[str] = set()
    for column in columns:
        if not isinstance(column, Column):
            raise ValueError("columns must be a sequence of Column")
        if column.key in seen:
            raise ValueError(f"duplicate column key {column.key!r}")
        seen.add(column.key)
    return tuple(columns)


def _validate_sort_by(sort_by: Sequence[str], keys: set[str]) -> tuple[str, ...]:
    if isinstance(sort_by, (str, bytes)) or not isinstance(sort_by, Sequence):
        raise ValueError("sort_by must be a sequence of column keys")
    seen: set[str] = set()
    for key in sort_by:
        if not isinstance(key, str) or key not in keys:
            raise ValueError(f"sort_by key {key!r} is not a column key")
        if key in seen:
            raise ValueError(f"duplicate sort_by key {key!r}")
        seen.add(key)
    return tuple(sort_by)


def render_table(
    records: Sequence[Mapping[str, object]],
    columns: Sequence[Column],
    *,
    style: str = "markdown",
    sort_by: Sequence[str] = (),
    descending: bool = False,
) -> str:
    """Render ``records`` as a table; lines are joined by ``\\n``, no trailing newline.

    Raises :class:`ValueError` for any malformed argument or record.
    """
    if style not in STYLES:
        raise ValueError(f"style must be one of {', '.join(STYLES)}")
    if not isinstance(descending, bool):
        raise ValueError("descending must be a bool")
    if not isinstance(records, (list, tuple)):
        raise ValueError("records must be a list or tuple of mappings")
    cols = _validate_columns(columns)
    sort_keys = _validate_sort_by(sort_by, {column.key for column in cols})

    for index, record in enumerate(records):
        if not isinstance(record, Mapping):
            raise ValueError(f"record {index}: must be a mapping")
        for column in cols:
            if column.key not in record:
                raise ValueError(f"record {index}: missing key {column.key!r}")
            _format_value(record[column.key], f"record {index}, key {column.key!r}")

    ordered = list(records)
    if sort_keys:
        ordered.sort(
            key=lambda record: [_sort_key(record[key]) for key in sort_keys],
            reverse=descending,
        )

    markdown = style == "markdown"
    headers = [_cell_text(column.title, column.max_width, markdown) for column in cols]
    rows = [
        [
            _cell_text(_format_value(record[column.key], ""), column.max_width, markdown)
            for column in cols
        ]
        for record in ordered
    ]
    widths = [
        max([MIN_WIDTH, len(headers[i])] + [len(row[i]) for row in rows])
        for i in range(len(cols))
    ]

    def line(cells: list[str], aligns: Sequence[str]) -> str:
        padded = [_pad(cell, widths[i], aligns[i]) for i, cell in enumerate(cells)]
        return "| " + " | ".join(padded) + " |"

    aligns = [column.align for column in cols]
    header_line = line(headers, ["left"] * len(cols))
    body = [line(row, aligns) for row in rows]
    if markdown:
        rule = "| " + " | ".join(
            _markdown_rule(widths[i], aligns[i]) for i in range(len(cols))
        ) + " |"
        return "\n".join([header_line, rule, *body])
    border = "+" + "+".join("-" * (width + 2) for width in widths) + "+"
    return "\n".join([border, header_line, border, *body, border])
