"""Format structured records into deterministic ASCII or Markdown tables.

Pure standard library.  :func:`render_table` takes records as mappings and a
sequence of :class:`Column` definitions and returns a table string:

- ``style="markdown"``: a GitHub-flavoured pipe table.  ``|`` and ``\\`` in
  cells are backslash-escaped; line breaks and tabs become spaces.
- ``style="ascii"``: a box table drawn with ``+``, ``-`` and ``|``.  Every
  character outside printable ASCII is replaced by ``?``.

Each column aligns its cells ``left``, ``right`` or ``center``.  A column with
``max_width`` truncates rendered cells longer than that width, appending
``...`` when the width allows it.  Rows are ordered by ``sort_by`` column
values (stable, so ties keep input order); without ``sort_by`` the input order
is kept.

Errors: wrong types raise :class:`TypeError`; wrong values (empty keys,
unknown alignments, non-finite floats, missing keys, bad widths) raise
:class:`ValueError`.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

__all__ = [
    "ALIGNMENTS",
    "STYLES",
    "Column",
    "escape_cell",
    "format_value",
    "render_table",
]

#: Supported output styles.
STYLES = ("markdown", "ascii")

#: Supported column alignments.
ALIGNMENTS = ("left", "right", "center")

_ELLIPSIS = "..."
_MIN_MARKDOWN_WIDTH = 3
_WHITESPACE = {"\t": " ", "\n": " ", "\r": " ", "\v": " ", "\f": " "}


@dataclass(frozen=True)
class Column:
    """One table column.

    ``key`` names the record field, ``header`` is the heading text, ``align``
    is one of :data:`ALIGNMENTS` and ``max_width`` (``None`` or an int >= 1)
    caps the rendered cell width.
    """

    key: str
    header: str
    align: str = "left"
    max_width: int | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.key, str):
            raise TypeError(f"Column.key must be a str, got {type(self.key).__name__}")
        if not self.key:
            raise ValueError("Column.key must not be empty")
        if not isinstance(self.header, str):
            raise TypeError(f"Column.header must be a str, got {type(self.header).__name__}")
        if not self.header:
            raise ValueError("Column.header must not be empty")
        if not isinstance(self.align, str):
            raise TypeError(f"Column.align must be a str, got {type(self.align).__name__}")
        if self.align not in ALIGNMENTS:
            raise ValueError(f"Column.align must be one of {ALIGNMENTS}, got {self.align!r}")
        if self.max_width is not None:
            if isinstance(self.max_width, bool) or not isinstance(self.max_width, int):
                raise TypeError(
                    f"Column.max_width must be an int or None, got {type(self.max_width).__name__}"
                )
            if self.max_width < 1:
                raise ValueError(f"Column.max_width must be >= 1, got {self.max_width}")


def format_value(value: object) -> str:
    """Return the plain text of a cell value (before escaping or truncation).

    ``None`` becomes ``""``; ``str``, ``bool`` and ``int`` use their text form;
    ``float`` must be finite.  Any other type raises :class:`TypeError`.
    """
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"cell float must be finite, got {value!r}")
        return repr(value)
    raise TypeError(f"unsupported cell value type: {type(value).__name__}")


def _escape_char(char: str, style: str) -> str:
    if char in _WHITESPACE:
        return _WHITESPACE[char]
    if style == "markdown":
        if char == "|":
            return "\\|"
        if char == "\\":
            return "\\\\"
        if ord(char) < 32 or ord(char) == 127:
            return " "
        return char
    if 32 <= ord(char) <= 126:
        return char
    return "?"


def escape_cell(text: str, style: str = "markdown") -> str:
    """Escape ``text`` for one table cell in the given ``style``."""
    if not isinstance(text, str):
        raise TypeError(f"text must be a str, got {type(text).__name__}")
    if style not in STYLES:
        raise ValueError(f"style must be one of {STYLES}, got {style!r}")
    return "".join(_escape_char(char, style) for char in text)


def _cell(text: str, style: str, max_width: int | None) -> str:
    """Escape ``text`` and truncate it to ``max_width`` rendered characters."""
    pieces = [_escape_char(char, style) for char in text]
    full = "".join(pieces)
    if max_width is None or len(full) <= max_width:
        return full
    if max_width <= len(_ELLIPSIS):
        return full[:max_width]
    budget = max_width - len(_ELLIPSIS)
    kept: list[str] = []
    used = 0
    for piece in pieces:
        if used + len(piece) > budget:
            break
        kept.append(piece)
        used += len(piece)
    return "".join(kept) + _ELLIPSIS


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


def _validate_columns(columns: object) -> tuple[Column, ...]:
    if isinstance(columns, (str, bytes, Mapping)) or not isinstance(columns, Iterable):
        raise TypeError("columns must be a sequence of Column")
    result = tuple(columns)
    if not result:
        raise ValueError("at least one column is required")
    for column in result:
        if not isinstance(column, Column):
            raise TypeError(f"columns must hold Column instances, got {type(column).__name__}")
    keys = [column.key for column in result]
    if len(set(keys)) != len(keys):
        raise ValueError("column keys must be unique")
    return result


def _validate_sort_by(sort_by: object, columns: tuple[Column, ...]) -> tuple[str, ...]:
    if sort_by is None:
        return ()
    if isinstance(sort_by, (str, bytes, Mapping)) or not isinstance(sort_by, Iterable):
        raise TypeError("sort_by must be None or a sequence of column keys")
    keys = tuple(sort_by)
    known = {column.key for column in columns}
    for key in keys:
        if not isinstance(key, str):
            raise TypeError(f"sort_by keys must be str, got {type(key).__name__}")
        if key not in known:
            raise ValueError(f"sort_by key {key!r} is not a column key")
    return keys


def _validate_records(records: object) -> list[Mapping[str, Any]]:
    if isinstance(records, (str, bytes, Mapping)) or not isinstance(records, Iterable):
        raise TypeError("records must be an iterable of mappings")
    result: list[Mapping[str, Any]] = []
    for record in records:
        if not isinstance(record, Mapping):
            raise TypeError(f"each record must be a mapping, got {type(record).__name__}")
        result.append(record)
    return result


def render_table(
    records: Iterable[Mapping[str, Any]],
    columns: Sequence[Column],
    *,
    style: str = "markdown",
    sort_by: Sequence[str] | None = None,
) -> str:
    """Render ``records`` as a table with one row per record.

    Cell values are read with each column's ``key`` and converted by
    :func:`format_value`.  A record missing a column key raises
    :class:`ValueError`.  The result has no trailing newline.
    """
    cols = _validate_columns(columns)
    if not isinstance(style, str):
        raise TypeError(f"style must be a str, got {type(style).__name__}")
    if style not in STYLES:
        raise ValueError(f"style must be one of {STYLES}, got {style!r}")
    order_keys = _validate_sort_by(sort_by, cols)
    position = {column.key: index for index, column in enumerate(cols)}
    rows: list[tuple[tuple[str, ...], list[str]]] = []
    for record in _validate_records(records):
        plain: list[str] = []
        for column in cols:
            if column.key not in record:
                raise ValueError(f"record is missing column key {column.key!r}")
            plain.append(format_value(record[column.key]))
        sort_key = tuple(plain[position[k]] for k in order_keys)
        rows.append((sort_key, plain))
    if order_keys:
        rows.sort(key=lambda item: item[0])

    headers = [_cell(c.header, style, c.max_width) for c in cols]
    body = [
        [_cell(text, style, column.max_width) for text, column in zip(plain, cols)]
        for _, plain in rows
    ]
    widths = []
    for index, column in enumerate(cols):
        width = max([len(headers[index])] + [len(row[index]) for row in body])
        if style == "markdown":
            width = max(width, _MIN_MARKDOWN_WIDTH)
        widths.append(width)

    if style == "markdown":
        lines = [
            "| " + " | ".join(_pad(h, w, c.align) for h, w, c in zip(headers, widths, cols)) + " |",
            "| " + " | ".join(_separator(w, c.align) for w, c in zip(widths, cols)) + " |",
        ]
        for row in body:
            lines.append(
                "| " + " | ".join(_pad(t, w, c.align) for t, w, c in zip(row, widths, cols)) + " |"
            )
        return "\n".join(lines)

    border = "+" + "+".join("-" * (w + 2) for w in widths) + "+"
    lines = [border, "| " + " | ".join(_pad(h, w, "left") for h, w in zip(headers, widths)) + " |", border]
    for row in body:
        lines.append("| " + " | ".join(_pad(t, w, c.align) for t, w, c in zip(row, widths, cols)) + " |")
    lines.append(border)
    return "\n".join(lines)
