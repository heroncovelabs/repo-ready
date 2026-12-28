"""Render structured records as deterministic ASCII or Markdown tables.

Pure standard library (variant d28f-095).  :func:`render_table` takes a
sequence of mapping records and a sequence of :class:`Column` definitions and
returns one string with the table, without a trailing newline:

- ``style="ascii"``: a grid table with ``+---+`` borders;
- ``style="markdown"``: a GitHub-flavoured pipe table with an alignment row.

Cell values may be ``None`` (rendered empty), ``bool`` (``true``/``false``),
``int``, finite ``float`` (``repr``) or ``str``.  Any other type, a non-finite
float, a non-string record key, or a record that lacks a column key raises an
error before anything is rendered.

Cells are escaped (backslashes, pipes in Markdown, line breaks and control
characters) and truncated to ``Column.max_width`` characters, counting the
escaped output, with ``...`` marking a cut.  Rows keep their input order unless
``sort_by`` names columns, in which case a stable sort on the cell text is used.
Widths are measured in Python ``str`` characters.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

__all__ = [
    "ALIGNMENTS",
    "STYLES",
    "Column",
    "escape_text",
    "render_table",
    "truncate_text",
]

ALIGNMENTS: frozenset[str] = frozenset({"left", "right", "center"})
STYLES: frozenset[str] = frozenset({"ascii", "markdown"})
ELLIPSIS = "..."
_MARKDOWN_MIN_WIDTH = 3


def _check_positive_int(value: Any, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, not {type(value).__name__}")
    if value < 1:
        raise ValueError(f"{name} must be at least 1, got {value}")


def _check_style(style: Any) -> None:
    if not isinstance(style, str):
        raise TypeError(f"style must be str, not {type(style).__name__}")
    if style not in STYLES:
        raise ValueError(f"style must be one of {sorted(STYLES)}, got {style!r}")


def _check_text_sequence(value: Any, name: str) -> None:
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes, bytearray)):
        raise TypeError(f"{name} must be a sequence, not {type(value).__name__}")


@dataclass(frozen=True)
class Column:
    """One table column: the record ``key`` it reads and how it is shown.

    ``title`` defaults to ``key``.  ``align`` is ``"left"``, ``"right"`` or
    ``"center"``.  ``max_width`` (optional, at least 1) caps the rendered width
    of every cell in the column, header included.
    """

    key: str
    title: str | None = None
    align: str = "left"
    max_width: int | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.key, str):
            raise TypeError(f"Column.key must be str, not {type(self.key).__name__}")
        if not self.key:
            raise ValueError("Column.key must not be empty")
        if self.title is None:
            object.__setattr__(self, "title", self.key)
        elif not isinstance(self.title, str):
            raise TypeError(f"Column.title must be str, not {type(self.title).__name__}")
        if not isinstance(self.align, str):
            raise TypeError(f"Column.align must be str, not {type(self.align).__name__}")
        if self.align not in ALIGNMENTS:
            raise ValueError(
                f"Column.align must be one of {sorted(ALIGNMENTS)}, got {self.align!r}"
            )
        if self.max_width is not None:
            _check_positive_int(self.max_width, "Column.max_width")


def _escape_pieces(text: str, style: str) -> list[str]:
    """Return the escaped output of each source character, in order."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    pieces: list[str] = []
    for ch in text:
        if ch == "\\":
            pieces.append("\\\\")
        elif ch == "\n":
            pieces.append("<br>" if style == "markdown" else "\\n")
        elif style == "markdown" and ch == "|":
            pieces.append("\\|")
        elif ch == "\t":
            pieces.append(" " if style == "markdown" else "\\t")
        elif ord(ch) < 32 or ord(ch) == 127:
            pieces.append(f"\\x{ord(ch):02x}")
        elif style == "ascii" and ord(ch) > 126:
            if ord(ch) > 0xFFFF:
                pieces.append(f"\\U{ord(ch):08x}")
            else:
                pieces.append(f"\\u{ord(ch):04x}")
        else:
            pieces.append(ch)
    return pieces


def _fit(pieces: Sequence[str], limit: int) -> str:
    """Join ``pieces``; if longer than ``limit``, cut and mark with ``...``."""
    if sum(len(p) for p in pieces) <= limit:
        return "".join(pieces)
    if limit > len(ELLIPSIS):
        budget, suffix = limit - len(ELLIPSIS), ELLIPSIS
    else:
        budget, suffix = limit, ""
    out: list[str] = []
    used = 0
    for piece in pieces:
        if used + len(piece) > budget:
            break
        out.append(piece)
        used += len(piece)
    return "".join(out) + suffix


def escape_text(text: str, style: str = "ascii") -> str:
    """Escape ``text`` for a table cell in the given ``style``.

    Backslashes are doubled in both styles.  Markdown also escapes ``|`` and
    turns line breaks into ``<br>``; ASCII writes line breaks, tabs, control
    characters and non-ASCII characters as backslash escapes.
    """
    if not isinstance(text, str):
        raise TypeError(f"text must be str, not {type(text).__name__}")
    _check_style(style)
    return "".join(_escape_pieces(text, style))


def truncate_text(text: str, max_width: int, style: str = "ascii") -> str:
    """Escape ``text`` and cut it to at most ``max_width`` characters.

    A cut result ends with ``...`` when ``max_width`` is 4 or more; for smaller
    limits the text is simply cut.  Output never exceeds ``max_width``.
    """
    if not isinstance(text, str):
        raise TypeError(f"text must be str, not {type(text).__name__}")
    _check_positive_int(max_width, "max_width")
    _check_style(style)
    return _fit(_escape_pieces(text, style), max_width)


def _render_value(value: Any) -> str:
    """Return the unescaped text of one record value, or raise."""
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"non-finite float cell value: {value!r}")
        return repr(value)
    if isinstance(value, str):
        return value
    raise TypeError(f"unsupported cell value type: {type(value).__name__}")


def _pad(text: str, width: int, align: str) -> str:
    space = width - len(text)
    if align == "right":
        return " " * space + text
    if align == "center":
        left = space // 2
        return " " * left + text + " " * (space - left)
    return text + " " * space


def _markdown_rule(width: int, align: str) -> str:
    if align == "right":
        return "-" * (width - 1) + ":"
    if align == "center":
        return ":" + "-" * (width - 2) + ":"
    return ":" + "-" * (width - 1)


def render_table(
    records: Sequence[Mapping[str, Any]],
    columns: Sequence[Column],
    *,
    style: str = "ascii",
    sort_by: Sequence[str] = (),
) -> str:
    """Render ``records`` as a table with one row per record.

    ``records`` is a sequence of mappings and may be empty, in which case only
    the header is drawn.  ``columns`` must be a non-empty sequence of
    :class:`Column` with unique keys.  ``sort_by`` lists column keys to sort
    the rows by (stable, on the cell text); empty means input order.

    Every key of every record must be a ``str`` and every value must be a
    supported type, even keys without a column.  A record missing a column key
    raises :class:`ValueError`.
    """
    _check_style(style)

    _check_text_sequence(columns, "columns")
    if not columns:
        raise ValueError("columns must not be empty")
    for column in columns:
        if not isinstance(column, Column):
            raise TypeError(f"columns must hold Column, not {type(column).__name__}")
    keys = [column.key for column in columns]
    if len(set(keys)) != len(keys):
        raise ValueError(f"duplicate column keys: {keys}")

    _check_text_sequence(sort_by, "sort_by")
    for name in sort_by:
        if not isinstance(name, str):
            raise TypeError(f"sort_by must hold str, not {type(name).__name__}")
        if name not in keys:
            raise ValueError(f"sort_by names unknown column {name!r}")

    _check_text_sequence(records, "records")
    rows: list[list[str]] = []
    for index, record in enumerate(records):
        if not isinstance(record, Mapping):
            raise TypeError(
                f"records[{index}] must be a mapping, not {type(record).__name__}"
            )
        values: dict[str, str] = {}
        for key, value in record.items():
            if not isinstance(key, str):
                raise TypeError(
                    f"records[{index}] keys must be str, not {type(key).__name__}"
                )
            values[key] = _render_value(value)
        missing = [key for key in keys if key not in values]
        if missing:
            raise ValueError(f"records[{index}] is missing columns {missing}")
        rows.append([values[key] for key in keys])

    if sort_by:
        positions = [keys.index(name) for name in sort_by]
        rows.sort(key=lambda row: tuple(row[p] for p in positions))

    def cell(text: str, column: Column) -> str:
        pieces = _escape_pieces(text, style)
        if column.max_width is None:
            return "".join(pieces)
        return _fit(pieces, column.max_width)

    header = [cell(column.title or "", column) for column in columns]
    body = [[cell(text, column) for text, column in zip(row, columns)] for row in rows]

    widths = []
    for position, column in enumerate(columns):
        width = max(
            [len(header[position])] + [len(row[position]) for row in body]
        )
        if style == "markdown":
            width = max(width, _MARKDOWN_MIN_WIDTH)
        widths.append(width)

    def line(cells: Sequence[str]) -> str:
        padded = [
            _pad(text, widths[i], columns[i].align) for i, text in enumerate(cells)
        ]
        return "| " + " | ".join(padded) + " |"

    lines: list[str] = []
    if style == "ascii":
        rule = "+" + "+".join("-" * (w + 2) for w in widths) + "+"
        lines.append(rule)
        lines.append(line(header))
        lines.append(rule)
        lines.extend(line(row) for row in body)
        lines.append(rule)
    else:
        lines.append(line(header))
        rules = [_markdown_rule(w, c.align) for w, c in zip(widths, columns)]
        lines.append("| " + " | ".join(rules) + " |")
        lines.extend(line(row) for row in body)
    return "\n".join(lines)
