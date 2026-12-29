"""Deterministic ASCII and Markdown table rendering (variant d29a-105).

``render_table`` turns headers and structured rows into a text table.  Each
column can be aligned left, right or centered and can be truncated to a maximum
display width.  Cell text is escaped so that control characters, non-ASCII
characters and table syntax cannot break the layout:

* every style escapes backslash and control characters (``\\t``, ``\\n``,
  ``\\r``, ``\\xNN``) and writes non-ASCII characters as ``\\uXXXX`` or
  ``\\UXXXXXXXX``;
* the ``"markdown"`` style additionally escapes ``|``, backtick, ``*``, ``_``,
  ``[``, ``]``, ``<`` and ``>``.

Rows are sequences of cells or mappings keyed by header name.  A cell may be
``str``, ``int``, a finite ``float``, or ``None`` (rendered as an empty cell).
``bool`` values are rejected.  Rows can be sorted by one column, stably, so the
same input always produces byte-identical output.

Errors: wrong types raise ``TypeError``; well-typed values that are malformed or
out of range (empty headers, duplicate headers, ragged rows, non-finite floats,
bad widths) raise ``ValueError``.  Only the standard library is used.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

__all__ = [
    "ALIGNMENTS",
    "ELLIPSIS",
    "STYLES",
    "Column",
    "escape_cell",
    "render_table",
]

Alignment = Literal["left", "right", "center"]
Style = Literal["ascii", "markdown"]

ALIGNMENTS: tuple[str, ...] = ("left", "right", "center")
STYLES: tuple[str, ...] = ("ascii", "markdown")
ELLIPSIS = "..."

_MARKDOWN_SPECIALS = frozenset("|`*_[]<>")
_MIN_MARKDOWN_WIDTH = 3


@dataclass(frozen=True)
class Column:
    """Presentation options for one column.

    ``align`` is ``"left"``, ``"right"`` or ``"center"``.  ``max_width`` is
    ``None`` for no truncation, or an ``int`` >= 1 giving the maximum display
    width of the column's cells (headers included).  Truncated text ends with
    ``"..."`` when the width allows it.
    """

    align: str = "left"
    max_width: int | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.align, str):
            raise TypeError("align must be a str")
        if self.align not in ALIGNMENTS:
            raise ValueError(f"align must be one of {ALIGNMENTS}, got {self.align!r}")
        if self.max_width is not None:
            if isinstance(self.max_width, bool) or not isinstance(self.max_width, int):
                raise TypeError("max_width must be an int or None")
            if self.max_width < 1:
                raise ValueError("max_width must be at least 1")


def _check_style(style: Any) -> None:
    if not isinstance(style, str):
        raise TypeError("style must be a str")
    if style not in STYLES:
        raise ValueError(f"style must be one of {STYLES}, got {style!r}")


def _escape_char(char: str, style: str) -> str:
    code = ord(char)
    if char == "\\":
        return "\\\\"
    if char == "\t":
        return "\\t"
    if char == "\n":
        return "\\n"
    if char == "\r":
        return "\\r"
    if code < 0x20 or code == 0x7F:
        return f"\\x{code:02x}"
    if code > 0x7E:
        return f"\\u{code:04x}" if code <= 0xFFFF else f"\\U{code:08x}"
    if style == "markdown" and char in _MARKDOWN_SPECIALS:
        return "\\" + char
    return char


def _tokens(text: str, style: str) -> list[str]:
    return [_escape_char(char, style) for char in text]


def escape_cell(text: str, style: str = "ascii") -> str:
    """Return ``text`` escaped for a cell of the given ``style``."""
    if not isinstance(text, str):
        raise TypeError("text must be a str")
    _check_style(style)
    return "".join(_tokens(text, style))


def _truncate(tokens: list[str], max_width: int | None) -> str:
    text = "".join(tokens)
    if max_width is None or len(text) <= max_width:
        return text
    budget = max_width - len(ELLIPSIS) if max_width >= len(ELLIPSIS) else max_width
    kept: list[str] = []
    used = 0
    for token in tokens:
        if used + len(token) > budget:
            break
        kept.append(token)
        used += len(token)
    if max_width >= len(ELLIPSIS):
        return "".join(kept) + ELLIPSIS
    return "".join(kept)


def _cell_value(value: Any, where: str) -> str:
    """Return the raw (unescaped) text of a cell value, validating its type."""
    if value is None:
        return ""
    if isinstance(value, bool):
        raise TypeError(f"{where}: bool values are not supported")
    if isinstance(value, str):
        return value
    if isinstance(value, int):
        try:
            return str(value)
        except ValueError as exc:  # integer exceeds the interpreter's digit limit
            raise ValueError(f"{where}: integer is too large to render") from exc
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"{where}: float must be finite")
        return repr(value)
    raise TypeError(f"{where}: unsupported cell type {type(value).__name__}")


def _validate_headers(headers: Any) -> tuple[str, ...]:
    if isinstance(headers, (str, bytes)) or not isinstance(headers, Sequence):
        raise TypeError("headers must be a sequence of str")
    for index, header in enumerate(headers):
        if not isinstance(header, str):
            raise TypeError(f"headers[{index}] must be a str")
    result = tuple(headers)
    if not result:
        raise ValueError("at least one header is required")
    if len(set(result)) != len(result):
        raise ValueError("headers must be unique")
    return result


def _normalize_row(row: Any, headers: tuple[str, ...], index: int) -> list[str]:
    where = f"rows[{index}]"
    if isinstance(row, Mapping):
        keys = set(row.keys())
        expected = set(headers)
        unknown = keys - expected
        if unknown:
            raise ValueError(f"{where}: unknown keys {sorted(map(repr, unknown))}")
        missing = expected - keys
        if missing:
            raise ValueError(f"{where}: missing keys {sorted(missing)}")
        values = [row[header] for header in headers]
    elif isinstance(row, (str, bytes)) or not isinstance(row, Sequence):
        raise TypeError(f"{where} must be a sequence or a mapping")
    else:
        if len(row) != len(headers):
            raise ValueError(
                f"{where} has {len(row)} cells, expected {len(headers)}"
            )
        values = list(row)
    return [_cell_value(value, f"{where}[{col}]") for col, value in enumerate(values)]


def _pad(text: str, width: int, align: str) -> str:
    gap = width - len(text)
    if align == "right":
        return " " * gap + text
    if align == "center":
        left = gap // 2
        return " " * left + text + " " * (gap - left)
    return text + " " * gap


def _delimiter(width: int, align: str) -> str:
    if align == "right":
        return "-" * (width - 1) + ":"
    if align == "center":
        return ":" + "-" * (width - 2) + ":"
    return ":" + "-" * (width - 1)


def render_table(
    headers: Sequence[str],
    rows: Sequence[Any],
    *,
    columns: Sequence[Column] | None = None,
    style: str = "ascii",
    sort_by: int | None = None,
    descending: bool = False,
) -> str:
    """Render ``rows`` under ``headers`` as an ASCII or Markdown table.

    ``rows`` holds sequences of cells, or mappings keyed by header name.
    ``columns``, when given, supplies one :class:`Column` per header.
    ``sort_by`` is a column index; rows are stably sorted by that column's
    text, in reverse when ``descending`` is true.  The result has no trailing
    newline.
    """
    header_names = _validate_headers(headers)
    _check_style(style)
    if isinstance(rows, (str, bytes)) or not isinstance(rows, Sequence):
        raise TypeError("rows must be a sequence")
    if columns is None:
        column_specs = tuple(Column() for _ in header_names)
    else:
        if isinstance(columns, (str, bytes)) or not isinstance(columns, Sequence):
            raise TypeError("columns must be a sequence of Column")
        for index, spec in enumerate(columns):
            if not isinstance(spec, Column):
                raise TypeError(f"columns[{index}] must be a Column")
        if len(columns) != len(header_names):
            raise ValueError(
                f"columns has {len(columns)} entries, expected {len(header_names)}"
            )
        column_specs = tuple(columns)
    if sort_by is not None:
        if isinstance(sort_by, bool) or not isinstance(sort_by, int):
            raise TypeError("sort_by must be an int or None")
        if not 0 <= sort_by < len(header_names):
            raise ValueError(f"sort_by {sort_by} is outside the column range")
    if not isinstance(descending, bool):
        raise TypeError("descending must be a bool")

    normalized = [_normalize_row(row, header_names, i) for i, row in enumerate(rows)]
    if sort_by is not None:
        normalized.sort(key=lambda cells: cells[sort_by], reverse=descending)

    headers_tokens = [_tokens(name, style) for name in header_names]
    body: list[list[str]] = []
    for cells in normalized:
        body.append([_truncate(_tokens(text, style), spec.max_width)
                     for text, spec in zip(cells, column_specs)])
    head = [_truncate(tokens, spec.max_width)
            for tokens, spec in zip(headers_tokens, column_specs)]

    minimum = _MIN_MARKDOWN_WIDTH if style == "markdown" else 1
    widths = [max([minimum, len(head[c])] + [len(row[c]) for row in body])
              for c in range(len(header_names))]

    def line(cells: list[str], aligns: list[str]) -> str:
        padded = [_pad(text, widths[c], aligns[c]) for c, text in enumerate(cells)]
        return ("| " + " | ".join(padded) + " |").rstrip()

    aligns = [spec.align for spec in column_specs]
    if style == "markdown":
        lines = [line(head, aligns),
                 "| " + " | ".join(_delimiter(widths[c], aligns[c])
                                   for c in range(len(widths))) + " |"]
        lines.extend(line(row, aligns) for row in body)
    else:
        rule = "+" + "+".join("-" * (w + 2) for w in widths) + "+"
        lines = [rule, line(head, aligns), rule]
        lines.extend(line(row, aligns) for row in body)
        lines.append(rule)
    return "\n".join(lines)
