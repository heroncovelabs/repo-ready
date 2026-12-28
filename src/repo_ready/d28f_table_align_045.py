"""Deterministic ASCII and Markdown tables from structured records (variant d28f-045).

``format_table`` turns a sequence of mappings into a text table.  Columns are
described by :class:`Column` (key, header, alignment and optional maximum
width); when no columns are given they are inferred as the sorted union of all
record keys, so the output never depends on dict insertion order.  Rows keep
the order of the input records.

Cell text is escaped before layout: backslashes are doubled, tab, newline and
carriage return become ``\\t``, ``\\n`` and ``\\r``, and in Markdown ``|``
becomes ``\\|``.  Any other control character is rejected.  Truncation works on
whole escaped characters, so an escape sequence is never cut in half, and adds
:data:`ELLIPSIS` when the width allows it.  Widths are measured with ``len``.
Only the standard library is used.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

__all__ = [
    "ALIGNMENTS",
    "ELLIPSIS",
    "STYLES",
    "Alignment",
    "Column",
    "Style",
    "escape_cell",
    "format_table",
    "truncate_cell",
]

Alignment = Literal["left", "right", "center"]
Style = Literal["ascii", "markdown"]

ALIGNMENTS: tuple[str, ...] = ("left", "right", "center")
STYLES: tuple[str, ...] = ("ascii", "markdown")
ELLIPSIS = "..."
# Markdown delimiter cells need room for ``:-:``.
_MARKDOWN_MIN_WIDTH = 3

_CONTROL_ESCAPES = {"\\": "\\\\", "\t": "\\t", "\n": "\\n", "\r": "\\r"}
_INVALID_CONTROL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")

CellValue = str | int | float | bool | None


@dataclass(frozen=True)
class Column:
    """One table column: the record ``key`` it reads and how it is laid out.

    ``header`` defaults to ``key``.  ``max_width`` (if set) caps the width of
    both the header and every cell; longer text is truncated.
    """

    key: str
    header: str | None = None
    align: Alignment = "left"
    max_width: int | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.key, str) or not self.key:
            raise ValueError("column key must be a non-empty string")
        if self.header is not None and not isinstance(self.header, str):
            raise TypeError(f"header of column {self.key!r} must be a string or None")
        if self.align not in ALIGNMENTS:
            raise ValueError(f"align of column {self.key!r} must be one of {ALIGNMENTS}, got {self.align!r}")
        _check_max_width(self.max_width)

    @property
    def title(self) -> str:
        """The header text shown for this column."""
        return self.key if self.header is None else self.header


def _escape_tokens(text: str, style: Style) -> list[str]:
    if _INVALID_CONTROL_RE.search(text):
        raise ValueError(f"text contains an unsupported control character: {text!r}")
    tokens = []
    for char in text:
        if style == "markdown" and char == "|":
            tokens.append("\\|")
        else:
            tokens.append(_CONTROL_ESCAPES.get(char, char))
    return tokens


def _truncate_tokens(tokens: list[str], max_width: int | None) -> str:
    text = "".join(tokens)
    if max_width is None or len(text) <= max_width:
        return text
    suffix = ELLIPSIS if max_width > len(ELLIPSIS) else ""
    budget = max_width - len(suffix)
    kept: list[str] = []
    used = 0
    for token in tokens:
        if used + len(token) > budget:
            break
        kept.append(token)
        used += len(token)
    return "".join(kept) + suffix


def escape_cell(text: str, style: Style = "ascii") -> str:
    """Return ``text`` escaped for a cell of a table in ``style``."""
    _check_style(style)
    if not isinstance(text, str):
        raise TypeError(f"text must be a string, got {type(text).__name__}")
    return "".join(_escape_tokens(text, style))


def truncate_cell(text: str, max_width: int | None, style: Style = "ascii") -> str:
    """Escape ``text`` and shorten it to at most ``max_width`` characters.

    The result ends with :data:`ELLIPSIS` when it was shortened and the width
    leaves room for at least one character before it; narrower widths cut the
    text without a marker.  Escape sequences are kept or dropped whole, so the
    result may be shorter than ``max_width``.
    """
    _check_style(style)
    if not isinstance(text, str):
        raise TypeError(f"text must be a string, got {type(text).__name__}")
    _check_max_width(max_width)
    return _truncate_tokens(_escape_tokens(text, style), max_width)


def _check_style(style: str) -> None:
    if style not in STYLES:
        raise ValueError(f"style must be one of {STYLES}, got {style!r}")


def _check_max_width(max_width: int | None) -> None:
    if max_width is None:
        return
    if isinstance(max_width, bool) or not isinstance(max_width, int):
        raise TypeError(f"max_width must be an int or None, got {type(max_width).__name__}")
    if max_width < 1:
        raise ValueError(f"max_width must be at least 1, got {max_width}")


def _stringify(value: object, index: int, key: str) -> str:
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (str, int, float)):
        return str(value)
    raise TypeError(f"record {index} field {key!r} has unsupported type {type(value).__name__}")


def _resolve_columns(records: Sequence[Mapping[str, CellValue]], columns: Sequence[Column] | None) -> tuple[Column, ...]:
    if columns is None:
        keys: set[str] = set()
        for record in records:
            for key in record:
                if not isinstance(key, str):
                    raise TypeError(f"record keys must be strings, got {type(key).__name__}")
                keys.add(key)
        return tuple(Column(key) for key in sorted(keys))
    if not isinstance(columns, (list, tuple)):
        raise TypeError("columns must be a list or tuple of Column")
    seen: set[str] = set()
    for column in columns:
        if not isinstance(column, Column):
            raise TypeError(f"columns must contain Column instances, got {type(column).__name__}")
        if column.key in seen:
            raise ValueError(f"duplicate column key {column.key!r}")
        seen.add(column.key)
    return tuple(columns)


def _pad(text: str, width: int, align: Alignment) -> str:
    gap = width - len(text)
    if align == "right":
        return " " * gap + text
    if align == "center":
        left = gap // 2
        return " " * left + text + " " * (gap - left)
    return text + " " * gap


def _markdown_delimiter(width: int, align: Alignment) -> str:
    if align == "right":
        return "-" * (width - 1) + ":"
    if align == "center":
        return ":" + "-" * (width - 2) + ":"
    return ":" + "-" * (width - 1)


def _row(cells: Sequence[str], widths: Sequence[int], aligns: Sequence[Alignment]) -> str:
    padded = (_pad(cell, width, align) for cell, width, align in zip(cells, widths, aligns))
    return "| " + " | ".join(padded) + " |"


def format_table(
    records: Sequence[Mapping[str, CellValue]],
    columns: Sequence[Column] | None = None,
    *,
    style: Style = "ascii",
) -> str:
    """Render ``records`` as an ASCII grid or a GitHub-flavored Markdown table.

    Every record must be a mapping holding a value for every column key;
    extra keys are ignored.  Values may be ``str``, ``int``, ``float``,
    ``bool`` (rendered ``true``/``false``) or ``None`` (rendered empty).
    A table without columns renders as ``""``; one without records renders
    just its header.  Lines are joined with ``\\n`` and there is no trailing
    newline.
    """
    _check_style(style)
    if not isinstance(records, (list, tuple)):
        raise TypeError("records must be a list or tuple of mappings")
    for index, record in enumerate(records):
        if not isinstance(record, Mapping):
            raise TypeError(f"record {index} must be a mapping, got {type(record).__name__}")

    resolved = _resolve_columns(records, columns)
    if not resolved:
        return ""

    header = [_truncate_tokens(_escape_tokens(column.title, style), column.max_width) for column in resolved]
    body: list[list[str]] = []
    for index, record in enumerate(records):
        row = []
        for column in resolved:
            if column.key not in record:
                raise ValueError(f"record {index} is missing field {column.key!r}")
            text = _stringify(record[column.key], index, column.key)
            row.append(_truncate_tokens(_escape_tokens(text, style), column.max_width))
        body.append(row)

    min_width = _MARKDOWN_MIN_WIDTH if style == "markdown" else 1
    widths = [max([min_width, len(header[i])] + [len(row[i]) for row in body]) for i in range(len(resolved))]
    aligns = [column.align for column in resolved]

    if style == "markdown":
        delimiter = "| " + " | ".join(_markdown_delimiter(w, a) for w, a in zip(widths, aligns)) + " |"
        lines = [_row(header, widths, aligns), delimiter]
        lines.extend(_row(row, widths, aligns) for row in body)
        return "\n".join(lines)

    border = "+" + "+".join("-" * (width + 2) for width in widths) + "+"
    lines = [border, _row(header, widths, aligns), border]
    lines.extend(_row(row, widths, aligns) for row in body)
    if body:
        lines.append(border)
    return "\n".join(lines)
