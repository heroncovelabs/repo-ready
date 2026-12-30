"""Deterministic ASCII and Markdown table rendering (variant d30a-065).

``render_table`` turns a sequence of records (mappings keyed by column key)
into a table with per-column alignment, optional truncation and escaping.

* ``style="markdown"`` produces a GitHub-flavoured Markdown table.
* ``style="ascii"`` produces a grid table drawn with ``+``, ``-`` and ``|``;
  its text must be pure ASCII.

Cell values may be ``str``, ``int``, ``float`` (finite only), ``bool`` or
``None`` (rendered empty); any other type is a ``TypeError``.  Records must contain exactly the declared column keys:
missing or unknown keys are a ``ValueError``.

Text is normalised before escaping: ``\\r\\n``, ``\\r``, ``\\n`` and ``\\t`` become
a single space, other C0/DEL control characters and unpaired surrogates are
rejected, and backslash and ``|`` are escaped as ``\\\\`` and ``\\|``.
``max_width`` counts characters of the normalised text (before escaping); longer
text is cut and ends with ``...`` when there is room for it.

Rows are emitted in the order given unless ``sort_by`` names a column key, in
which case a stable sort is applied.  Only the standard library is used.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Final, Literal

__all__ = [
    "ALIGNMENTS",
    "ASCII",
    "MARKDOWN",
    "STYLES",
    "Column",
    "escape_cell",
    "format_cell",
    "normalize_text",
    "render_table",
]

MARKDOWN: Final = "markdown"
ASCII: Final = "ascii"
STYLES: Final = (MARKDOWN, ASCII)
ALIGNMENTS: Final = ("left", "right", "center")
ELLIPSIS: Final = "..."

Alignment = Literal["left", "right", "center"]


@dataclass(frozen=True)
class Column:
    """A table column: record ``key``, header text, alignment and optional width cap."""

    key: str
    header: str
    align: Alignment = "left"
    max_width: int | None = None

    def __post_init__(self) -> None:
        if type(self.key) is not str or not self.key:
            raise ValueError("column key must be a non-empty str")
        if type(self.header) is not str:
            raise TypeError("column header must be a str")
        if type(self.align) is not str or self.align not in ALIGNMENTS:
            raise ValueError(f"column align must be one of {ALIGNMENTS}")
        _check_max_width(self.max_width)


def _check_max_width(max_width: object) -> None:
    if max_width is None:
        return
    if type(max_width) is not int:
        raise TypeError("max_width must be an int or None")
    if max_width < 1:
        raise ValueError("max_width must be at least 1")


def normalize_text(text: str) -> str:
    """Collapse line breaks and tabs to spaces; reject other unsafe characters."""
    if type(text) is not str:
        raise TypeError("text must be a str")
    text = text.replace("\r\n", "\n")
    out: list[str] = []
    for ch in text:
        code = ord(ch)
        if ch in "\r\n\t":
            out.append(" ")
        elif code < 0x20 or code == 0x7F:
            raise ValueError(f"control character U+{code:04X} is not allowed in table text")
        elif 0xD800 <= code <= 0xDFFF:
            raise ValueError("unpaired surrogate is not allowed in table text")
        else:
            out.append(ch)
    return "".join(out)


def escape_cell(text: str) -> str:
    """Escape backslash and pipe so the text cannot break table structure."""
    if type(text) is not str:
        raise TypeError("text must be a str")
    return text.replace("\\", "\\\\").replace("|", "\\|")


def format_cell(value: Any, max_width: int | None = None) -> str:
    """Convert one record value to its normalised text (before escaping)."""
    _check_max_width(max_width)
    if value is None:
        text = ""
    elif type(value) is bool:
        text = "true" if value else "false"
    elif type(value) is int:
        text = str(value)
    elif type(value) is float:
        if not math.isfinite(value):
            raise ValueError("float cell values must be finite")
        text = repr(value)
    elif type(value) is str:
        text = value
    else:
        raise TypeError(f"unsupported cell value type: {type(value).__name__}")
    text = normalize_text(text)
    if max_width is not None and len(text) > max_width:
        if max_width > len(ELLIPSIS):
            text = text[: max_width - len(ELLIPSIS)] + ELLIPSIS
        else:
            text = text[:max_width]
    return text


def _validate_columns(columns: object) -> tuple[Column, ...]:
    if isinstance(columns, (str, bytes)) or not isinstance(columns, Sequence):
        raise TypeError("columns must be a sequence of Column")
    cols = tuple(columns)
    if not cols:
        raise ValueError("at least one column is required")
    seen: set[str] = set()
    for col in cols:
        if type(col) is not Column:
            raise TypeError("columns must contain only Column instances")
        if col.key in seen:
            raise ValueError(f"duplicate column key: {col.key!r}")
        seen.add(col.key)
    return cols


def _validate_rows(rows: object, keys: frozenset[str]) -> list[Mapping[str, Any]]:
    if isinstance(rows, (str, bytes)) or not isinstance(rows, Sequence):
        raise TypeError("rows must be a sequence of mappings")
    checked: list[Mapping[str, Any]] = []
    for index, row in enumerate(rows):
        if not isinstance(row, Mapping):
            raise TypeError(f"row {index} must be a mapping")
        for key in row:
            if type(key) is not str:
                raise TypeError(f"row {index} has a non-str key")
        missing = keys.difference(row.keys())
        if missing:
            raise ValueError(f"row {index} is missing keys: {sorted(missing)}")
        unknown = set(row.keys()).difference(keys)
        if unknown:
            raise ValueError(f"row {index} has unknown keys: {sorted(unknown)}")
        checked.append(row)
    return checked


def _sort_key(value: Any) -> tuple[int, Any]:
    if value is None:
        return (0, 0)
    if type(value) is bool:
        return (1, int(value))
    if type(value) in (int, float):
        if type(value) is float and not math.isfinite(value):
            raise ValueError("float cell values must be finite")
        return (2, value)
    if type(value) is str:
        return (3, normalize_text(value))
    raise TypeError(f"unsupported cell value type: {type(value).__name__}")


def _pad(text: str, width: int, align: Alignment) -> str:
    gap = width - len(text)
    if align == "right":
        return " " * gap + text
    if align == "center":
        left = gap // 2
        return " " * left + text + " " * (gap - left)
    return text + " " * gap


def render_table(
    rows: Sequence[Mapping[str, Any]],
    columns: Sequence[Column],
    *,
    style: str = MARKDOWN,
    sort_by: str | None = None,
) -> str:
    """Render ``rows`` as a table in the given ``style``.

    ``sort_by`` optionally names a column key; rows are then stably sorted by
    that value (None < bool < numbers < str, each group in natural order).
    Output has no trailing newline.
    """
    cols = _validate_columns(columns)
    keys = frozenset(col.key for col in cols)
    if type(style) is not str or style not in STYLES:
        raise ValueError(f"style must be one of {STYLES}")
    if sort_by is not None and (type(sort_by) is not str or sort_by not in keys):
        raise ValueError("sort_by must be None or a declared column key")
    checked = _validate_rows(rows, keys)

    if sort_by is not None:
        checked = sorted(checked, key=lambda r: _sort_key(r[sort_by]))

    # Format every cell first so that all validation happens before output.
    headers = [format_cell(col.header, col.max_width) for col in cols]
    body = [
        [format_cell(row[col.key], col.max_width) for col in cols] for row in checked
    ]
    if style == ASCII:
        for text in headers + [c for r in body for c in r]:
            if not text.isascii():
                raise ValueError("ascii style requires ASCII-only table text")

    escaped_headers = [escape_cell(h) for h in headers]
    escaped_body = [[escape_cell(c) for c in r] for r in body]
    widths = [
        max([len(escaped_headers[i])] + [len(r[i]) for r in escaped_body])
        for i in range(len(cols))
    ]
    if style == ASCII:
        return _render_ascii(cols, escaped_headers, escaped_body, widths)
    return _render_markdown(cols, escaped_headers, escaped_body, widths)


def _render_markdown(
    cols: tuple[Column, ...],
    headers: list[str],
    body: list[list[str]],
    widths: list[int],
) -> str:
    def line(cells: list[str]) -> str:
        parts = [_pad(c, widths[i], cols[i].align) for i, c in enumerate(cells)]
        return "| " + " | ".join(parts) + " |"

    sep_parts = []
    for i, col in enumerate(cols):
        dashes = max(3, widths[i])
        if col.align == "left":
            sep_parts.append(":" + "-" * (dashes - 1))
        elif col.align == "right":
            sep_parts.append("-" * (dashes - 1) + ":")
        else:
            sep_parts.append(":" + "-" * (dashes - 2) + ":")
    out = [line(headers), "| " + " | ".join(sep_parts) + " |"]
    out.extend(line(r) for r in body)
    return "\n".join(out)


def _render_ascii(
    cols: tuple[Column, ...],
    headers: list[str],
    body: list[list[str]],
    widths: list[int],
) -> str:
    border = "+" + "+".join("-" * (w + 2) for w in widths) + "+"

    def line(cells: list[str], aligns: Sequence[Alignment]) -> str:
        parts = [
            " " + _pad(c, widths[i], aligns[i]) + " " for i, c in enumerate(cells)
        ]
        return "|" + "|".join(parts) + "|"

    header_aligns = ["center"] * len(cols)
    aligns = [c.align for c in cols]
    out = [border, line(headers, header_aligns), border]
    out.extend(line(r, aligns) for r in body)
    out.append(border)
    return "\n".join(out)
