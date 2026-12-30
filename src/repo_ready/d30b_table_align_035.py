"""Render structured records as deterministic ASCII or Markdown tables.

Pure standard library (variant d30b-035).  :func:`render_table` takes a list
of :class:`Column` definitions and a list of rows.  Each row is a mapping
whose keys are exactly the column names.  Cell values may be ``str``, ``int``,
finite ``float``, ``bool`` or ``None`` (rendered as an empty cell).

Rendering rules:

- ``align``: ``"left"``, ``"right"`` or ``"center"`` padding inside a column.
- ``max_width``: optional cap on a cell's logical text.  Longer text is cut
  to ``max_width`` characters, ending in ``...`` when ``max_width > 3``.
  Headers are never truncated.
- Control characters: ``\\r\\n``, ``\\r``, ``\\n`` and ``\\t`` become one space;
  any other control character is rejected with :class:`ValueError`.
- ``style="ascii"``: ``+---+`` grid with pure ASCII output; non-ASCII
  characters become ``?``.
- ``style="markdown"``: GitHub-flavoured pipe table.  Backslashes and pipes
  are escaped, and separator cells carry the alignment colons.  Column
  widths are measured on the escaped text.
- ``sort_by``: optional column names; rows are stably sorted by their
  logical cell text in that order, so ties keep input order.

Invalid arguments raise :class:`TypeError` (wrong type) or :class:`ValueError`
(wrong value, malformed record, unknown column, non-finite float).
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
    "render_table",
]

#: Supported cell alignments.
ALIGNMENTS = ("left", "right", "center")

#: Supported output styles.
STYLES = ("ascii", "markdown")

_MIN_MARKDOWN_WIDTH = 3
_ELLIPSIS = "..."
_NEWLINE_LIKE = ("\r\n", "\r", "\n", "\t")


@dataclass(frozen=True)
class Column:
    """One table column: header ``name``, ``align`` and optional ``max_width``."""

    name: str
    align: str = "left"
    max_width: int | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.name, str):
            raise TypeError(f"column name must be str, got {type(self.name).__name__}")
        if self.name == "":
            raise ValueError("column name must not be empty")
        if any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in self.name):
            raise ValueError(f"column name contains a control character: {self.name!r}")
        if not isinstance(self.align, str):
            raise TypeError(f"align must be str, got {type(self.align).__name__}")
        if self.align not in ALIGNMENTS:
            raise ValueError(f"align must be one of {ALIGNMENTS}, got {self.align!r}")
        if self.max_width is not None:
            if isinstance(self.max_width, bool) or not isinstance(self.max_width, int):
                raise TypeError(
                    f"max_width must be int or None, got {type(self.max_width).__name__}"
                )
            if self.max_width < 1:
                raise ValueError(f"max_width must be >= 1, got {self.max_width}")


def _sanitize(text: str, field: str) -> str:
    """Normalise line breaks and tabs to spaces; reject other control characters."""
    for sep in _NEWLINE_LIKE:
        text = text.replace(sep, " ")
    for ch in text:
        if ord(ch) < 0x20 or ord(ch) == 0x7F:
            raise ValueError(f"{field} contains a control character: {ch!r}")
    return text


def _cell_text(value: Any, column: str) -> str:
    """Return the logical text of one cell value."""
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, str):
        return _sanitize(value, f"cell in column {column!r}")
    if isinstance(value, int):
        try:
            return str(value)
        except ValueError:
            raise ValueError(f"integer cell in column {column!r} is too large to render") from None
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"non-finite float in column {column!r}: {value!r}")
        return repr(value)
    raise TypeError(
        f"cell in column {column!r} must be str, int, float, bool or None, "
        f"got {type(value).__name__}"
    )


def _truncate(text: str, max_width: int | None) -> str:
    if max_width is None or len(text) <= max_width:
        return text
    if max_width <= len(_ELLIPSIS):
        return text[:max_width]
    return text[: max_width - len(_ELLIPSIS)] + _ELLIPSIS


def _escape_markdown(text: str) -> str:
    return text.replace("\\", "\\\\").replace("|", "\\|")


def _to_ascii(text: str) -> str:
    return "".join(ch if ord(ch) < 0x80 else "?" for ch in text)


def _pad(text: str, width: int, align: str) -> str:
    gap = width - len(text)
    if align == "right":
        return " " * gap + text
    if align == "center":
        left = gap // 2
        return " " * left + text + " " * (gap - left)
    return text + " " * gap


def _validate_columns(columns: object) -> tuple[Column, ...]:
    if not isinstance(columns, (list, tuple)):
        raise TypeError(f"columns must be a list or tuple, got {type(columns).__name__}")
    if len(columns) == 0:
        raise ValueError("at least one column is required")
    names: set[str] = set()
    for col in columns:
        if not isinstance(col, Column):
            raise TypeError(f"each column must be a Column, got {type(col).__name__}")
        if col.name in names:
            raise ValueError(f"duplicate column name: {col.name!r}")
        names.add(col.name)
    return tuple(columns)


def _validate_rows(rows: object, columns: tuple[Column, ...]) -> list[dict[str, str]]:
    if not isinstance(rows, (list, tuple)):
        raise TypeError(f"rows must be a list or tuple, got {type(rows).__name__}")
    expected = {col.name for col in columns}
    result: list[dict[str, str]] = []
    for index, row in enumerate(rows):
        if not isinstance(row, Mapping):
            raise TypeError(f"row {index} must be a mapping, got {type(row).__name__}")
        keys = list(row.keys())
        for key in keys:
            if not isinstance(key, str):
                raise TypeError(f"row {index} has a non-str key: {key!r}")
        present = set(keys)
        if present != expected:
            missing = sorted(expected - present)
            extra = sorted(present - expected)
            raise ValueError(
                f"row {index} keys do not match columns (missing={missing}, extra={extra})"
            )
        cells: dict[str, str] = {}
        for col in columns:
            cells[col.name] = _cell_text(row[col.name], col.name)
        result.append(cells)
    return result


def _validate_sort_by(sort_by: object, columns: tuple[Column, ...]) -> tuple[str, ...] | None:
    if sort_by is None:
        return None
    if not isinstance(sort_by, (list, tuple)):
        raise TypeError(f"sort_by must be a list, tuple or None, got {type(sort_by).__name__}")
    if len(sort_by) == 0:
        raise ValueError("sort_by must name at least one column, or be None")
    names = {col.name for col in columns}
    result: list[str] = []
    for name in sort_by:
        if not isinstance(name, str):
            raise TypeError(f"sort_by entries must be str, got {type(name).__name__}")
        if name not in names:
            raise ValueError(f"sort_by names an unknown column: {name!r}")
        result.append(name)
    return tuple(result)


def render_table(
    columns: Sequence[Column],
    rows: Sequence[Mapping[str, object]],
    *,
    style: str = "ascii",
    sort_by: Sequence[str] | None = None,
) -> str:
    """Render ``rows`` under ``columns`` as an ASCII grid or Markdown table.

    Returns the table as a string with lines joined by ``"\\n"`` and no
    trailing newline.  Raises :class:`TypeError` or :class:`ValueError` for
    invalid arguments; see the module docstring for the rules.
    """
    cols = _validate_columns(columns)
    if not isinstance(style, str):
        raise TypeError(f"style must be str, got {type(style).__name__}")
    if style not in STYLES:
        raise ValueError(f"style must be one of {STYLES}, got {style!r}")
    cells_rows = _validate_rows(rows, cols)
    order = _validate_sort_by(sort_by, cols)
    if order is not None:
        cells_rows.sort(key=lambda r: tuple(r[name] for name in order))

    # Logical (truncated) text per cell, in column order.
    body: list[list[str]] = [
        [_truncate(row[col.name], col.max_width) for col in cols] for row in cells_rows
    ]
    if style == "markdown":
        body = [[_escape_markdown(t) for t in row] for row in body]
        headers = [_escape_markdown(col.name) for col in cols]
    else:
        body = [[_to_ascii(t) for t in row] for row in body]
        headers = [_to_ascii(col.name) for col in cols]

    widths = [len(h) for h in headers]
    for row in body:
        for i, text in enumerate(row):
            widths[i] = max(widths[i], len(text))
    if style == "markdown":
        widths = [max(w, _MIN_MARKDOWN_WIDTH) for w in widths]

    if style == "ascii":
        return _render_ascii(cols, headers, body, widths)
    return _render_markdown(cols, headers, body, widths)


def _render_ascii(
    cols: tuple[Column, ...],
    headers: list[str],
    body: list[list[str]],
    widths: list[int],
) -> str:
    border = "+" + "+".join("-" * (w + 2) for w in widths) + "+"

    def line(texts: list[str], aligns: list[str]) -> str:
        cells = [f" {_pad(t, w, a)} " for t, w, a in zip(texts, widths, aligns)]
        return "|" + "|".join(cells) + "|"

    header_aligns = ["left"] * len(cols)
    aligns = [col.align for col in cols]
    out = [border, line(headers, header_aligns), border]
    out.extend(line(row, aligns) for row in body)
    out.append(border)
    return "\n".join(out)


def _render_markdown(
    cols: tuple[Column, ...],
    headers: list[str],
    body: list[list[str]],
    widths: list[int],
) -> str:
    def line(texts: list[str], aligns: list[str]) -> str:
        cells = [_pad(t, w, a) for t, w, a in zip(texts, widths, aligns)]
        return "| " + " | ".join(cells) + " |"

    separators: list[str] = []
    for col, w in zip(cols, widths):
        if col.align == "right":
            separators.append("-" * (w - 1) + ":")
        elif col.align == "center":
            separators.append(":" + "-" * (w - 2) + ":")
        else:
            separators.append(":" + "-" * (w - 1))
    aligns = [col.align for col in cols]
    out = [line(headers, ["left"] * len(cols)), "| " + " | ".join(separators) + " |"]
    out.extend(line(row, aligns) for row in body)
    return "\n".join(out)
