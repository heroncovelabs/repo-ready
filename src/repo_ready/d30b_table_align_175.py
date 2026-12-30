"""Format structured records into deterministic ASCII or Markdown tables.

Variant d30b-175.  Pure standard library.  :func:`format_table` renders an
iterable of mappings using an explicit list of :class:`Column` definitions
(or plain key strings as a shorthand):

- ``style="ascii"`` draws a ``+---+`` bordered grid;
- ``style="markdown"`` emits a GitHub-flavoured pipe table whose separator row
  carries the column alignment (``:---``, ``---:``, ``:---:``).

Cell values must be ``str``, ``int``, finite ``float``, ``bool`` or ``None``.
Missing keys and ``None`` render as the ``missing`` placeholder.  Backslashes
and control characters are escaped (``\\n``, ``\\t``, ``\\x1b``...) so every
record stays on one line, and Markdown output also escapes ``|``.

``max_width`` bounds the rendered width of a column's header and cells; longer
text is cut and suffixed with ``...`` (or hard-cut when ``max_width`` is 3 or
less).  Truncation never splits an escape sequence.  Widths are measured in
code points.

Rows keep their input order unless ``sort_by`` names columns to sort on; the
sort is stable and orders numbers before strings before missing values, so
the output is deterministic.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass

__all__ = ["ALIGNMENTS", "ELLIPSIS", "STYLES", "Cell", "Column", "format_table"]

ALIGNMENTS = ("left", "right", "center")
STYLES = ("ascii", "markdown")
ELLIPSIS = "..."

Cell = str | int | float | bool | None

_NAMED_ESCAPES = {"\\": "\\\\", "\n": "\\n", "\r": "\\r", "\t": "\\t"}
_MARKDOWN_MIN_WIDTH = 3


@dataclass(frozen=True)
class Column:
    """One table column: the record ``key`` to read and how to display it."""

    key: str
    header: str | None = None
    align: str = "left"
    max_width: int | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.key, str) or not self.key.strip():
            raise ValueError(f"column key must be a non-empty string, got {self.key!r}")
        if self.header is not None and not isinstance(self.header, str):
            raise TypeError(f"column header must be a string or None, got {self.header!r}")
        if not isinstance(self.align, str) or self.align not in ALIGNMENTS:
            raise ValueError(f"align must be one of {ALIGNMENTS}, got {self.align!r}")
        if self.max_width is not None:
            if isinstance(self.max_width, bool) or not isinstance(self.max_width, int):
                raise TypeError(f"max_width must be an int or None, got {self.max_width!r}")
            if self.max_width < 1:
                raise ValueError(f"max_width must be at least 1, got {self.max_width}")

    @property
    def title(self) -> str:
        """The header text, defaulting to the key."""
        return self.key if self.header is None else self.header


def format_table(
    records: Iterable[Mapping[str, Cell]],
    columns: Sequence[Column | str],
    *,
    style: str = "ascii",
    sort_by: Sequence[str] = (),
    missing: str = "",
) -> str:
    """Render ``records`` as an ASCII or Markdown table ending in a newline."""
    if not isinstance(style, str) or style not in STYLES:
        raise ValueError(f"style must be one of {STYLES}, got {style!r}")
    if not isinstance(missing, str):
        raise TypeError(f"missing must be a string, got {missing!r}")
    cols = _normalize_columns(columns)
    keys = [col.key for col in cols]
    sort_indices = _sort_indices(sort_by, keys)

    rows = [_normalize_record(record, keys) for record in records]
    rows.sort(key=lambda row: tuple(_sort_key(row[i]) for i in sort_indices))

    header = [_fit(_escape(col.title, style), col.max_width) for col in cols]
    body = [
        [_fit(_escape(_stringify(value, missing), style), col.max_width) for col, value in zip(cols, row)]
        for row in rows
    ]
    floor = _MARKDOWN_MIN_WIDTH if style == "markdown" else 0
    widths = [max([floor, len(header[i])] + [len(cells[i]) for cells in body]) for i in range(len(cols))]
    aligns = [col.align for col in cols]

    def line(cells: list[str]) -> str:
        padded = (_pad(cell, width, align) for cell, width, align in zip(cells, widths, aligns))
        return "| " + " | ".join(padded) + " |"

    if style == "markdown":
        rule = "| " + " | ".join(_rule(width, align) for width, align in zip(widths, aligns)) + " |"
        lines = [line(header), rule, *(line(cells) for cells in body)]
    else:
        border = "+" + "+".join("-" * (width + 2) for width in widths) + "+"
        lines = [border, line(header), border]
        if body:
            lines.extend(line(cells) for cells in body)
            lines.append(border)
    return "\n".join(lines) + "\n"


def _normalize_columns(columns: Sequence[Column | str]) -> list[Column]:
    if isinstance(columns, (str, bytes)) or not isinstance(columns, Sequence):
        raise TypeError("columns must be a list or tuple of Column objects or keys")
    if not columns:
        raise ValueError("at least one column is required")
    cols: list[Column] = []
    for col in columns:
        if isinstance(col, str):
            col = Column(col)
        elif not isinstance(col, Column):
            raise TypeError(f"column must be a Column or a string key, got {col!r}")
        cols.append(col)
    keys = [col.key for col in cols]
    duplicates = sorted({key for key in keys if keys.count(key) > 1})
    if duplicates:
        raise ValueError(f"duplicate column keys: {duplicates}")
    return cols


def _sort_indices(sort_by: Sequence[str], keys: list[str]) -> list[int]:
    if isinstance(sort_by, (str, bytes)) or not isinstance(sort_by, Sequence):
        raise TypeError("sort_by must be a list or tuple of column keys")
    indices: list[int] = []
    for key in sort_by:
        if not isinstance(key, str) or key not in keys:
            raise ValueError(f"sort_by key {key!r} is not a column")
        index = keys.index(key)
        if index in indices:
            raise ValueError(f"sort_by key {key!r} is repeated")
        indices.append(index)
    return indices


def _normalize_record(record: object, keys: list[str]) -> tuple[Cell, ...]:
    if not isinstance(record, Mapping):
        raise TypeError(f"record must be a mapping, got {type(record).__name__}")
    values: list[Cell] = []
    for key in keys:
        value = record.get(key)
        if value is not None and not isinstance(value, (str, int, float)):
            raise TypeError(f"unsupported value for {key!r}: {type(value).__name__}")
        if isinstance(value, float) and not math.isfinite(value):
            raise ValueError(f"non-finite float for {key!r}: {value!r}")
        values.append(value)
    return tuple(values)


def _sort_key(value: Cell) -> tuple[int, int | float | str]:
    if value is None:
        return (2, "")
    if isinstance(value, str):
        return (1, value)
    return (0, value)


def _stringify(value: Cell, missing: str) -> str:
    if value is None:
        return missing
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float):
        return repr(value)
    return str(value)


def _escape(text: str, style: str) -> list[str]:
    """Split ``text`` into escaped tokens, one per source character."""
    tokens: list[str] = []
    for char in text:
        if char in _NAMED_ESCAPES:
            tokens.append(_NAMED_ESCAPES[char])
        elif ord(char) < 0x20 or ord(char) == 0x7F:
            tokens.append(f"\\x{ord(char):02x}")
        elif char == "|" and style == "markdown":
            tokens.append("\\|")
        else:
            tokens.append(char)
    return tokens


def _fit(tokens: list[str], max_width: int | None) -> str:
    text = "".join(tokens)
    if max_width is None or len(text) <= max_width:
        return text
    marker = ELLIPSIS if max_width > len(ELLIPSIS) else ""
    budget = max_width - len(marker)
    kept: list[str] = []
    used = 0
    for token in tokens:
        if used + len(token) > budget:
            break
        kept.append(token)
        used += len(token)
    return "".join(kept) + marker


def _pad(text: str, width: int, align: str) -> str:
    gap = width - len(text)
    if align == "right":
        return " " * gap + text
    if align == "center":
        left = gap // 2
        return " " * left + text + " " * (gap - left)
    return text + " " * gap


def _rule(width: int, align: str) -> str:
    if align == "right":
        return "-" * (width - 1) + ":"
    if align == "center":
        return ":" + "-" * (width - 2) + ":"
    return ":" + "-" * (width - 1)
