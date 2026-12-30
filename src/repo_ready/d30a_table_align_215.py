"""Format structured records into deterministic ASCII or Markdown tables.

Pure standard library (variant d30a-215).  :func:`format_table` takes a
sequence of mappings and renders them as rows of a table:

- columns come from explicit :class:`Column` specs, or are inferred from the
  record keys in first-seen order;
- each column is aligned ``left``, ``right`` or ``center``;
- cells longer than a column's ``max_width`` are truncated with ``...``;
- control characters are escaped (``\\n``, ``\\t``, ``\\xNN``), and in Markdown
  so are pipes and backslashes, so every row stays on one line;
- rows keep their input order unless ``sort_by`` names a column, in which case
  numbers sort before strings and empty cells sort last (stable).

Cell values may be ``str``, ``int``, ``float``, ``bool`` or ``None``; ``None``
and missing keys render as empty cells.  Anything else raises ``ValueError``.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

__all__ = [
    "ALIGNMENTS",
    "ELLIPSIS",
    "STYLES",
    "Column",
    "format_table",
]

ALIGNMENTS = ("left", "right", "center")
STYLES = ("ascii", "markdown")
ELLIPSIS = "..."

_MIN_WIDTH = {"ascii": 1, "markdown": 3}
_CONTROL_ESCAPES = {"\n": "\\n", "\r": "\\r", "\t": "\\t"}

Cell = str | int | float | bool | None


@dataclass(frozen=True)
class Column:
    """How one record key is rendered; ``header`` defaults to ``key``."""

    key: str
    header: str | None = None
    align: str = "left"
    max_width: int | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.key, str) or not self.key:
            raise ValueError(f"column key must be a non-empty string, got {self.key!r}")
        if self.header is not None and not isinstance(self.header, str):
            raise ValueError(f"column header must be a string, got {self.header!r}")
        if self.align not in ALIGNMENTS:
            raise ValueError(f"column align must be one of {ALIGNMENTS}, got {self.align!r}")
        if self.max_width is not None and (
            isinstance(self.max_width, bool)
            or not isinstance(self.max_width, int)
            or self.max_width < 1
        ):
            raise ValueError(
                f"column max_width must be a positive integer, got {self.max_width!r}"
            )

    @property
    def title(self) -> str:
        return self.key if self.header is None else self.header


def _escape_tokens(text: str, style: str) -> list[str]:
    """Escape ``text`` into one token per source character."""
    tokens = []
    for char in text:
        if char in _CONTROL_ESCAPES:
            tokens.append(_CONTROL_ESCAPES[char])
        elif ord(char) < 0x20 or ord(char) == 0x7F:
            tokens.append(f"\\x{ord(char):02x}")
        elif style == "markdown" and char in "|\\":
            tokens.append("\\" + char)
        else:
            tokens.append(char)
    return tokens


def _render_text(text: str, style: str, max_width: int | None) -> str:
    """Escape ``text`` and truncate it without splitting an escape sequence."""
    tokens = _escape_tokens(text, style)
    escaped = "".join(tokens)
    if max_width is None or len(escaped) <= max_width:
        return escaped
    marker = ELLIPSIS if max_width > len(ELLIPSIS) else ""
    budget = max_width - len(marker)
    kept = []
    used = 0
    for token in tokens:
        if used + len(token) > budget:
            break
        kept.append(token)
        used += len(token)
    return "".join(kept) + marker


def _cell_text(value: object, key: str, index: int) -> str:
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError(f"record {index} field {key!r} must be finite, got {value!r}")
    if isinstance(value, (str, int, float)):
        return str(value)
    raise ValueError(
        f"record {index} field {key!r} has unsupported type {type(value).__name__}"
    )


def _sort_key(value: Cell) -> tuple[int, str | int | float]:
    if value is None:
        return (2, 0)
    if isinstance(value, str):
        return (1, value)
    return (0, value)


def _validate_records(records: object) -> list[Mapping[str, Cell]]:
    if isinstance(records, (str, bytes, Mapping)) or not isinstance(records, Sequence):
        raise ValueError("records must be a sequence of mappings")
    for index, record in enumerate(records):
        if not isinstance(record, Mapping):
            raise ValueError(f"record {index} must be a mapping, got {type(record).__name__}")
        for key, value in record.items():
            if not isinstance(key, str) or not key:
                raise ValueError(f"record {index} has an invalid key {key!r}")
            _cell_text(value, key, index)
    return list(records)


def _resolve_columns(
    columns: Sequence[Column] | None, records: list[Mapping[str, Cell]]
) -> list[Column]:
    if columns is None:
        keys = dict.fromkeys(key for record in records for key in record)
        return [Column(key) for key in keys]
    if isinstance(columns, (str, bytes)) or not isinstance(columns, Sequence):
        raise ValueError("columns must be a sequence of Column")
    if not columns:
        raise ValueError("columns must not be empty")
    seen: set[str] = set()
    for column in columns:
        if not isinstance(column, Column):
            raise ValueError(f"columns must contain Column instances, got {column!r}")
        if column.key in seen:
            raise ValueError(f"duplicate column key {column.key!r}")
        seen.add(column.key)
    return list(columns)


def _pad(text: str, width: int, align: str) -> str:
    if align == "right":
        return text.rjust(width)
    if align == "center":
        left = (width - len(text)) // 2
        return (" " * left + text).ljust(width)
    return text.ljust(width)


def _markdown_rule(width: int, align: str) -> str:
    if align == "right":
        return "-" * (width - 1) + ":"
    if align == "center":
        return ":" + "-" * (width - 2) + ":"
    return ":" + "-" * (width - 1)


def format_table(
    records: Sequence[Mapping[str, Cell]],
    columns: Sequence[Column] | None = None,
    *,
    style: str = "ascii",
    sort_by: str | None = None,
) -> str:
    """Render ``records`` as a table; lines are joined by ``\\n``.

    Returns ``""`` when no columns are given and none can be inferred.
    Raises ``ValueError`` for malformed records, columns, style or sort key.
    """
    if style not in STYLES:
        raise ValueError(f"style must be one of {STYLES}, got {style!r}")
    rows = _validate_records(records)
    resolved = _resolve_columns(columns, rows)
    if not resolved:
        return ""
    if sort_by is not None:
        if not isinstance(sort_by, str) or sort_by not in {c.key for c in resolved}:
            raise ValueError(f"sort_by must name a column, got {sort_by!r}")
        rows = sorted(rows, key=lambda record: _sort_key(record.get(sort_by)))

    header = [_render_text(c.title, style, c.max_width) for c in resolved]
    body = [
        [
            _render_text(_cell_text(record.get(c.key), c.key, index), style, c.max_width)
            for c in resolved
        ]
        for index, record in enumerate(rows)
    ]
    widths = [
        max([_MIN_WIDTH[style], len(header[i])] + [len(row[i]) for row in body])
        for i in range(len(resolved))
    ]

    def line(cells: list[str]) -> str:
        padded = (_pad(text, w, c.align) for text, w, c in zip(cells, widths, resolved))
        return "| " + " | ".join(padded) + " |"

    if style == "markdown":
        rules = (_markdown_rule(w, c.align) for w, c in zip(widths, resolved))
        lines = [line(header), "| " + " | ".join(rules) + " |", *(line(row) for row in body)]
    else:
        border = "+" + "+".join("-" * (w + 2) for w in widths) + "+"
        lines = [border, line(header), border, *(line(row) for row in body), border]
    return "\n".join(lines)
