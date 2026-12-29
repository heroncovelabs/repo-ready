"""Render structured records as deterministic ASCII or Markdown tables.

Pure standard library (variant d29a-075, ``table_align``).

:func:`render_table` takes records as mappings from column key to value and
returns a single string.  Behaviour:

- Columns are either given explicitly as :class:`Column` objects (their order
  is the output order) or inferred from the records: keys in first-seen order.
- Cell values may be ``str``, ``int``, ``float`` (finite), ``bool`` or
  ``None``.  ``None`` renders as an empty cell, ``True``/``False`` as
  ``true``/``false``.  Any other type is rejected with :class:`TypeError`.
- Missing keys render as empty cells.  Keys that are not columns are ignored,
  but every record is still validated in full.
- Control characters (including newlines and tabs) become single spaces.
  Markdown output additionally escapes ``\\`` and ``|``.
- Widths are measured in characters of the rendered cell text.  A column with
  ``max_width`` is truncated to that width; truncated text ends in ``...``
  when there is room for it.  Escape sequences are never split.
- Alignment is ``left``, ``right`` or ``center`` per column.

Malformed arguments raise :class:`TypeError` (wrong type) or
:class:`ValueError` (right type, invalid value).
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

__all__ = [
    "ALIGNMENTS",
    "STYLES",
    "Column",
    "escape_cell",
    "render_table",
]

Alignment = Literal["left", "right", "center"]
Style = Literal["ascii", "markdown"]

#: Supported column alignments.
ALIGNMENTS: tuple[str, ...] = ("left", "right", "center")
#: Supported table styles.
STYLES: tuple[str, ...] = ("ascii", "markdown")

_ELLIPSIS = "..."
_CellValue = str | int | float | bool | None


@dataclass(frozen=True)
class Column:
    """One output column.

    ``key`` selects the value from each record.  ``header`` defaults to the
    key.  ``max_width`` (a positive ``int``) truncates cells in this column.
    """

    key: str
    header: str | None = None
    align: Alignment = "left"
    max_width: int | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.key, str):
            raise TypeError(f"Column.key must be a str, got {type(self.key).__name__}")
        if not self.key:
            raise ValueError("Column.key must not be empty")
        if self.header is not None and not isinstance(self.header, str):
            raise TypeError(
                f"Column.header must be a str or None, got {type(self.header).__name__}"
            )
        if not isinstance(self.align, str):
            raise TypeError(f"Column.align must be a str, got {type(self.align).__name__}")
        if self.align not in ALIGNMENTS:
            raise ValueError(f"Column.align must be one of {ALIGNMENTS}, got {self.align!r}")
        if self.max_width is not None:
            if isinstance(self.max_width, bool) or not isinstance(self.max_width, int):
                raise TypeError(
                    "Column.max_width must be an int or None, "
                    f"got {type(self.max_width).__name__}"
                )
            if self.max_width < 1:
                raise ValueError(f"Column.max_width must be >= 1, got {self.max_width}")


def _check_style(style: object) -> str:
    if not isinstance(style, str):
        raise TypeError(f"style must be a str, got {type(style).__name__}")
    if style not in STYLES:
        raise ValueError(f"style must be one of {STYLES}, got {style!r}")
    return style


def _format_value(value: object) -> str:
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"cell values must be finite floats, got {value!r}")
        return repr(value)
    if isinstance(value, str):
        return value
    raise TypeError(
        "cell values must be str, int, float, bool or None, "
        f"got {type(value).__name__}"
    )


def _tokens(text: str, style: str) -> list[str]:
    """Split ``text`` into display units that escaping never breaks apart."""
    out: list[str] = []
    for ch in text:
        if ord(ch) < 32 or ord(ch) == 127:
            out.append(" ")
        elif style == "markdown" and ch == "\\":
            out.append("\\\\")
        elif style == "markdown" and ch == "|":
            out.append("\\|")
        else:
            out.append(ch)
    return out


def escape_cell(value: _CellValue, *, style: Style = "markdown") -> str:
    """Return ``value`` as it appears in a table cell, before truncation."""
    return "".join(_tokens(_format_value(value), _check_style(style)))


def _fit(tokens: list[str], max_width: int | None) -> list[str]:
    total = sum(len(t) for t in tokens)
    if max_width is None or total <= max_width:
        return tokens
    if max_width <= len(_ELLIPSIS):
        budget, suffix = max_width, []
    else:
        budget, suffix = max_width - len(_ELLIPSIS), list(_ELLIPSIS)
    out: list[str] = []
    used = 0
    for tok in tokens:
        if used + len(tok) > budget:
            break
        out.append(tok)
        used += len(tok)
    return out + suffix


def _pad(text: str, width: int, align: str) -> str:
    gap = width - len(text)
    if align == "right":
        return " " * gap + text
    if align == "center":
        left = gap // 2
        return " " * left + text + " " * (gap - left)
    return text + " " * gap


def _separator(align: str, width: int) -> str:
    w = max(width, 3)
    if align == "right":
        return "-" * (w - 1) + ":"
    if align == "center":
        return ":" + "-" * (w - 2) + ":"
    return ":" + "-" * (w - 1)


def _validate_columns(columns: object) -> list[Column] | None:
    if columns is None:
        return None
    if isinstance(columns, (str, bytes, Mapping)) or not isinstance(columns, Sequence):
        raise TypeError(f"columns must be a sequence of Column, got {type(columns).__name__}")
    checked: list[Column] = []
    seen: set[str] = set()
    for col in columns:
        if not isinstance(col, Column):
            raise TypeError(f"columns must contain Column objects, got {type(col).__name__}")
        if col.key in seen:
            raise ValueError(f"duplicate column key: {col.key!r}")
        seen.add(col.key)
        checked.append(col)
    return checked


def _validate_rows(rows: object) -> list[dict[str, str]]:
    if isinstance(rows, (str, bytes, Mapping)) or not isinstance(rows, Iterable):
        raise TypeError(f"rows must be an iterable of mappings, got {type(rows).__name__}")
    records: list[dict[str, str]] = []
    for index, record in enumerate(rows):
        if not isinstance(record, Mapping):
            raise TypeError(f"row {index} must be a mapping, got {type(record).__name__}")
        formatted: dict[str, str] = {}
        for key, value in record.items():
            if not isinstance(key, str):
                raise TypeError(f"row {index} has a non-str key: {key!r}")
            try:
                formatted[key] = _format_value(value)
            except (TypeError, ValueError) as exc:
                raise type(exc)(f"row {index}, key {key!r}: {exc}") from None
        records.append(formatted)
    return records


def _infer_columns(records: list[dict[str, str]]) -> list[Column]:
    keys: dict[str, None] = {}
    for record in records:
        for key in record:
            keys.setdefault(key, None)
    return [Column(key=key) for key in keys]


def render_table(
    rows: Sequence[Mapping[str, _CellValue]] | object,
    columns: Sequence[Column] | None = None,
    *,
    style: Style = "ascii",
) -> str:
    """Render ``rows`` as an ``ascii`` or ``markdown`` table.

    Returns ``""`` when there are no columns (no ``columns`` given and no keys
    in ``rows``, or an empty ``columns`` sequence).  Otherwise returns the
    header, the separator and one line per row, joined with ``"\\n"``.

    Raises :class:`TypeError` for wrong argument or value types and
    :class:`ValueError` for invalid values (bad style, duplicate column keys,
    non-finite floats).
    """
    _check_style(style)
    checked = _validate_columns(columns)
    records = _validate_rows(rows)
    cols = _infer_columns(records) if checked is None else checked
    if not cols:
        return ""

    headers = [
        _fit(_tokens(col.key if col.header is None else col.header, style), col.max_width)
        for col in cols
    ]
    body = [
        [
            _fit(_tokens(record.get(col.key, ""), style), col.max_width)
            for col in cols
        ]
        for record in records
    ]
    widths = [
        max([len(headers[j])] + [len(row[j]) for row in body] + [0])
        for j in range(len(cols))
    ]

    def join(cells: list[list[str]]) -> list[str]:
        return [
            _pad("".join(cell), widths[j], cols[j].align) for j, cell in enumerate(cells)
        ]

    header_texts = join(headers)
    row_texts = [join(row) for row in body]

    if style == "markdown":
        lines = ["| " + " | ".join(header_texts) + " |"]
        lines.append(
            "| " + " | ".join(_separator(c.align, w) for c, w in zip(cols, widths)) + " |"
        )
        lines.extend("| " + " | ".join(texts) + " |" for texts in row_texts)
        return "\n".join(lines)

    border = "+" + "+".join("-" * (w + 2) for w in widths) + "+"
    lines = [border, "| " + " | ".join(header_texts) + " |", border]
    lines.extend("| " + " | ".join(texts) + " |" for texts in row_texts)
    lines.append(border)
    return "\n".join(lines)
