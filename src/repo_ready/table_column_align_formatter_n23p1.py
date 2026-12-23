"""Format rows into deterministic fixed-width ASCII or Markdown tables.

Column alignment is ``left``, ``right`` or ``auto`` (right when every non-empty
body cell of the column is numeric, otherwise left).  Invalid input raises
:class:`TableFormatError`.  Only the standard library is used.
"""

from __future__ import annotations

import unicodedata
from collections.abc import Sequence
from typing import Any

__all__ = ["ALIGNMENTS", "STYLES", "TableFormatError", "format_table", "is_numeric"]

ALIGNMENTS = ("left", "right", "auto")
STYLES = ("ascii", "markdown")


class TableFormatError(ValueError):
    """Raised when table input is invalid."""


def is_numeric(value: Any) -> bool:
    """Return True for ints/floats (not bool) and numeric-looking strings."""
    if isinstance(value, bool):
        return False
    if isinstance(value, (int, float)):
        return True
    if isinstance(value, str):
        text = value.strip().replace(",", "")
        if not text or text.lower() in {"nan", "inf", "+inf", "-inf", "infinity"}:
            return False
        if "_" in text:
            return False
        try:
            float(text)
        except ValueError:
            return False
        return True
    return False


def _cell_text(value: Any, markdown: bool) -> str:
    if value is None:
        text = ""
    elif isinstance(value, (str, int, float, bool)):
        text = str(value)
    else:
        raise TableFormatError(f"unsupported cell type: {type(value).__name__}")
    for ch in text:
        if unicodedata.category(ch) == "Cc":
            raise TableFormatError("cell contains control character")
    if markdown:
        text = text.replace("|", "\\|")
    return text


def _width(text: str) -> int:
    return sum(
        0 if unicodedata.combining(c) else (2 if unicodedata.east_asian_width(c) in "WF" else 1)
        for c in text
    )


def _pad(text: str, width: int, right: bool) -> str:
    gap = " " * (width - _width(text))
    return gap + text if right else text + gap


def format_table(
    headers: Sequence[str],
    rows: Sequence[Sequence[Any]],
    *,
    style: str = "ascii",
    align: Sequence[str] | str = "auto",
) -> str:
    """Render ``rows`` under ``headers`` and return the table (no trailing newline)."""
    if style not in STYLES:
        raise TableFormatError(f"unknown style: {style!r}")
    if isinstance(headers, str) or not isinstance(headers, Sequence):
        raise TableFormatError("headers must be a sequence of strings")
    if not headers:
        raise TableFormatError("headers must not be empty")
    if isinstance(rows, str) or not isinstance(rows, Sequence):
        raise TableFormatError("rows must be a sequence of rows")
    ncols = len(headers)
    for h in headers:
        if not isinstance(h, str):
            raise TableFormatError("headers must be strings")
    if isinstance(align, str):
        aligns = [align] * ncols
    else:
        aligns = list(align)
        if len(aligns) != ncols:
            raise TableFormatError("align length must match number of columns")
    for a in aligns:
        if a not in ALIGNMENTS:
            raise TableFormatError(f"unknown alignment: {a!r}")
    markdown = style == "markdown"
    raw_rows: list[Sequence[Any]] = []
    for i, row in enumerate(rows):
        if isinstance(row, (str, bytes)) or not isinstance(row, Sequence):
            raise TableFormatError(f"row {i} must be a sequence")
        if len(row) != ncols:
            raise TableFormatError(f"row {i} has {len(row)} cells, expected {ncols}")
        raw_rows.append(row)

    head = [_cell_text(h, markdown) for h in headers]
    body = [[_cell_text(c, markdown) for c in row] for row in raw_rows]
    right: list[bool] = []
    for j, a in enumerate(aligns):
        if a == "auto":
            vals = [r[j] for r in raw_rows if r[j] is not None and str(r[j]).strip() != ""]
            right.append(bool(vals) and all(is_numeric(v) for v in vals))
        else:
            right.append(a == "right")
    min_w = 3 if markdown else 1
    widths = [
        max([min_w, _width(head[j])] + [_width(r[j]) for r in body]) for j in range(ncols)
    ]

    def line(cells: list[str]) -> str:
        parts = [_pad(c, widths[j], right[j]) for j, c in enumerate(cells)]
        return "| " + " | ".join(parts) + " |"

    if markdown:
        sep = [
            "-" * (widths[j] - 1) + ":" if right[j] else ":" + "-" * (widths[j] - 1)
            for j in range(ncols)
        ]
        out = [line(head), "| " + " | ".join(sep) + " |"]
    else:
        border = "+" + "+".join("-" * (w + 2) for w in widths) + "+"
        out = [border, line(head), border]
    out.extend(line(r) for r in body)
    if not markdown:
        out.append(border)
    return "\n".join(out)
