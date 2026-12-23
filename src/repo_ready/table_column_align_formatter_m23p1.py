"""Deterministic fixed-width ASCII and Markdown tables with column alignment.

``format_table`` renders a header row plus data rows either as a boxed ASCII
grid (``style="ascii"``) or as a GitHub-flavoured Markdown table
(``style="markdown"``).  Every column is padded to the width of its widest
cell, so the output is fixed-width and byte-identical for identical input.

Column alignment is either given explicitly (``"left"`` / ``"right"`` per
column) or inferred: a column whose non-empty cells are all numbers (``int``,
``float`` or ``Decimal``; ``bool`` is not a number here) is right-aligned,
every other column is left-aligned.

Invalid input is rejected explicitly: ``TypeError`` for values of the wrong
type and ``ValueError`` for values of the right type that cannot be rendered
(ragged rows, non-printable text, non-finite numbers, unknown styles or
alignments).  Only the standard library is used.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from decimal import Decimal
from typing import Union

__all__ = [
    "ALIGNMENTS",
    "STYLES",
    "Cell",
    "format_cell",
    "format_table",
    "infer_alignments",
]

ALIGNMENTS = ("left", "right")
STYLES = ("ascii", "markdown")
# Markdown requires at least three dashes in each delimiter cell.
_MARKDOWN_MIN_WIDTH = 3

Cell = Union[str, int, float, Decimal, None]


def _is_number(value: object) -> bool:
    return isinstance(value, (int, float, Decimal)) and not isinstance(value, bool)


def format_cell(value: Cell, *, float_precision: int | None = None) -> str:
    """Return the display text of a single cell.

    ``None`` renders as an empty string.  Floats render with ``repr`` unless
    ``float_precision`` fixes the number of decimal places.  Text must be
    printable (no newlines, tabs or other control characters).
    """
    if float_precision is not None:
        if isinstance(float_precision, bool) or not isinstance(float_precision, int):
            raise TypeError("float_precision must be an int or None")
        if float_precision < 0:
            raise ValueError("float_precision must be non-negative")
    if value is None:
        return ""
    if isinstance(value, str):
        if not value.isprintable():
            raise ValueError(f"cell text must be printable: {value!r}")
        return value
    if isinstance(value, bool) or not _is_number(value):
        raise TypeError(f"unsupported cell type: {type(value).__name__}")
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"cell number must be finite: {value!r}")
        return repr(value) if float_precision is None else f"{value:.{float_precision}f}"
    if not value.is_finite():
        raise ValueError(f"cell number must be finite: {value!r}")
    return str(value) if float_precision is None else f"{value:.{float_precision}f}"


def _validate_rows(headers: Sequence[str], rows: Sequence[Sequence[Cell]]) -> None:
    if isinstance(headers, str) or not isinstance(headers, Sequence):
        raise TypeError("headers must be a sequence of strings")
    if not headers:
        raise ValueError("headers must not be empty")
    for header in headers:
        if not isinstance(header, str):
            raise TypeError(f"header must be a string: {header!r}")
    if isinstance(rows, str) or not isinstance(rows, Sequence):
        raise TypeError("rows must be a sequence of row sequences")
    for index, row in enumerate(rows):
        if isinstance(row, str) or not isinstance(row, Sequence):
            raise TypeError(f"row {index} must be a sequence of cells")
        if len(row) != len(headers):
            raise ValueError(f"row {index} has {len(row)} cells, expected {len(headers)}")


def infer_alignments(headers: Sequence[str], rows: Sequence[Sequence[Cell]]) -> list[str]:
    """Return ``"right"`` for all-numeric columns and ``"left"`` otherwise.

    Empty (``None``) cells are ignored; a column with no numbers at all is
    left-aligned.
    """
    _validate_rows(headers, rows)
    alignments = []
    for column in range(len(headers)):
        values = [row[column] for row in rows if row[column] is not None]
        numeric = bool(values) and all(_is_number(value) for value in values)
        alignments.append("right" if numeric else "left")
    return alignments


def _resolve_alignments(
    align: Sequence[str] | None, headers: Sequence[str], rows: Sequence[Sequence[Cell]]
) -> list[str]:
    if align is None:
        return infer_alignments(headers, rows)
    if isinstance(align, str) or not isinstance(align, Sequence):
        raise TypeError("align must be a sequence of alignment names or None")
    if len(align) != len(headers):
        raise ValueError(f"align has {len(align)} entries, expected {len(headers)}")
    for value in align:
        if value not in ALIGNMENTS:
            raise ValueError(f"unknown alignment {value!r}; expected one of {ALIGNMENTS}")
    return list(align)


def _pad(text: str, width: int, alignment: str) -> str:
    return text.rjust(width) if alignment == "right" else text.ljust(width)


def _line(cells: Sequence[str], widths: Sequence[int], alignments: Sequence[str]) -> str:
    padded = (_pad(cell, width, a) for cell, width, a in zip(cells, widths, alignments))
    return "| " + " | ".join(padded) + " |"


def format_table(
    headers: Sequence[str],
    rows: Sequence[Sequence[Cell]],
    *,
    style: str = "ascii",
    align: Sequence[str] | None = None,
    float_precision: int | None = None,
) -> str:
    """Render ``headers`` and ``rows`` as a fixed-width table string.

    ``style`` is ``"ascii"`` or ``"markdown"``.  ``align`` optionally gives one
    of :data:`ALIGNMENTS` per column; when omitted, alignment is inferred with
    :func:`infer_alignments`.  The result has no trailing newline.
    """
    if style not in STYLES:
        raise ValueError(f"unknown style {style!r}; expected one of {STYLES}")
    _validate_rows(headers, rows)
    alignments = _resolve_alignments(align, headers, rows)
    header_cells = [format_cell(header) for header in headers]
    body = [[format_cell(cell, float_precision=float_precision) for cell in row] for row in rows]
    if style == "markdown":
        header_cells = [cell.replace("|", "\\|") for cell in header_cells]
        body = [[cell.replace("|", "\\|") for cell in row] for row in body]

    min_width = _MARKDOWN_MIN_WIDTH if style == "markdown" else 0
    widths = [
        max([min_width, len(header_cells[column])] + [len(row[column]) for row in body])
        for column in range(len(headers))
    ]

    if style == "markdown":
        delimiters = [
            "-" * (width - 1) + ":" if a == "right" else ":" + "-" * (width - 1)
            for width, a in zip(widths, alignments)
        ]
        lines = [
            _line(header_cells, widths, alignments),
            "| " + " | ".join(delimiters) + " |",
        ]
        lines.extend(_line(row, widths, alignments) for row in body)
        return "\n".join(lines)

    border = "+" + "+".join("-" * (width + 2) for width in widths) + "+"
    lines = [border, _line(header_cells, widths, alignments), border]
    lines.extend(_line(row, widths, alignments) for row in body)
    if body:
        lines.append(border)
    return "\n".join(lines)
