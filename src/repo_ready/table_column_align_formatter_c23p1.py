"""Deterministic fixed-width ASCII and Markdown tables with column alignment.

``format_table`` renders a header row plus data rows either as a boxed ASCII
table (``style="ascii"``) or as a GitHub-flavoured Markdown pipe table
(``style="markdown"``).  Each column is padded to the width of its widest
cell.  Alignment is either given explicitly per column (``"left"`` or
``"right"``) or inferred by ``infer_alignments``: a column whose non-empty
cells are all numbers (``int`` or ``float``, but not ``bool``) is
right-aligned, every other column is left-aligned.

Cells may be ``str``, ``int``, ``float``, ``bool`` or ``None`` (rendered as an
empty cell).  Anything else, non-finite floats, non-printable characters and
ragged rows are rejected with ``TypeError`` or ``ValueError`` instead of being
silently coerced.  Output lines are joined with ``"\\n"`` without a trailing
newline, so identical input always yields identical output.  Only the
standard library is used.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Union

__all__ = [
    "ALIGNMENTS",
    "STYLES",
    "Cell",
    "format_cell",
    "format_table",
    "infer_alignments",
]

Cell = Union[str, int, float, bool, None]

ALIGNMENTS = ("left", "right")
STYLES = ("ascii", "markdown")
# Markdown separator cells need at least three characters (e.g. ``:--``).
_MARKDOWN_MIN_WIDTH = 3


def _is_number(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def format_cell(value: Cell) -> str:
    """Return the deterministic text for one cell value.

    ``None`` becomes ``""``, booleans become ``"true"``/``"false"``, integers
    and floats use ``str``.  Raises ``TypeError`` for unsupported types and
    ``ValueError`` for non-finite floats or non-printable characters.
    """
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"non-finite float cell: {value!r}")
        return str(value)
    if isinstance(value, str):
        if not value.isprintable():
            raise ValueError(f"cell contains non-printable characters: {value!r}")
        return value
    raise TypeError(f"unsupported cell type: {type(value).__name__}")


def _validate_rows(headers: Sequence[str], rows: Sequence[Sequence[Cell]]) -> None:
    if isinstance(headers, str) or not isinstance(headers, Sequence):
        raise TypeError("headers must be a sequence of strings")
    if not headers:
        raise ValueError("headers must not be empty")
    for header in headers:
        if not isinstance(header, str):
            raise TypeError(f"header must be a string, got {type(header).__name__}")
    if isinstance(rows, str) or not isinstance(rows, Sequence):
        raise TypeError("rows must be a sequence of row sequences")
    for index, row in enumerate(rows):
        if isinstance(row, str) or not isinstance(row, Sequence):
            raise TypeError(f"row {index} must be a sequence of cells")
        if len(row) != len(headers):
            raise ValueError(
                f"row {index} has {len(row)} cells, expected {len(headers)}"
            )


def infer_alignments(
    headers: Sequence[str], rows: Sequence[Sequence[Cell]]
) -> list[str]:
    """Return ``"right"`` for all-numeric columns and ``"left"`` otherwise.

    ``None`` cells are ignored; a column with no numeric cell at all is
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
    headers: Sequence[str],
    rows: Sequence[Sequence[Cell]],
    align: Sequence[str] | None,
) -> list[str]:
    if align is None:
        return infer_alignments(headers, rows)
    if isinstance(align, str) or not isinstance(align, Sequence):
        raise TypeError("align must be a sequence of alignment names")
    if len(align) != len(headers):
        raise ValueError(
            f"align has {len(align)} entries, expected {len(headers)}"
        )
    for entry in align:
        if entry not in ALIGNMENTS:
            raise ValueError(f"unknown alignment {entry!r}; expected one of {ALIGNMENTS}")
    return list(align)


def _pad(text: str, width: int, alignment: str) -> str:
    return text.rjust(width) if alignment == "right" else text.ljust(width)


def _join_row(
    cells: Sequence[str], widths: Sequence[int], alignments: Sequence[str]
) -> str:
    padded = [
        _pad(cell, width, alignment)
        for cell, width, alignment in zip(cells, widths, alignments)
    ]
    return "| " + " | ".join(padded) + " |"


def _markdown_separator(width: int, alignment: str) -> str:
    if alignment == "right":
        return "-" * (width - 1) + ":"
    return ":" + "-" * (width - 1)


def format_table(
    headers: Sequence[str],
    rows: Sequence[Sequence[Cell]],
    *,
    style: str = "ascii",
    align: Sequence[str] | None = None,
) -> str:
    """Render ``headers`` and ``rows`` as a fixed-width table.

    ``style`` is ``"ascii"`` (boxed with ``+``/``-`` borders) or
    ``"markdown"`` (pipe table with an alignment separator row; ``|`` in
    cells is escaped as ``\\|``).  ``align`` overrides the inferred per-column
    alignment.  Header cells follow their column's alignment.
    """
    if style not in STYLES:
        raise ValueError(f"unknown style {style!r}; expected one of {STYLES}")
    _validate_rows(headers, rows)
    alignments = _resolve_alignments(headers, rows, align)

    text_rows = [[format_cell(header) for header in headers]]
    text_rows.extend([format_cell(value) for value in row] for row in rows)
    if style == "markdown":
        text_rows = [[cell.replace("|", "\\|") for cell in row] for row in text_rows]

    min_width = _MARKDOWN_MIN_WIDTH if style == "markdown" else 0
    widths = [
        max(min_width, *(len(row[column]) for row in text_rows))
        for column in range(len(headers))
    ]

    header_line = _join_row(text_rows[0], widths, alignments)
    body_lines = [_join_row(row, widths, alignments) for row in text_rows[1:]]

    if style == "markdown":
        separators = [_markdown_separator(width, a) for width, a in zip(widths, alignments)]
        separator_line = "| " + " | ".join(separators) + " |"
        return "\n".join([header_line, separator_line, *body_lines])

    border = "+" + "+".join("-" * (width + 2) for width in widths) + "+"
    lines = [border, header_line, border]
    if body_lines:
        lines.extend(body_lines)
        lines.append(border)
    return "\n".join(lines)
