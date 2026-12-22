"""Deterministic fixed-width ASCII and Markdown table rendering.

:func:`format_table` turns a header row and body rows into a padded table.
Every column is padded to its widest cell, so the same input always yields
byte-identical output.  Each column is aligned independently: ``"left"`` and
``"right"`` are explicit, while ``"auto"`` (the default) right-aligns a column
when every non-empty cell in it is numeric (see :func:`is_numeric`) and
left-aligns it otherwise.

Two styles are supported:

* ``"ascii"`` draws ``+---+`` borders around the table.
* ``"markdown"`` writes a GitHub-flavoured pipe table whose separator row
  carries the alignment colons.  Literal ``|`` characters in cells are
  escaped as ``\\|``.

Widths are measured in Python ``str`` length (code points), not terminal
display width, so wide East Asian characters may not line up visually.

Invalid input raises :class:`TableFormatError`.  Cells must be ``str``,
``int`` or ``float``; ``bool``, ``None`` and other objects are rejected, and
cells may not contain line breaks.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from typing import Literal

Alignment = Literal["left", "right"]
AlignSpec = Literal["auto", "left", "right"]
TableStyle = Literal["ascii", "markdown"]

STYLES: frozenset[str] = frozenset({"ascii", "markdown"})
ALIGN_SPECS: frozenset[str] = frozenset({"auto", "left", "right"})

_MARKDOWN_MIN_WIDTH = 3
_NUMERIC = re.compile(r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?%?")


class TableFormatError(ValueError):
    """Raised for malformed headers, rows, alignments or cell values."""


def is_numeric(text: str) -> bool:
    """Return whether ``text`` is a plain number such as ``-1.5e3`` or ``42%``.

    Thousands separators and surrounding whitespace are not accepted.
    """
    return _NUMERIC.fullmatch(text) is not None


def format_table(
    headers: Sequence[object],
    rows: Iterable[Sequence[object]] = (),
    *,
    align: Sequence[str] | None = None,
    style: str = "ascii",
) -> str:
    """Render ``headers`` and ``rows`` as a fixed-width table.

    ``align`` optionally gives one of ``"auto"``, ``"left"`` or ``"right"``
    per column; ``None`` means ``"auto"`` everywhere.  ``style`` is
    ``"ascii"`` or ``"markdown"``.  The result has no trailing newline.

    Raises :class:`TableFormatError` for an unknown style, empty or ragged
    rows, an alignment list of the wrong length, or an unsupported cell.
    """
    if style not in STYLES:
        raise TableFormatError(
            f"style must be one of {sorted(STYLES)}, got {style!r}"
        )
    if isinstance(headers, (str, bytes)):
        raise TableFormatError("headers must be a sequence of cells, not a string")
    header_cells = _row_cells(headers, "headers", style)
    if not header_cells:
        raise TableFormatError("at least one column is required")

    body: list[tuple[str, ...]] = []
    for index, row in enumerate(rows):
        if isinstance(row, (str, bytes)):
            raise TableFormatError(f"row {index} must be a sequence of cells")
        cells = _row_cells(row, f"row {index}", style)
        if len(cells) != len(header_cells):
            raise TableFormatError(
                f"row {index} has {len(cells)} cells, expected {len(header_cells)}"
            )
        body.append(cells)

    alignments = tuple(
        _resolve_alignment(spec, [row[column] for row in body])
        for column, spec in enumerate(_align_specs(align, len(header_cells)))
    )
    widths = [
        max(
            [len(header_cells[column])]
            + [len(row[column]) for row in body]
            + ([_MARKDOWN_MIN_WIDTH] if style == "markdown" else [])
        )
        for column in range(len(header_cells))
    ]

    if style == "markdown":
        return _render_markdown(header_cells, body, widths, alignments)
    return _render_ascii(header_cells, body, widths, alignments)


def _align_specs(align: Sequence[str] | None, column_count: int) -> tuple[str, ...]:
    if align is None:
        return ("auto",) * column_count
    if isinstance(align, (str, bytes)):
        raise TableFormatError("align must be a sequence with one entry per column")
    specs = tuple(align)
    if len(specs) != column_count:
        raise TableFormatError(
            f"align has {len(specs)} entries, expected {column_count}"
        )
    for spec in specs:
        if spec not in ALIGN_SPECS:
            raise TableFormatError(
                f"alignment must be one of {sorted(ALIGN_SPECS)}, got {spec!r}"
            )
    return specs


def _resolve_alignment(spec: str, column: Sequence[str]) -> Alignment:
    if spec != "auto":
        return "right" if spec == "right" else "left"
    non_empty = [cell for cell in column if cell]
    if non_empty and all(is_numeric(cell) for cell in non_empty):
        return "right"
    return "left"


def _row_cells(row: object, where: str, style: str) -> tuple[str, ...]:
    if isinstance(row, (str, bytes)) or not isinstance(row, Sequence):
        raise TableFormatError(f"{where} must be a sequence of cells")
    return tuple(_cell_text(value, where, style) for value in row)


def _cell_text(value: object, where: str, style: str) -> str:
    if isinstance(value, bool) or not isinstance(value, (str, int, float)):
        raise TableFormatError(
            f"{where} has an unsupported cell of type {type(value).__name__}"
        )
    text = str(value)
    if "\n" in text or "\r" in text:
        raise TableFormatError(f"{where} has a cell containing a line break")
    if style == "markdown":
        text = text.replace("|", "\\|")
    return text


def _pad(text: str, width: int, alignment: Alignment) -> str:
    return text.rjust(width) if alignment == "right" else text.ljust(width)


def _render_ascii(
    header: tuple[str, ...],
    body: list[tuple[str, ...]],
    widths: list[int],
    alignments: tuple[Alignment, ...],
) -> str:
    rule = "+" + "+".join("-" * (width + 2) for width in widths) + "+"

    def line(cells: Sequence[str], column_alignments: Sequence[Alignment]) -> str:
        padded = (
            _pad(cell, width, alignment)
            for cell, width, alignment in zip(cells, widths, column_alignments)
        )
        return "| " + " | ".join(padded) + " |"

    # Headers follow their column's alignment so each title sits over its data.
    lines = [rule, line(header, alignments), rule]
    if body:
        lines.extend(line(row, alignments) for row in body)
        lines.append(rule)
    return "\n".join(lines)


def _render_markdown(
    header: tuple[str, ...],
    body: list[tuple[str, ...]],
    widths: list[int],
    alignments: tuple[Alignment, ...],
) -> str:
    def line(cells: Sequence[str]) -> str:
        padded = (
            _pad(cell, width, alignment)
            for cell, width, alignment in zip(cells, widths, alignments)
        )
        return "| " + " | ".join(padded) + " |"

    separator = []
    for width, alignment in zip(widths, alignments):
        if alignment == "right":
            separator.append("-" * (width - 1) + ":")
        else:
            separator.append(":" + "-" * (width - 1))
    lines = [line(header), "| " + " | ".join(separator) + " |"]
    lines.extend(line(row) for row in body)
    return "\n".join(lines)
