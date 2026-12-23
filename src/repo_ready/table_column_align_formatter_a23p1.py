"""Format rows as deterministic fixed-width ASCII or Markdown tables.

Pure standard library.  :func:`format_table` takes ``headers`` (a sequence of
non-empty strings) and ``rows`` (sequences of the same length whose cells are
``str``, ``int`` or ``float``) and returns the table as one string ending with
a newline.

Alignment is chosen per column with ``alignments``: a sequence holding one
``"left"`` or ``"right"`` per column, or ``None`` (the default) to right-align
every column whose non-empty cells are all numeric and left-align the rest.
Headers follow the alignment of their column.

Styles:

- ``"ascii"``: a grid drawn with ``+``, ``-`` and ``|``.
- ``"markdown"``: a pipe table whose alignment row uses ``:---`` for left and
  ``---:`` for right; ``|`` inside a cell is escaped as ``\\|``.

Every cell is padded to the widest cell of its column, so lines never carry
trailing whitespace.  Malformed input raises :class:`ValueError`.
"""

from __future__ import annotations

import re
from collections.abc import Sequence

__all__ = ["ALIGNMENTS", "STYLES", "format_table", "is_numeric"]

#: Supported column alignments.
ALIGNMENTS = ("left", "right")

#: Supported table styles.
STYLES = ("ascii", "markdown")

_NUMERIC = re.compile(r"[+-]?(\d+(\.\d*)?|\.\d+)([eE][+-]?\d+)?")
_MIN_MARKDOWN_WIDTH = 3


def is_numeric(value: str) -> bool:
    """Return ``True`` when ``value`` (ignoring surrounding spaces) is a plain number.

    Accepts an optional sign, integers, decimals and an optional exponent, such
    as ``"-3"``, ``"+.5"``, ``"1."`` or ``"2e3"``.  Thousands separators, empty
    text and anything else are not numeric.
    """
    return bool(_NUMERIC.fullmatch(value.strip()))


def _is_sequence(value: object) -> bool:
    return isinstance(value, Sequence) and not isinstance(value, str)


def _cell_text(cell: object, where: str) -> str:
    if isinstance(cell, bool) or not isinstance(cell, (str, int, float)):
        raise ValueError(f"{where} must be a str, int or float, got {cell!r}")
    text = cell if isinstance(cell, str) else str(cell)
    if "\n" in text or "\r" in text:
        raise ValueError(f"{where} must not contain line breaks: {text!r}")
    return text


def _validate_headers(headers: object) -> list[str]:
    if not _is_sequence(headers):
        raise ValueError("headers must be a sequence of strings")
    if len(headers) == 0:  # type: ignore[arg-type]
        raise ValueError("at least one column header is required")
    names: list[str] = []
    for index, header in enumerate(headers):  # type: ignore[arg-type]
        if not isinstance(header, str) or not header.strip():
            raise ValueError(f"header {index} must be a non-empty string, got {header!r}")
        names.append(_cell_text(header, f"header {index}"))
    return names


def _validate_rows(rows: object, columns: int) -> list[list[str]]:
    if not _is_sequence(rows):
        raise ValueError("rows must be a sequence of rows")
    body: list[list[str]] = []
    for r, row in enumerate(rows):  # type: ignore[arg-type]
        if not _is_sequence(row):
            raise ValueError(f"row {r} must be a sequence of cells, got {row!r}")
        if len(row) != columns:  # type: ignore[arg-type]
            raise ValueError(f"row {r} has {len(row)} cells, expected {columns}")  # type: ignore[arg-type]
        body.append([_cell_text(cell, f"row {r} cell {c}") for c, cell in enumerate(row)])  # type: ignore[arg-type]
    return body


def _column_is_numeric(body: list[list[str]], column: int) -> bool:
    values = [row[column].strip() for row in body if row[column].strip()]
    return bool(values) and all(is_numeric(value) for value in values)


def _resolve_alignments(
    alignments: object, body: list[list[str]], columns: int
) -> list[str]:
    if alignments is None:
        return [
            "right" if _column_is_numeric(body, column) else "left"
            for column in range(columns)
        ]
    if not _is_sequence(alignments):
        raise ValueError("alignments must be a sequence of 'left' or 'right'")
    if len(alignments) != columns:  # type: ignore[arg-type]
        raise ValueError(
            f"got {len(alignments)} alignments for {columns} columns"  # type: ignore[arg-type]
        )
    for alignment in alignments:  # type: ignore[union-attr]
        if alignment not in ALIGNMENTS:
            raise ValueError(
                f"unknown alignment {alignment!r}; use 'left' or 'right'"
            )
    return list(alignments)  # type: ignore[arg-type]


def _escape(text: str) -> str:
    return text.replace("|", "\\|")


def _pad(text: str, width: int, alignment: str) -> str:
    return text.rjust(width) if alignment == "right" else text.ljust(width)


def _markdown_marker(alignment: str, width: int) -> str:
    if alignment == "right":
        return "-" * (width - 1) + ":"
    return ":" + "-" * (width - 1)


def format_table(
    headers: Sequence[str],
    rows: Sequence[Sequence[str | int | float]],
    *,
    alignments: Sequence[str] | None = None,
    style: str = "ascii",
) -> str:
    """Return ``rows`` under ``headers`` as a fixed-width table.

    ``alignments`` holds ``"left"`` or ``"right"`` for each column; ``None``
    right-aligns columns whose non-empty cells are all numbers.  ``style`` is
    ``"ascii"`` (grid borders) or ``"markdown"`` (pipe table).  Empty ``rows``
    give a table with only the header.

    Raises :class:`ValueError` for an unknown style, empty or blank headers,
    headers or cells that are not text or numbers, cells with line breaks,
    rows whose length differs from the header count, and malformed alignments.
    """
    if style not in STYLES:
        raise ValueError(f"unknown style {style!r}; use 'ascii' or 'markdown'")
    names = _validate_headers(headers)
    body = _validate_rows(rows, len(names))
    aligns = _resolve_alignments(alignments, body, len(names))
    if style == "markdown":
        names = [_escape(name) for name in names]
        body = [[_escape(cell) for cell in row] for row in body]

    grid = [names, *body]
    widths = [max(len(row[column]) for row in grid) for column in range(len(names))]
    if style == "markdown":
        widths = [max(width, _MIN_MARKDOWN_WIDTH) for width in widths]

    def line(cells: list[str]) -> str:
        padded = [
            _pad(cell, width, alignment)
            for cell, width, alignment in zip(cells, widths, aligns)
        ]
        return "| " + " | ".join(padded) + " |"

    if style == "ascii":
        rule = "+" + "+".join("-" * (width + 2) for width in widths) + "+"
        lines = [rule, line(names), rule, *(line(row) for row in body), rule]
    else:
        marker = [_markdown_marker(a, w) for a, w in zip(aligns, widths)]
        lines = [
            line(names),
            "| " + " | ".join(marker) + " |",
            *(line(row) for row in body),
        ]
    return "\n".join(lines) + "\n"
