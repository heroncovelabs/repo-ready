"""Format structured records into deterministic ASCII or Markdown tables.

Pure standard library.  :func:`format_table` takes column ``headers`` (a
sequence of non-empty strings) and ``rows`` (a sequence of sequences, each
exactly as long as ``headers``; cells are converted with :func:`str`).

Options:

- ``align``: one of ``"left"``, ``"right"``, ``"center"`` per column, or a
  single value applied to all columns (default ``"left"``).
- ``max_width``: optional maximum cell width; longer cells are truncated to
  ``max_width`` characters with a trailing ``"..."`` (``max_width`` must be
  at least 4 so the ellipsis plus one character fits).
- ``markdown``: ``True`` renders a GitHub-flavoured Markdown table with
  alignment markers in the separator row; ``False`` renders a plain ASCII
  grid with ``+---+`` borders.

Escaping: ``|`` is escaped as ``\\|`` in Markdown output and newlines,
carriage returns and tabs are replaced by single spaces in every output, so
each record stays on one line.  Empty cells render as an empty string
(Markdown) or as spaces (ASCII).

Rows are rendered in the given order; the output is deterministic.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass

__all__ = [
    "ALIGNMENTS",
    "MIN_MAX_WIDTH",
    "TableSpec",
    "format_table",
    "escape_cell",
    "truncate_cell",
]

ALIGNMENTS = ("left", "right", "center")
MIN_MAX_WIDTH = 4
ELLIPSIS = "..."


@dataclass(frozen=True)
class TableSpec:
    """Validated table layout: headers, aligned columns and rendered rows."""

    headers: tuple[str, ...]
    rows: tuple[tuple[str, ...], ...]
    align: tuple[str, ...]


def _flatten(text: str) -> str:
    if not isinstance(text, str):
        raise ValueError(f"cell must be a string, got {type(text).__name__}")
    flat = text.replace("\r\n", " ").replace("\r", " ").replace("\n", " ")
    return flat.replace("\t", " ")


def escape_cell(text: str) -> str:
    """Collapse line breaks and tabs to spaces and escape pipes for Markdown."""
    return _flatten(text).replace("|", "\\|")


def truncate_cell(text: str, max_width: int) -> str:
    """Return ``text`` cut to ``max_width`` characters, ending in ``...`` if cut."""
    if not isinstance(max_width, int) or isinstance(max_width, bool):
        raise ValueError("max_width must be an integer")
    if max_width < MIN_MAX_WIDTH:
        raise ValueError(f"max_width must be at least {MIN_MAX_WIDTH}, got {max_width}")
    if len(text) <= max_width:
        return text
    return text[: max_width - len(ELLIPSIS)] + ELLIPSIS


def _validate_headers(headers: Sequence[str]) -> tuple[str, ...]:
    if isinstance(headers, str) or not isinstance(headers, Iterable):
        raise ValueError("headers must be a sequence of strings")
    result = tuple(headers)
    if not result:
        raise ValueError("headers must not be empty")
    for header in result:
        if not isinstance(header, str):
            raise ValueError(f"header must be a string, got {header!r}")
        if not header.strip():
            raise ValueError("header must not be empty or blank")
    return result


def _validate_align(align: object, count: int) -> tuple[str, ...]:
    if align is None:
        return ("left",) * count
    if isinstance(align, str):
        if align not in ALIGNMENTS:
            raise ValueError(f"unknown alignment: {align!r}")
        return (align,) * count
    if not isinstance(align, Iterable):
        raise ValueError("align must be a string or a sequence of strings")
    values = tuple(align)
    if len(values) != count:
        raise ValueError(f"align has {len(values)} entries for {count} columns")
    for value in values:
        if value not in ALIGNMENTS:
            raise ValueError(f"unknown alignment: {value!r}")
    return values


def _validate_rows(rows: Iterable[Sequence[object]], count: int) -> list[tuple[str, ...]]:
    result: list[tuple[str, ...]] = []
    for index, row in enumerate(rows):
        if isinstance(row, (str, bytes)) or not isinstance(row, Iterable):
            raise ValueError(f"row {index} must be a sequence of cells")
        cells = tuple(row)
        if len(cells) != count:
            raise ValueError(f"row {index} has {len(cells)} cells, expected {count}")
        result.append(tuple("" if cell is None else str(cell) for cell in cells))
    return result


def _pad(text: str, width: int, align: str) -> str:
    if align == "right":
        return text.rjust(width)
    if align == "center":
        return text.center(width)
    return text.ljust(width)


def _markdown_separator(align: str, width: int) -> str:
    if align == "right":
        return "-" * (width - 1) + ":"
    if align == "center":
        return ":" + "-" * (width - 2) + ":"
    return "-" * width


def format_table(
    headers: Sequence[str],
    rows: Iterable[Sequence[object]],
    *,
    align: object = None,
    max_width: int | None = None,
    markdown: bool = True,
) -> str:
    """Return a table of ``rows`` under ``headers`` as a string ending in a newline.

    Raises :class:`ValueError` for empty or blank headers, rows whose length
    differs from the headers, unknown alignment names, a bad ``max_width``
    (below :data:`MIN_MAX_WIDTH`, or not an integer), or non-string headers.
    """
    head = _validate_headers(headers)
    aligns = _validate_align(align, len(head))
    if max_width is not None:
        if not isinstance(max_width, int) or isinstance(max_width, bool):
            raise ValueError("max_width must be an integer or None")
        if max_width < MIN_MAX_WIDTH:
            raise ValueError(f"max_width must be at least {MIN_MAX_WIDTH}, got {max_width}")
    if not isinstance(markdown, bool):
        raise ValueError("markdown must be a bool")

    body = _validate_rows(rows, len(head))
    head_cells = [_flatten(h) for h in head]
    body_cells = [[_flatten(c) for c in row] for row in body]
    if markdown:
        head_cells = [escape_cell(h) for h in head]
        body_cells = [[escape_cell(c) for c in row] for row in body]
    if max_width is not None:
        head_cells = [truncate_cell(c, max_width) for c in head_cells]
        body_cells = [[truncate_cell(c, max_width) for c in row] for row in body_cells]

    widths = [len(h) for h in head_cells]
    for row in body_cells:
        for i, cell in enumerate(row):
            widths[i] = max(widths[i], len(cell))

    if markdown:
        return _render_markdown(head_cells, body_cells, aligns, widths)
    return _render_ascii(head_cells, body_cells, aligns, widths)


def _render_markdown(
    head: list[str], body: list[list[str]], aligns: tuple[str, ...], widths: list[int]
) -> str:
    def line(cells: list[str]) -> str:
        padded = [_pad(c, widths[i], "left") for i, c in enumerate(cells)]
        return "| " + " | ".join(padded) + " |"

    separator = [
        _markdown_separator(aligns[i], max(widths[i], 3)) for i in range(len(head))
    ]
    out = [line(head), "| " + " | ".join(separator) + " |"]
    out.extend(line(row) for row in body)
    return "\n".join(out) + "\n"


def _render_ascii(
    head: list[str], body: list[list[str]], aligns: tuple[str, ...], widths: list[int]
) -> str:
    border = "+" + "+".join("-" * (w + 2) for w in widths) + "+"

    def line(cells: list[str], use_align: bool) -> str:
        parts = []
        for i, cell in enumerate(cells):
            mode = aligns[i] if use_align else "left"
            parts.append(" " + _pad(cell, widths[i], mode) + " ")
        return "|" + "|".join(parts) + "|"

    out = [border, line(head, False), border]
    out.extend(line(row, True) for row in body)
    out.append(border)
    return "\n".join(out) + "\n"
