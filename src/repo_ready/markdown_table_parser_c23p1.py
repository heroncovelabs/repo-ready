"""Parse GitHub-flavored Markdown pipe tables into typed structures.

A table is a header row, a delimiter row carrying per-column alignment
(``:---``, ``:---:``, ``---:`` or ``---``) and zero or more body rows.  Body
rows end at the first blank line.  Leading and trailing pipes are optional,
``\\|`` escapes a literal pipe inside a cell, and cell contents are stripped
of surrounding whitespace.

Following the GFM specification, body rows with fewer cells than the header
are padded with empty strings and rows with more cells have the extra cells
dropped.  Any malformed table raises :class:`MarkdownTableError`.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal

Alignment = Literal["left", "center", "right"]

ALIGN_LEFT: Alignment = "left"
ALIGN_CENTER: Alignment = "center"
ALIGN_RIGHT: Alignment = "right"

_DELIMITER_CELL_RE = re.compile(r"^:?-+:?$")


class MarkdownTableError(ValueError):
    """Raised when the input is not a valid GFM pipe table."""


@dataclass(frozen=True)
class MarkdownTable:
    """A parsed table.

    ``alignments`` holds one entry per column: ``"left"``, ``"center"``,
    ``"right"`` or ``None`` when the delimiter cell has no colons.
    ``rows`` maps each header name to the cell text for every body row.
    """

    headers: tuple[str, ...]
    alignments: tuple[Alignment | None, ...]
    rows: tuple[dict[str, str], ...]


def _split_cells(line: str) -> list[str]:
    """Split a table line on unescaped pipes, dropping optional outer pipes."""
    text = line.strip()
    if text.startswith("|"):
        text = text[1:]
    if text.endswith("|") and not text.endswith("\\|"):
        text = text[:-1]

    cells: list[str] = []
    current: list[str] = []
    index = 0
    while index < len(text):
        char = text[index]
        if char == "\\" and index + 1 < len(text) and text[index + 1] == "|":
            current.append("|")
            index += 2
            continue
        if char == "|":
            cells.append("".join(current).strip())
            current = []
        else:
            current.append(char)
        index += 1
    cells.append("".join(current).strip())
    return cells


def _parse_alignment(cell: str) -> Alignment | None:
    """Return the alignment encoded by one delimiter cell, validating it."""
    if not _DELIMITER_CELL_RE.match(cell):
        raise MarkdownTableError(f"invalid delimiter cell: {cell!r}")
    starts = cell.startswith(":")
    ends = cell.endswith(":")
    if starts and ends:
        return ALIGN_CENTER
    if starts:
        return ALIGN_LEFT
    if ends:
        return ALIGN_RIGHT
    return None


def parse_markdown_table(text: str) -> MarkdownTable:
    """Parse a single GFM pipe table from ``text``.

    Leading blank lines are ignored.  The table ends at the first blank line;
    any non-blank content after that point raises :class:`MarkdownTableError`.

    Raises:
        TypeError: if ``text`` is not a ``str``.
        MarkdownTableError: if no valid table is present, the delimiter row
            does not match the header's column count, header names repeat,
            or unexpected content follows the table.
    """
    if not isinstance(text, str):
        raise TypeError(f"text must be str, not {type(text).__name__}")

    lines = text.splitlines()
    start = 0
    while start < len(lines) and not lines[start].strip():
        start += 1
    if start >= len(lines):
        raise MarkdownTableError("no table found: input is empty")

    if len(lines) - start < 2:
        raise MarkdownTableError("table needs a header row and a delimiter row")

    header_line = lines[start]
    delimiter_line = lines[start + 1]
    if "|" not in delimiter_line:
        raise MarkdownTableError("delimiter row must contain a pipe")

    headers = tuple(_split_cells(header_line))
    delimiter_cells = _split_cells(delimiter_line)
    if len(delimiter_cells) != len(headers):
        raise MarkdownTableError(
            f"delimiter row has {len(delimiter_cells)} cells but header has "
            f"{len(headers)}"
        )
    if len(set(headers)) != len(headers):
        raise MarkdownTableError(f"duplicate header names: {list(headers)!r}")

    alignments = tuple(_parse_alignment(cell) for cell in delimiter_cells)

    rows: list[dict[str, str]] = []
    index = start + 2
    while index < len(lines) and lines[index].strip():
        cells = _split_cells(lines[index])
        cells = (cells + [""] * len(headers))[: len(headers)]
        rows.append(dict(zip(headers, cells)))
        index += 1

    for trailing in lines[index:]:
        if trailing.strip():
            raise MarkdownTableError("unexpected content after table")

    return MarkdownTable(headers=headers, alignments=alignments, rows=tuple(rows))
