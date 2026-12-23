"""Parse GitHub-flavored Markdown pipe tables into typed Python structures.

``parse_markdown_table`` takes the text of a single GFM table -- a header row,
a delimiter (alignment) row and zero or more body rows -- and returns a
:class:`MarkdownTable` holding the header names, one :class:`Alignment` per
column and one ``{header: cell}`` dictionary per body row.

The GFM rules are followed: leading and trailing pipes are optional, cells are
trimmed, ``\\|`` is a literal pipe inside a cell, and the header row must have
exactly as many cells as the delimiter row.  Body rows that are too short are
padded with empty strings and extra cells are dropped, unless ``strict=True``
is passed, in which case any cell-count mismatch raises ``ValueError``.

Invalid input is rejected explicitly: non-string input raises ``TypeError``;
missing rows, rows without a pipe, malformed delimiter cells, duplicate header
names and blank lines inside the table raise ``ValueError``.  Parsing is pure
and deterministic.  Only the standard library is used.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from enum import Enum

__all__ = [
    "Alignment",
    "MarkdownTable",
    "parse_alignment",
    "parse_markdown_table",
    "split_row",
]

_DELIMITER_RE = re.compile(r":?-+:?")


class Alignment(str, Enum):
    """Column alignment declared by a delimiter-row cell."""

    NONE = "none"
    LEFT = "left"
    CENTER = "center"
    RIGHT = "right"


@dataclass(frozen=True)
class MarkdownTable:
    """A parsed table: header names, per-column alignments and body rows."""

    headers: tuple[str, ...]
    alignments: tuple[Alignment, ...]
    rows: tuple[dict[str, str], ...]


def split_row(line: str) -> list[str]:
    """Split one table line into trimmed cell strings.

    A leading and a trailing unescaped pipe are optional and do not create
    empty edge cells.  ``\\|`` yields a literal ``|`` inside a cell; any other
    backslash is kept as-is.  Raises ``ValueError`` when the line contains no
    unescaped pipe or has no cells at all (for example a lone ``|``).
    """
    stripped = line.strip()
    cells: list[str] = []
    current: list[str] = []
    has_pipe = False
    ends_with_pipe = False
    index = 0
    while index < len(stripped):
        char = stripped[index]
        ends_with_pipe = False
        if char == "\\" and stripped[index + 1 : index + 2] == "|":
            current.append("|")
            index += 2
            continue
        if char == "|":
            cells.append("".join(current))
            current = []
            has_pipe = True
            ends_with_pipe = True
        else:
            current.append(char)
        index += 1
    cells.append("".join(current))

    if not has_pipe:
        raise ValueError(f"table row has no unescaped pipe: {line!r}")
    if stripped.startswith("|"):
        cells.pop(0)
    if ends_with_pipe:
        cells.pop()
    if not cells:
        raise ValueError(f"table row has no cells: {line!r}")
    return [cell.strip() for cell in cells]


def parse_alignment(cell: str) -> Alignment:
    """Return the alignment for a delimiter-row cell such as ``:---:``.

    Raises ``ValueError`` unless ``cell`` (after trimming) is one or more
    hyphens with an optional colon at either end.
    """
    text = cell.strip()
    if not _DELIMITER_RE.fullmatch(text):
        raise ValueError(f"invalid delimiter cell: {cell!r}")
    starts, ends = text.startswith(":"), text.endswith(":")
    if starts and ends:
        return Alignment.CENTER
    if starts:
        return Alignment.LEFT
    if ends:
        return Alignment.RIGHT
    return Alignment.NONE


def parse_markdown_table(text: str, *, strict: bool = False) -> MarkdownTable:
    """Parse ``text`` holding exactly one GFM pipe table.

    Blank lines before and after the table are ignored; a blank line between
    table rows raises ``ValueError``.  With ``strict=True`` every body row must
    have exactly one cell per header.
    """
    if not isinstance(text, str):
        raise TypeError(f"text must be a str, not {type(text).__name__}")
    lines = text.splitlines()
    while lines and not lines[0].strip():
        lines.pop(0)
    while lines and not lines[-1].strip():
        lines.pop()
    if len(lines) < 2:
        raise ValueError("table needs a header row and a delimiter row")
    for number, line in enumerate(lines, start=1):
        if not line.strip():
            raise ValueError(f"blank line inside table at line {number}")

    headers = tuple(split_row(lines[0]))
    alignments = tuple(parse_alignment(cell) for cell in split_row(lines[1]))
    if len(headers) != len(alignments):
        raise ValueError(
            f"header row has {len(headers)} cells but delimiter row has {len(alignments)}"
        )
    if len(set(headers)) != len(headers):
        duplicates = sorted({name for name in headers if headers.count(name) > 1})
        raise ValueError(f"duplicate header names: {duplicates}")

    rows: list[dict[str, str]] = []
    for number, line in enumerate(lines[2:], start=3):
        cells = split_row(line)
        if strict and len(cells) != len(headers):
            raise ValueError(
                f"row at line {number} has {len(cells)} cells, expected {len(headers)}"
            )
        cells = (cells + [""] * len(headers))[: len(headers)]
        rows.append(dict(zip(headers, cells)))
    return MarkdownTable(headers=headers, alignments=alignments, rows=tuple(rows))
