"""Parse GitHub-flavored Markdown pipe tables into typed structures.

A table is a header row, a delimiter (alignment) row and zero or more body
rows, for example::

    | Name  | Qty | Note   |
    | :---- | --: | :----: |
    | apple |   3 | fresh  |

:func:`parse_table` returns a :class:`MarkdownTable` holding the header names,
one :class:`Alignment` per column and each body row as a ``dict`` keyed by
header name.  Following GFM, leading and trailing pipes are optional, cells are
stripped of surrounding whitespace and ``\\|`` is an escaped literal pipe.
Short body rows are padded with empty strings and extra cells are dropped,
unless ``strict=True`` is passed, in which case any column-count mismatch is an
error.  Malformed input raises :class:`MarkdownTableError`.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from enum import Enum

_DELIMITER_CELL_RE = re.compile(r"^(:?)-+(:?)$")


class MarkdownTableError(ValueError):
    """Raised when text is not a well-formed GFM pipe table."""


class Alignment(str, Enum):
    """Column alignment declared by the delimiter row."""

    NONE = "none"
    LEFT = "left"
    CENTER = "center"
    RIGHT = "right"


@dataclass(frozen=True)
class MarkdownTable:
    """A parsed table: headers, per-column alignments and body rows."""

    headers: tuple[str, ...]
    alignments: tuple[Alignment, ...]
    rows: tuple[dict[str, str], ...]


def split_row(line: str) -> list[str]:
    """Split one table line into stripped cell values.

    An optional leading and trailing pipe is removed, the remainder is split
    on unescaped pipes and ``\\|`` is unescaped to ``|``.  Other backslash
    sequences are kept verbatim.

    Raises :class:`MarkdownTableError` if the line has no unescaped pipe.
    """
    cells: list[str] = []
    current: list[str] = []
    saw_pipe = False
    ends_with_pipe = False
    index = 0
    text = line.strip()
    while index < len(text):
        char = text[index]
        ends_with_pipe = False
        if char == "\\" and text[index + 1 : index + 2] == "|":
            current.append("|")
            index += 2
            continue
        if char == "|":
            saw_pipe = ends_with_pipe = True
            cells.append("".join(current).strip())
            current = []
        else:
            current.append(char)
        index += 1
    cells.append("".join(current).strip())

    if not saw_pipe:
        raise MarkdownTableError(f"table row has no '|' separator: {line!r}")
    if text.startswith("|"):
        cells.pop(0)
    if ends_with_pipe and len(cells) > 1:
        cells.pop()
    return cells


def parse_alignment(cell: str) -> Alignment:
    """Return the alignment encoded by one delimiter-row cell.

    Valid cells are one or more dashes with an optional colon on either side,
    e.g. ``---``, ``:--``, ``--:`` or ``:-:``.
    """
    match = _DELIMITER_CELL_RE.match(cell.strip())
    if match is None:
        raise MarkdownTableError(f"invalid delimiter cell: {cell!r}")
    left, right = bool(match.group(1)), bool(match.group(2))
    if left and right:
        return Alignment.CENTER
    if left:
        return Alignment.LEFT
    if right:
        return Alignment.RIGHT
    return Alignment.NONE


def parse_table(text: str, *, strict: bool = False) -> MarkdownTable:
    """Parse a single GFM pipe table from ``text``.

    Leading and trailing blank lines are ignored; a blank line inside the
    table is an error.  Header names must be unique so rows can be keyed by
    them.  With ``strict=True`` every body row must have exactly as many cells
    as the header; otherwise short rows are padded with ``""`` and surplus
    cells are dropped.  Line numbers in error messages count from the header
    row as line 1.
    """
    if not isinstance(text, str):
        raise TypeError(f"text must be str, not {type(text).__name__}")

    lines = text.splitlines()
    while lines and not lines[-1].strip():
        lines.pop()
    while lines and not lines[0].strip():
        lines.pop(0)
    if len(lines) < 2:
        raise MarkdownTableError("a table needs a header row and a delimiter row")

    for number, line in enumerate(lines, start=1):
        if not line.strip():
            raise MarkdownTableError(f"line {number}: blank line inside table")

    headers = tuple(split_row(lines[0]))
    seen: set[str] = set()
    for header in headers:
        if header in seen:
            raise MarkdownTableError(f"duplicate header: {header!r}")
        seen.add(header)

    alignments = tuple(parse_alignment(cell) for cell in split_row(lines[1]))
    if len(alignments) != len(headers):
        raise MarkdownTableError(
            f"delimiter row has {len(alignments)} cells, "
            f"header has {len(headers)}"
        )

    rows: list[dict[str, str]] = []
    for number, line in enumerate(lines[2:], start=3):
        cells = split_row(line)
        if strict and len(cells) != len(headers):
            raise MarkdownTableError(
                f"line {number}: row has {len(cells)} cells, "
                f"expected {len(headers)}"
            )
        cells = (cells + [""] * len(headers))[: len(headers)]
        rows.append(dict(zip(headers, cells)))

    return MarkdownTable(headers=headers, alignments=alignments, rows=tuple(rows))
