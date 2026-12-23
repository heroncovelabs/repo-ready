"""Parse a GitHub-flavored Markdown pipe table into typed, deterministic data.

The input is one table: a header row, an alignment (delimiter) row and zero or
more body rows, optionally surrounded by blank lines.  Rows follow the GitHub
rules: the leading and trailing pipes are optional, ``\\|`` is a literal pipe
(also inside code spans), body rows with too few cells are padded with empty
strings and surplus cells are ignored.  Cell text is otherwise returned as
written, apart from surrounding spaces and tabs; inline Markdown is not
rendered.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from enum import Enum

_BOM = "\N{ZERO WIDTH NO-BREAK SPACE}"
_BLANKS = " \t"

_LINE_BREAK_RE = re.compile(r"\r\n|\r|\n")
_UNESCAPED_PIPE_RE = re.compile(r"(?<!\\)\|")
_DELIMITER_CELL_RE = re.compile(r"(?P<left>:?)-+(?P<right>:?)")


class Alignment(str, Enum):
    """Column alignment declared by one cell of the alignment row."""

    NONE = "none"
    LEFT = "left"
    CENTER = "center"
    RIGHT = "right"


@dataclass(frozen=True)
class MarkdownTable:
    """A parsed table.

    ``headers`` and ``alignments`` are in column order and of equal length.
    Each entry of ``rows`` maps every header to its cell text, with keys in
    column order.
    """

    headers: tuple[str, ...]
    alignments: tuple[Alignment, ...]
    rows: tuple[dict[str, str], ...]


def _split_row(line: str) -> list[str]:
    """Split one table line into unescaped, trimmed cell texts."""
    body = line.strip(_BLANKS).removeprefix("|")
    if body.endswith("|") and not body.endswith("\\|"):
        body = body[:-1]
    return [
        cell.strip(_BLANKS).replace("\\|", "|")
        for cell in _UNESCAPED_PIPE_RE.split(body)
    ]


def _alignment(cell: str, column: int) -> Alignment:
    """Return the alignment declared by one alignment-row cell."""
    match = _DELIMITER_CELL_RE.fullmatch(cell)
    if match is None:
        raise ValueError(f"invalid alignment cell in column {column}")
    left, right = bool(match.group("left")), bool(match.group("right"))
    if left and right:
        return Alignment.CENTER
    if left:
        return Alignment.LEFT
    if right:
        return Alignment.RIGHT
    return Alignment.NONE


def _table_lines(text: str) -> list[tuple[int, str]]:
    """Return the numbered lines of the single non-blank block in ``text``."""
    block: list[tuple[int, str]] = []
    ended = False
    for number, line in enumerate(_LINE_BREAK_RE.split(text), start=1):
        if not line.strip(_BLANKS):
            ended = bool(block)
        elif ended:
            raise ValueError(f"unexpected content after the table at line {number}")
        else:
            block.append((number, line))
    return block


def parse_markdown_table(text: str) -> MarkdownTable:
    """Parse ``text`` holding one GitHub-flavored Markdown pipe table.

    The header and alignment rows must each contain an unescaped pipe and have
    the same number of cells.  Every following line up to the first blank line
    is a body row, with or without pipes.  A leading byte order mark is
    ignored.

    Raises:
        TypeError: if ``text`` is not a string.
        ValueError: if the header or alignment row is missing or has no pipe,
            an alignment cell is malformed, the two rows differ in cell count,
            two headers are identical (row dictionaries would lose data), or
            non-blank content follows the blank line ending the table.  The
            message never includes document content.
    """
    if not isinstance(text, str):
        raise TypeError("text must be a str")

    lines = _table_lines(text.removeprefix(_BOM))
    if len(lines) < 2:
        raise ValueError("a table needs a header row and an alignment row")
    for number, line in lines[:2]:
        if _UNESCAPED_PIPE_RE.search(line) is None:
            raise ValueError(f"expected a pipe table row at line {number}")

    headers = tuple(_split_row(lines[0][1]))
    delimiters = _split_row(lines[1][1])
    alignments = tuple(
        _alignment(cell, column) for column, cell in enumerate(delimiters, start=1)
    )
    if len(headers) != len(alignments):
        raise ValueError(
            f"header row has {len(headers)} cells but alignment row has "
            f"{len(alignments)}"
        )
    if len(set(headers)) != len(headers):
        raise ValueError("duplicate header names are not supported")

    rows: list[dict[str, str]] = []
    for _, line in lines[2:]:
        cells = _split_row(line)
        cells += [""] * (len(headers) - len(cells))
        rows.append(dict(zip(headers, cells)))
    return MarkdownTable(headers=headers, alignments=alignments, rows=tuple(rows))
