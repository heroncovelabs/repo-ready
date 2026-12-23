"""Parse GitHub-flavored Markdown pipe tables into typed structures.

:func:`parse_markdown_table` takes the text of a single pipe table and returns
a :class:`MarkdownTable` with the header names, the column alignments taken
from the alignment row, and one ``dict`` per body row keyed by header.

Parsing follows the GFM table rules:

* the first line is the header row and the second line is the alignment row,
  whose cell count must equal the header's;
* leading and trailing pipes are optional and ``\\|`` produces a literal pipe;
* body rows with fewer cells than the header are padded with ``""`` and extra
  cells are ignored;
* the table ends at the first blank line, and any later content is an error.

Invalid input raises :class:`MarkdownTableError` (a :class:`ValueError`); a
non-``str`` argument raises :class:`TypeError`.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal

Alignment = Literal["left", "right", "center"] | None

_ALIGNMENT_CELL_RE = re.compile(r"(:?)-+(:?)")


class MarkdownTableError(ValueError):
    """Raised when the text is not a single valid GFM pipe table."""


@dataclass(frozen=True)
class MarkdownTable:
    """A parsed pipe table.

    ``alignments`` holds one entry per column: ``"left"``, ``"right"``,
    ``"center"``, or ``None`` when the alignment row gives no colon.
    ``rows`` holds one dict per body row mapping each header to its cell.
    """

    headers: tuple[str, ...]
    alignments: tuple[Alignment, ...]
    rows: tuple[dict[str, str], ...]


def _split_cells(line: str) -> list[str]:
    """Split one table line into stripped cells, honouring ``\\|`` escapes."""
    text = line.strip()
    if text.startswith("|"):
        text = text[1:]
    cells: list[str] = []
    buf: list[str] = []
    ends_with_pipe = False
    i = 0
    while i < len(text):
        ch = text[i]
        ends_with_pipe = False
        if ch == "\\" and i + 1 < len(text) and text[i + 1] == "|":
            buf.append("|")
            i += 2
            continue
        if ch == "|":
            cells.append("".join(buf).strip())
            buf = []
            ends_with_pipe = True
        else:
            buf.append(ch)
        i += 1
    if not ends_with_pipe:
        cells.append("".join(buf).strip())
    return cells


def _parse_alignment(cell: str) -> Alignment:
    """Return the alignment encoded by one alignment-row cell."""
    match = _ALIGNMENT_CELL_RE.fullmatch(cell)
    if match is None:
        raise MarkdownTableError(f"invalid alignment cell: {cell!r}")
    left = bool(match.group(1))
    right = bool(match.group(2))
    if left and right:
        return "center"
    if left:
        return "left"
    if right:
        return "right"
    return None


def parse_markdown_table(text: str) -> MarkdownTable:
    """Parse the text of one GFM pipe table.

    Leading and trailing blank lines are ignored. Raises
    :class:`MarkdownTableError` if the text does not hold exactly one valid
    table, and :class:`TypeError` if ``text`` is not a string.
    """
    if not isinstance(text, str):
        raise TypeError(f"text must be str, not {type(text).__name__}")

    lines = text.splitlines()
    start = 0
    while start < len(lines) and not lines[start].strip():
        start += 1
    end = len(lines)
    while end > start and not lines[end - 1].strip():
        end -= 1
    lines = lines[start:end]

    if len(lines) < 2:
        raise MarkdownTableError("a table needs a header row and an alignment row")

    header_line, alignment_line = lines[0], lines[1]
    if "|" not in alignment_line:
        raise MarkdownTableError("the alignment row must contain a pipe")

    headers = tuple(_split_cells(header_line))
    if len(set(headers)) != len(headers):
        raise MarkdownTableError(f"duplicate header names in {list(headers)!r}")

    alignment_cells = _split_cells(alignment_line)
    if len(alignment_cells) != len(headers):
        raise MarkdownTableError(
            f"alignment row has {len(alignment_cells)} cells "
            f"but the header has {len(headers)}"
        )
    alignments = tuple(_parse_alignment(cell) for cell in alignment_cells)

    rows: list[dict[str, str]] = []
    table_ended = False
    for line in lines[2:]:
        if not line.strip():
            table_ended = True
        elif table_ended:
            raise MarkdownTableError("unexpected content after the table ended")
        else:
            cells = _split_cells(line)[: len(headers)]
            cells += [""] * (len(headers) - len(cells))
            rows.append(dict(zip(headers, cells)))

    return MarkdownTable(headers=headers, alignments=alignments, rows=tuple(rows))
