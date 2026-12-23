"""Parse GitHub-flavored Markdown pipe tables into typed structures.

A table is a header row, a delimiter (alignment) row and zero or more body
rows, for example::

    | Name | Qty | Note |
    | :--- | --: | :--: |
    | pear |   3 | ripe |

Parsing follows the GitHub-flavored Markdown table extension:

* Leading and trailing pipes are optional and cell text is stripped of
  surrounding whitespace.  ``\\|`` puts a literal pipe in a cell; no other
  escape sequence is interpreted.
* Each delimiter cell is ``-``, ``:-``, ``-:`` or ``:-:`` with any number of
  dashes (at least one), giving ``"none"``, ``"left"``, ``"right"`` or
  ``"center"`` alignment.
* The header and delimiter rows must contain an unescaped pipe and must have
  the same number of cells.
* Body rows shorter than the header are padded with empty strings and extra
  cells are dropped, unless ``strict=True`` is passed, in which case every
  body row must have exactly as many cells as the header.

The input must hold exactly one table: blank lines before and after it are
ignored, but a blank line between table rows is an error.  Header names must
be unique because they key the row dictionaries.  Every problem raises
:class:`MarkdownTableError`, which records the 1-based input line number.

Only the Python standard library is used; output is fully deterministic.
"""

import re
from dataclasses import dataclass
from typing import Literal

__all__ = [
    "Alignment",
    "MarkdownTable",
    "MarkdownTableError",
    "parse_alignment",
    "parse_markdown_table",
    "split_row",
]

Alignment = Literal["none", "left", "center", "right"]

_DELIMITER_CELL = re.compile(r"(:?)-+(:?)")


class MarkdownTableError(ValueError):
    """Raised when text is not a valid GitHub-flavored Markdown pipe table."""

    def __init__(self, message: str, line: int | None = None) -> None:
        self.message = message
        self.line = line
        super().__init__(message if line is None else f"line {line}: {message}")


@dataclass(frozen=True)
class MarkdownTable:
    """A parsed table; each row maps every header to its cell text."""

    headers: tuple[str, ...]
    alignments: tuple[Alignment, ...]
    rows: tuple[dict[str, str], ...]


def split_row(line: str) -> list[str]:
    """Split one table row into stripped cell texts.

    Optional leading and trailing pipes are removed and ``\\|`` is unescaped
    to ``|``.  A row with no cells, such as ``"|"``, yields an empty list.
    """
    if not isinstance(line, str):
        raise TypeError(f"line must be a str, got {type(line).__name__}")
    text = line.strip()
    cells: list[str] = []
    current: list[str] = []
    ends_with_pipe = False
    index = 0
    while index < len(text):
        char = text[index]
        ends_with_pipe = False
        if char == "\\" and text[index + 1 : index + 2] == "|":
            current.append("|")
            index += 2
            continue
        if char == "|":
            cells.append("".join(current).strip())
            current = []
            ends_with_pipe = True
        else:
            current.append(char)
        index += 1
    if not ends_with_pipe:
        cells.append("".join(current).strip())
    if text.startswith("|"):
        cells.pop(0)
    return cells


def parse_alignment(cell: str) -> Alignment:
    """Return the alignment encoded by one delimiter-row cell."""
    if not isinstance(cell, str):
        raise TypeError(f"cell must be a str, got {type(cell).__name__}")
    match = _DELIMITER_CELL.fullmatch(cell.strip())
    if match is None:
        raise MarkdownTableError(f"invalid delimiter cell {cell!r}")
    left, right = bool(match.group(1)), bool(match.group(2))
    if left and right:
        return "center"
    if left:
        return "left"
    if right:
        return "right"
    return "none"


def _has_unescaped_pipe(line: str) -> bool:
    return re.search(r"(?<!\\)\|", line) is not None


def parse_markdown_table(text: str, *, strict: bool = False) -> MarkdownTable:
    """Parse ``text`` holding a single pipe table into a :class:`MarkdownTable`.

    Raises :class:`TypeError` if ``text`` is not a string and
    :class:`MarkdownTableError` if it is not exactly one valid table.
    """
    if not isinstance(text, str):
        raise TypeError(f"text must be a str, got {type(text).__name__}")
    numbered = list(enumerate(text.splitlines(), start=1))
    while numbered and not numbered[0][1].strip():
        numbered.pop(0)
    while numbered and not numbered[-1][1].strip():
        numbered.pop()
    if not numbered:
        raise MarkdownTableError("input contains no table")
    if len(numbered) < 2:
        raise MarkdownTableError("table needs a delimiter row", numbered[0][0])

    (header_no, header_line), (delim_no, delim_line) = numbered[0], numbered[1]
    for number, line, role in (
        (header_no, header_line, "header"),
        (delim_no, delim_line, "delimiter"),
    ):
        if not _has_unescaped_pipe(line):
            raise MarkdownTableError(f"{role} row must contain a pipe", number)

    headers = split_row(header_line)
    if not headers:
        raise MarkdownTableError("header row has no cells", header_no)
    seen: set[str] = set()
    for name in headers:
        if name in seen:
            raise MarkdownTableError(f"duplicate header {name!r}", header_no)
        seen.add(name)

    delimiter_cells = split_row(delim_line)
    if len(delimiter_cells) != len(headers):
        raise MarkdownTableError(
            f"delimiter row has {len(delimiter_cells)} cells, "
            f"header has {len(headers)}",
            delim_no,
        )
    try:
        alignments = tuple(parse_alignment(cell) for cell in delimiter_cells)
    except MarkdownTableError as exc:
        raise MarkdownTableError(exc.message, delim_no) from None

    rows: list[dict[str, str]] = []
    for number, line in numbered[2:]:
        if not line.strip():
            raise MarkdownTableError("blank line inside table", number)
        cells = split_row(line)
        if strict and len(cells) != len(headers):
            raise MarkdownTableError(
                f"row has {len(cells)} cells, header has {len(headers)}", number
            )
        cells = (cells + [""] * len(headers))[: len(headers)]
        rows.append(dict(zip(headers, cells)))

    return MarkdownTable(tuple(headers), alignments, tuple(rows))
