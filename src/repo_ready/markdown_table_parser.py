"""Parse GitHub-flavored Markdown pipe tables into headers, alignments and rows.

A table is a header row followed by a delimiter (alignment) row with the same
number of cells.  Outer pipes are optional, ``\\|`` is a literal pipe (also
inside code spans) and other inline Markdown is returned verbatim.  Body rows
continue until a blank line or the start of another block; short rows are
padded with empty strings and surplus cells are dropped, as GitHub does.

Tables inside fenced or indented code blocks and inside HTML comments or HTML
blocks are ignored.  Tables nested in blockquotes or written on a list marker
line are not parsed.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from enum import Enum

_BOM = "\N{ZERO WIDTH NO-BREAK SPACE}"
_BLANK = " \t"

_NEWLINE_RE = re.compile(r"\r\n|\r|\n")
_UNESCAPED_PIPE_RE = re.compile(r"(?<!\\)\|")
_DELIMITER_CELL_RE = re.compile(r"(?P<left>:?)-+(?P<right>:?)\Z")
_FENCE_RE = re.compile(r"(?P<fence>`{3,}(?=[^`]*\Z)|~{3,})")

# Block starts, matched against a line with its indentation removed.
_BLOCK_START_RE = re.compile(
    r"""
      \#{1,6}(?:[ \t]|\Z)                     # ATX heading
    | >                                       # blockquote
    | (?:[-+*]|\d{1,9}[.)])(?:[ \t]|\Z)       # list item
    | (?:(?:\*[ \t]*){3,}|(?:_[ \t]*){3,}|(?:-[ \t]*){3,})\Z  # thematic break
    """,
    re.VERBOSE,
)

# HTML blocks as (start, end) pairs; an ``end`` of ``None`` means a blank line.
_HTML_BLOCKS: tuple[tuple[re.Pattern[str], re.Pattern[str] | None], ...] = (
    (
        re.compile(r"<(?:pre|script|style|textarea)(?=[\s>]|\Z)", re.IGNORECASE),
        re.compile(r"</(?:pre|script|style|textarea)>", re.IGNORECASE),
    ),
    (re.compile(r"<!--"), re.compile(r"-->")),
    (re.compile(r"<\?"), re.compile(r"\?>")),
    (re.compile(r"<!\[CDATA\["), re.compile(r"\]\]>")),
    (re.compile(r"<![A-Za-z]"), re.compile(r">")),
    (
        re.compile(
            r"</?(?:address|article|aside|base|basefont|blockquote|body|caption"
            r"|center|col|colgroup|dd|details|dialog|dir|div|dl|dt|fieldset"
            r"|figcaption|figure|footer|form|frame|frameset|h[1-6]|head|header"
            r"|hr|html|iframe|legend|li|link|main|menu|menuitem|nav|noframes"
            r"|ol|optgroup|option|p|param|search|section|summary|table|tbody"
            r"|td|tfoot|th|thead|title|tr|track|ul)(?=\s|/?>|\Z)",
            re.IGNORECASE,
        ),
        None,
    ),
)


class Alignment(str, Enum):
    """Column alignment declared by a delimiter cell."""

    NONE = "none"  # ---
    LEFT = "left"  # :--
    CENTER = "center"  # :-:
    RIGHT = "right"  # --:


@dataclass(frozen=True)
class MarkdownTable:
    """One parsed pipe table.

    ``headers`` holds the header cells as written.  ``keys`` holds the unique
    row dictionary keys: each key is its header, except that a repeated header
    gets the first unused suffix ``_2``, ``_3``, ... so no column is lost.
    Every dictionary in ``rows`` has exactly these keys, in column order.
    ``line`` is the 1-based line number of the header row.
    """

    headers: tuple[str, ...]
    alignments: tuple[Alignment, ...]
    keys: tuple[str, ...]
    rows: tuple[dict[str, str], ...]
    line: int


def _content(line: str) -> str | None:
    """Return ``line`` without indentation, or ``None`` for indented code."""
    expanded = line.expandtabs(4)
    if len(expanded) - len(expanded.lstrip(" ")) >= 4:
        return None
    return line.strip(_BLANK)


def _split_row(content: str) -> list[str]:
    """Split a stripped table row into unescaped, stripped cells."""
    body = content.removeprefix("|")
    if body.endswith("|") and not body.endswith("\\|"):
        body = body[:-1]
    return [
        cell.replace("\\|", "|").strip(_BLANK)
        for cell in _UNESCAPED_PIPE_RE.split(body)
    ]


def _alignments(line: str) -> tuple[Alignment, ...] | None:
    """Parse a delimiter row, or return ``None`` if ``line`` is not one."""
    content = _content(line)
    # A bare run of dashes is a setext heading or thematic break, not a table.
    if content is None or not ("|" in content or ":" in content):
        return None
    if _BLOCK_START_RE.match(content):
        return None
    result: list[Alignment] = []
    for cell in _split_row(content):
        match = _DELIMITER_CELL_RE.match(cell)
        if match is None:
            return None
        left, right = match.group("left"), match.group("right")
        if left and right:
            result.append(Alignment.CENTER)
        elif left:
            result.append(Alignment.LEFT)
        elif right:
            result.append(Alignment.RIGHT)
        else:
            result.append(Alignment.NONE)
    return tuple(result)


def _unique_keys(headers: list[str]) -> tuple[str, ...]:
    """Make row keys unique without colliding with any literal header."""
    taken = set(headers)
    keys: list[str] = []
    for header in headers:
        key = header
        if key in keys:
            suffix = 2
            while f"{header}_{suffix}" in taken:
                suffix += 1
            key = f"{header}_{suffix}"
            taken.add(key)
        keys.append(key)
    return tuple(keys)


def _html_block_end(content: str, lines: list[str], start: int) -> int | None:
    """Return the index after the HTML block opening at ``start``, if any."""
    for opening, closing in _HTML_BLOCKS:
        if opening.match(content) is None:
            continue
        for index in range(start, len(lines)):
            if closing is None:
                if not lines[index].strip(_BLANK):
                    return index
            elif closing.search(lines[index]):
                return index + 1
        return len(lines)
    return None


def _fence_end(fence: str, lines: list[str], start: int) -> int:
    """Return the index after the fenced code block opened at ``start``."""
    for index in range(start + 1, len(lines)):
        content = _content(lines[index])
        if content and content.startswith(fence) and not content.strip(fence[0]):
            return index + 1
    return len(lines)


def _ends_table(line: str) -> bool:
    """Report whether ``line`` cannot be a body row of an open table."""
    content = _content(line)
    if not content:  # blank line or indented code
        return True
    return bool(
        _BLOCK_START_RE.match(content)
        or _FENCE_RE.match(content)
        or any(opening.match(content) for opening, _ in _HTML_BLOCKS)
    )


def parse_markdown_tables(text: str) -> tuple[MarkdownTable, ...]:
    """Parse every pipe table in ``text``, in document order.

    Text without a table, including empty input, yields an empty tuple.  A
    header and delimiter row with different cell counts do not form a table.

    Raises:
        TypeError: if ``text`` is not a string.
    """
    if not isinstance(text, str):
        raise TypeError("text must be a str")

    lines = _NEWLINE_RE.split(text.removeprefix(_BOM))
    tables: list[MarkdownTable] = []
    index = 0
    while index < len(lines):
        content = _content(lines[index])
        if not content:
            index += 1
            continue
        fence = _FENCE_RE.match(content)
        if fence is not None:
            index = _fence_end(fence.group("fence"), lines, index)
            continue
        html_end = _html_block_end(content, lines, index)
        if html_end is not None:
            index = html_end
            continue

        alignments = None
        if index + 1 < len(lines) and not _BLOCK_START_RE.match(content):
            alignments = _alignments(lines[index + 1])
        headers = _split_row(content) if alignments is not None else []
        if alignments is None or len(headers) != len(alignments):
            index += 1
            continue

        keys = _unique_keys(headers)
        rows: list[dict[str, str]] = []
        end = index + 2
        while end < len(lines) and not _ends_table(lines[end]):
            cells = _split_row(lines[end].strip(_BLANK))[: len(keys)]
            cells += [""] * (len(keys) - len(cells))
            rows.append(dict(zip(keys, cells)))
            end += 1
        tables.append(
            MarkdownTable(
                headers=tuple(headers),
                alignments=alignments,
                keys=keys,
                rows=tuple(rows),
                line=index + 1,
            )
        )
        index = end
    return tuple(tables)


def parse_markdown_table(text: str) -> MarkdownTable:
    """Parse the first pipe table in ``text``.

    Raises:
        TypeError: if ``text`` is not a string.
        ValueError: if ``text`` contains no table.  The message never includes
            document content.
    """
    tables = parse_markdown_tables(text)
    if not tables:
        raise ValueError("no Markdown pipe table found")
    return tables[0]
