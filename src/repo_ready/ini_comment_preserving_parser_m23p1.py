"""Parse INI text into ordered records with line numbers and comments.

Grammar
-------
Lines end with ``\\n``, ``\\r\\n`` or ``\\r`` and are numbered from 1.  One
leading byte order mark is ignored.  Surrounding whitespace on a line is
insignificant, so indentation never continues a previous value.

* Blank lines are skipped.
* A line starting with ``;`` or ``#`` is a comment.
* ``[name]`` starts a section.  The name is stripped, must not be empty and
  must not contain ``[`` or ``]``.  Only a comment may follow the header.
* Every other line is ``key = value`` or ``key: value``, split at the first
  ``=`` or ``:``.  The key must not be empty; the value may be.  Quotes,
  ``;`` and ``#`` are ordinary characters inside a value.

Keys that appear before the first header belong to the section ``""``.  A
section may be reopened, but a key must be unique within its section across
all of its blocks.  Section names and keys are case-sensitive.

Only the Python standard library is used; results are fully deterministic.
"""

import re
from dataclasses import dataclass

__all__ = [
    "DuplicateKeyError",
    "IniComment",
    "IniDocument",
    "IniParseError",
    "IniRecord",
    "parse_ini",
]

_NEWLINE = re.compile(r"\r\n|\r|\n")
_DELIMITER = re.compile(r"[=:]")
_HEADER = re.compile(r"\[([^\[\]]*)\](.*)")
_COMMENT_PREFIXES = (";", "#")


class IniParseError(ValueError):
    """Invalid INI text; ``line`` is the 1-based offending line."""

    def __init__(self, line: int, message: str) -> None:
        super().__init__(f"line {line}: {message}")
        self.line = line


class DuplicateKeyError(IniParseError):
    """A key repeats within one section; ``first_line`` is its first use."""

    def __init__(self, line: int, section: str, key: str, first_line: int) -> None:
        super().__init__(
            line,
            f"duplicate key {key!r} in section {section!r} (first defined on line {first_line})",
        )
        self.section = section
        self.key = key
        self.first_line = first_line


@dataclass(frozen=True)
class IniRecord:
    """One ``key = value`` entry."""

    section: str
    key: str
    value: str
    line: int


@dataclass(frozen=True)
class IniComment:
    """One comment; ``text`` starts with its ``;`` or ``#`` marker."""

    text: str
    line: int


@dataclass(frozen=True)
class IniDocument:
    """Records and comments, each in source order."""

    records: tuple[IniRecord, ...]
    comments: tuple[IniComment, ...]


def parse_ini(text: str) -> IniDocument:
    """Parse ``text`` as described in the module docstring.

    Args:
        text: Complete INI document.

    Returns:
        The records and comments found.  Sections without keys yield no
        records.

    Raises:
        TypeError: ``text`` is not a ``str``.
        DuplicateKeyError: A key repeats within a section.
        IniParseError: A line is malformed or contains a NUL character.
    """
    if not isinstance(text, str):
        raise TypeError(f"text must be a str, got {type(text).__name__}")

    records: list[IniRecord] = []
    comments: list[IniComment] = []
    first_lines: dict[tuple[str, str], int] = {}
    section = ""

    for number, raw in enumerate(_NEWLINE.split(text.removeprefix("\ufeff")), start=1):
        if "\0" in raw:
            raise IniParseError(number, "NUL character")
        line = raw.strip()
        if not line:
            continue
        if line.startswith(_COMMENT_PREFIXES):
            comments.append(IniComment(line, number))
            continue

        if line.startswith("["):
            match = _HEADER.fullmatch(line)
            if match is None:
                raise IniParseError(number, "malformed section header")
            section = match[1].strip()
            if not section:
                raise IniParseError(number, "empty section name")
            trailing = match[2].strip()
            if trailing:
                if not trailing.startswith(_COMMENT_PREFIXES):
                    raise IniParseError(number, "unexpected text after section header")
                comments.append(IniComment(trailing, number))
            continue

        delimiter = _DELIMITER.search(line)
        if delimiter is None:
            raise IniParseError(number, "expected 'key = value', section header or comment")
        key = line[: delimiter.start()].strip()
        if not key:
            raise IniParseError(number, "empty key")
        first_line = first_lines.setdefault((section, key), number)
        if first_line != number:
            raise DuplicateKeyError(number, section, key, first_line)
        records.append(IniRecord(section, key, line[delimiter.end() :].strip(), number))

    return IniDocument(tuple(records), tuple(comments))
