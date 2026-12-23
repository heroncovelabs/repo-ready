"""Deterministic parsing of unified diffs and their ``@@`` hunk headers.

``parse_hunk_header`` turns a single ``@@ -a,b +c,d @@ section`` line into a
:class:`HunkHeader` with explicit old/new line ranges (an omitted count means
one line, as in ``diff -u`` and Git output).

``parse_unified_diff`` walks a whole unified diff, groups hunks per file
(``---``/``+++`` header pair) and validates that every hunk body contains
exactly the number of old-side (context + removed) and new-side (context +
added) lines announced by its header.  Hunk bodies are consumed by count, so
removed lines such as ``--- x`` are never mistaken for file headers.  Lines
outside file sections (``diff --git``, ``index``, mode lines, preambles) are
ignored.  Any malformed or inconsistent input raises :class:`DiffParseError`
carrying the 1-based line number of the offending line.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

__all__ = [
    "DiffParseError",
    "FileDiff",
    "Hunk",
    "HunkHeader",
    "parse_hunk_header",
    "parse_unified_diff",
]

_HUNK_HEADER_RE = re.compile(
    r"^@@ -(?P<old_start>\d+)(?:,(?P<old_count>\d+))?"
    r" \+(?P<new_start>\d+)(?:,(?P<new_count>\d+))? @@"
    r"(?: (?P<section>.*))?$"
)
_OLD_FILE_PREFIX = "--- "
_NEW_FILE_PREFIX = "+++ "
_NO_NEWLINE_PREFIX = "\\"


class DiffParseError(ValueError):
    """Raised when a diff or hunk header is malformed or inconsistent."""

    def __init__(self, message: str, line_number: int | None = None) -> None:
        self.line_number = line_number
        if line_number is not None:
            message = f"line {line_number}: {message}"
        super().__init__(message)


@dataclass(frozen=True)
class HunkHeader:
    """Line ranges announced by one ``@@`` hunk header."""

    old_start: int
    old_count: int
    new_start: int
    new_count: int
    section: str = ""

    @property
    def old_range(self) -> range:
        """1-based old-side line numbers covered by the hunk."""
        return range(self.old_start, self.old_start + self.old_count)

    @property
    def new_range(self) -> range:
        """1-based new-side line numbers covered by the hunk."""
        return range(self.new_start, self.new_start + self.new_count)


@dataclass(frozen=True)
class Hunk:
    """A hunk header together with its body lines (markers included)."""

    header: HunkHeader
    lines: tuple[str, ...]

    @property
    def added(self) -> int:
        return sum(1 for line in self.lines if line.startswith("+"))

    @property
    def removed(self) -> int:
        return sum(1 for line in self.lines if line.startswith("-"))


@dataclass(frozen=True)
class FileDiff:
    """All hunks for one ``---``/``+++`` file pair."""

    old_path: str
    new_path: str
    hunks: tuple[Hunk, ...]


def parse_hunk_header(line: str, line_number: int | None = None) -> HunkHeader:
    """Parse a ``@@ -a[,b] +c[,d] @@[ section]`` line into a :class:`HunkHeader`.

    A non-empty range must start at line 1 or later; an empty range (count 0)
    may start at 0, as used for file creation and deletion.
    """
    if not isinstance(line, str):
        raise TypeError("hunk header must be a string")
    match = _HUNK_HEADER_RE.match(line.rstrip("\r\n"))
    if match is None:
        raise DiffParseError(f"malformed hunk header: {line!r}", line_number)

    old_start = int(match["old_start"])
    new_start = int(match["new_start"])
    old_count = 1 if match["old_count"] is None else int(match["old_count"])
    new_count = 1 if match["new_count"] is None else int(match["new_count"])
    sides = (("old", old_start, old_count), ("new", new_start, new_count))
    for side, start, count in sides:
        if count > 0 and start == 0:
            raise DiffParseError(
                f"{side} range starts at 0 but spans {count} line(s)", line_number
            )
    return HunkHeader(
        old_start=old_start,
        old_count=old_count,
        new_start=new_start,
        new_count=new_count,
        section=match["section"] or "",
    )


def parse_unified_diff(diff_text: str) -> tuple[FileDiff, ...]:
    """Parse ``diff_text`` into per-file hunks, validating hunk line counts."""
    if not isinstance(diff_text, str):
        raise TypeError("diff_text must be a string")

    lines = _split_lines(diff_text)
    files: list[FileDiff] = []
    index = 0
    while index < len(lines):
        line = lines[index]
        if line.startswith("@@"):
            raise DiffParseError("hunk header outside of a file section", index + 1)
        if not line.startswith(_OLD_FILE_PREFIX):
            index += 1
            continue

        old_path = _file_header_path(line, _OLD_FILE_PREFIX)
        index += 1
        if index >= len(lines) or not lines[index].startswith(_NEW_FILE_PREFIX):
            raise DiffParseError("'---' header not followed by '+++' header", index)
        new_path = _file_header_path(lines[index], _NEW_FILE_PREFIX)
        index += 1

        hunks: list[Hunk] = []
        while index < len(lines) and lines[index].startswith("@@"):
            hunk, index = _parse_hunk(lines, index)
            hunks.append(hunk)
        if not hunks:
            raise DiffParseError(f"no hunks for file {new_path!r}", index)
        files.append(FileDiff(old_path=old_path, new_path=new_path, hunks=tuple(hunks)))
    return tuple(files)


def _split_lines(text: str) -> list[str]:
    """Split on ``\\n`` only (keeping form feeds etc. inside content lines)."""
    lines = text.split("\n")
    if lines[-1] == "":
        lines.pop()
    return [line[:-1] if line.endswith("\r") else line for line in lines]


def _file_header_path(line: str, prefix: str) -> str:
    """Return the path of a ``---``/``+++`` line, dropping any tab-separated timestamp."""
    return line[len(prefix) :].split("\t", 1)[0]


def _parse_hunk(lines: list[str], index: int) -> tuple[Hunk, int]:
    """Consume the hunk starting at ``lines[index]``; return it and the next index."""
    header = parse_hunk_header(lines[index], index + 1)
    old_left = header.old_count
    new_left = header.new_count
    body: list[str] = []
    index += 1
    while index < len(lines):
        line = lines[index]
        if line.startswith(_NO_NEWLINE_PREFIX):
            if not body:
                raise DiffParseError("'\\' marker before any hunk line", index + 1)
            body.append(line)
            index += 1
            continue
        marker = line[:1]
        if old_left == 0 and new_left == 0:
            if marker in (" ", "+") or (marker == "-" and not line.startswith(_OLD_FILE_PREFIX)):
                raise _excess_lines_error(header, index + 1)
            break

        if marker == " ":
            old_left -= 1
            new_left -= 1
        elif marker == "-":
            old_left -= 1
        elif marker == "+":
            new_left -= 1
        else:
            raise DiffParseError(
                f"hunk ended early: expected {old_left} more old and "
                f"{new_left} more new line(s), got {line!r}",
                index + 1,
            )
        if old_left < 0 or new_left < 0:
            raise _excess_lines_error(header, index + 1)
        body.append(line)
        index += 1

    if old_left or new_left:
        raise DiffParseError(
            f"unexpected end of diff: expected {old_left} more old and "
            f"{new_left} more new line(s)",
            index,
        )
    return Hunk(header=header, lines=tuple(body)), index


def _excess_lines_error(header: HunkHeader, line_number: int) -> DiffParseError:
    return DiffParseError(
        f"hunk body exceeds header counts -{header.old_count} +{header.new_count}",
        line_number,
    )
