"""Parse unified diffs and their ``@@`` hunk headers.

``parse_hunk_header`` turns a single ``@@ -a,b +c,d @@ section`` line into
old/new :class:`LineRange` values.  An omitted count means ``1``; a count of
``0`` denotes an empty range whose start is the line *before* the insertion
or deletion point, so ``0`` is only a valid start when the count is ``0``.

``parse_unified_diff`` walks a whole diff (``---``/``+++`` file headers
followed by hunks) and checks that every hunk body contains exactly as many
old-side (context and ``-``) and new-side (context and ``+``) lines as its
header declares.  ``\\ No newline at end of file`` markers are accepted and
not counted.  Any inconsistency raises :class:`HunkParseError` carrying the
1-based line number of the offending line.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

_HUNK_HEADER_RE = re.compile(
    r"^@@ -(?P<old_start>\d+)(?:,(?P<old_count>\d+))? "
    r"\+(?P<new_start>\d+)(?:,(?P<new_count>\d+))? @@"
    r"(?: (?P<section>.*))?$"
)
_OLD_FILE_PREFIX = "--- "
_NEW_FILE_PREFIX = "+++ "
_NO_NEWLINE_PREFIX = "\\"


class HunkParseError(ValueError):
    """Raised when a diff or hunk header is malformed or inconsistent."""

    def __init__(self, message: str, line_number: int | None = None) -> None:
        self.line_number = line_number
        if line_number is not None:
            message = f"line {line_number}: {message}"
        super().__init__(message)


@dataclass(frozen=True)
class LineRange:
    """A ``start,count`` range from one side of a hunk header."""

    start: int
    count: int

    @property
    def end(self) -> int:
        """Last line covered by the range, or ``start`` when it is empty."""
        return self.start + self.count - 1 if self.count else self.start


@dataclass(frozen=True)
class HunkHeader:
    """A parsed ``@@`` line."""

    old: LineRange
    new: LineRange
    section: str = ""


@dataclass(frozen=True)
class Hunk:
    """A hunk header together with its validated body lines."""

    header: HunkHeader
    lines: tuple[str, ...]
    line_number: int


@dataclass(frozen=True)
class FileDiff:
    """All hunks for one ``---``/``+++`` file pair."""

    old_path: str
    new_path: str
    hunks: tuple[Hunk, ...]


def _parse_range(start_text: str, count_text: str | None) -> LineRange:
    start = int(start_text)
    count = 1 if count_text is None else int(count_text)
    if start == 0 and count != 0:
        raise HunkParseError(
            f"range start 0 requires count 0, got count {count}"
        )
    return LineRange(start=start, count=count)


def parse_hunk_header(line: str) -> HunkHeader:
    """Parse one ``@@ -a[,b] +c[,d] @@[ section]`` line."""
    if not isinstance(line, str):
        raise TypeError(f"hunk header must be str, got {type(line).__name__}")
    match = _HUNK_HEADER_RE.match(line.rstrip("\r\n"))
    if match is None:
        raise HunkParseError(f"malformed hunk header: {line!r}")
    return HunkHeader(
        old=_parse_range(match["old_start"], match["old_count"]),
        new=_parse_range(match["new_start"], match["new_count"]),
        section=match["section"] or "",
    )


def _file_path(header_line: str, prefix: str) -> str:
    """Return the path from a file header, dropping any tab-separated stamp."""
    path = header_line[len(prefix):].split("\t", 1)[0]
    if not path:
        raise ValueError("empty path")
    return path


def _is_hunk_body_line(line: str) -> bool:
    if line.startswith((_OLD_FILE_PREFIX, _NEW_FILE_PREFIX)):
        return False
    return line[:1] in (" ", "-", "+")


def parse_unified_diff(text: str) -> tuple[FileDiff, ...]:
    """Parse a unified diff and validate each hunk's line counts.

    Lines outside hunks that are neither file headers nor hunk headers (for
    example ``diff --git`` or ``index`` metadata) are ignored.
    """
    if not isinstance(text, str):
        raise TypeError(f"diff text must be str, got {type(text).__name__}")
    lines = text.splitlines()
    files: list[FileDiff] = []
    old_path: str | None = None
    new_path: str | None = None
    hunks: list[Hunk] = []
    index = 0

    def flush() -> None:
        if old_path is not None and new_path is not None:
            files.append(FileDiff(old_path, new_path, tuple(hunks)))

    while index < len(lines):
        line = lines[index]
        number = index + 1
        if line.startswith(_OLD_FILE_PREFIX):
            if index + 1 >= len(lines) or not lines[index + 1].startswith(
                _NEW_FILE_PREFIX
            ):
                raise HunkParseError("'---' header not followed by '+++'", number)
            flush()
            try:
                old_path = _file_path(line, _OLD_FILE_PREFIX)
                new_path = _file_path(lines[index + 1], _NEW_FILE_PREFIX)
            except ValueError:
                raise HunkParseError("empty path in file header", number) from None
            hunks = []
            index += 2
        elif line.startswith(_NEW_FILE_PREFIX):
            raise HunkParseError("'+++' header without preceding '---'", number)
        elif line.startswith("@@"):
            if new_path is None:
                raise HunkParseError("hunk before any file header", number)
            try:
                header = parse_hunk_header(line)
            except HunkParseError as exc:
                raise HunkParseError(str(exc), number) from None
            index = _consume_hunk(lines, index + 1, header, number, hunks)
        elif _is_hunk_body_line(line):
            raise HunkParseError(
                "hunk line outside of a hunk (counts exceeded?)", number
            )
        else:
            index += 1
    flush()
    return tuple(files)


def _consume_hunk(
    lines: list[str],
    index: int,
    header: HunkHeader,
    header_number: int,
    hunks: list[Hunk],
) -> int:
    """Read one hunk body, append it to ``hunks`` and return the next index."""
    old_left = header.old.count
    new_left = header.new.count
    body: list[str] = []
    while old_left or new_left:
        if index >= len(lines):
            raise HunkParseError(
                f"hunk truncated: {old_left} old and {new_left} new "
                "line(s) missing",
                header_number,
            )
        line = lines[index]
        kind = line[:1]
        if kind == " ":
            old_left -= 1
            new_left -= 1
        elif kind == "-":
            old_left -= 1
        elif kind == "+":
            new_left -= 1
        elif kind == _NO_NEWLINE_PREFIX and body:
            pass
        else:
            raise HunkParseError(f"unexpected line in hunk: {line!r}", index + 1)
        if old_left < 0 or new_left < 0:
            raise HunkParseError(
                "hunk body exceeds declared "
                f"{'old' if old_left < 0 else 'new'} line count",
                index + 1,
            )
        body.append(line)
        index += 1
    if index < len(lines) and lines[index].startswith(_NO_NEWLINE_PREFIX) and body:
        body.append(lines[index])
        index += 1
    hunks.append(Hunk(header=header, lines=tuple(body), line_number=header_number))
    return index
