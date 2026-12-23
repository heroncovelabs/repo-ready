"""Deterministic parsing of unified diffs and their ``@@`` hunk headers.

``parse_hunk_header`` turns a line such as ``@@ -10,3 +12,4 @@ def run():``
into a :class:`HunkHeader` holding the old/new start lines and line counts
(an omitted count defaults to ``1``, as in GNU diff and Git).

``parse_unified_diff`` walks a whole diff, grouping hunks under their
``---``/``+++`` file headers, and checks that every hunk body contains exactly
as many old-side (context and ``-``) and new-side (context and ``+``) lines as
its header declares.  ``\\ No newline at end of file`` markers are accepted and
not counted.  An empty line inside a hunk is treated as an empty context line,
because many tools strip the trailing space from such lines.

All invalid input raises :class:`DiffParseError` (a :class:`ValueError`) with
the 1-based line number of the offending line where applicable.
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
    r"^@@ -(?P<old_start>\d+)(?:,(?P<old_count>\d+))? "
    r"\+(?P<new_start>\d+)(?:,(?P<new_count>\d+))? @@"
    r"(?: (?P<section>.*))?$"
)
_OLD_FILE_PREFIX = "--- "
_NEW_FILE_PREFIX = "+++ "
_NO_NEWLINE_PREFIX = "\\"


class DiffParseError(ValueError):
    """Raised when a diff or hunk header is malformed or inconsistent."""

    def __init__(self, message: str, line_number: int | None = None) -> None:
        self.line_number = line_number
        prefix = f"line {line_number}: " if line_number is not None else ""
        super().__init__(prefix + message)


@dataclass(frozen=True)
class HunkHeader:
    """Line ranges declared by one ``@@ -a,b +c,d @@`` header."""

    old_start: int
    old_count: int
    new_start: int
    new_count: int
    section: str = ""

    @property
    def old_range(self) -> range:
        """Old-file line numbers covered by the hunk (empty if count is 0)."""
        return range(self.old_start, self.old_start + self.old_count)

    @property
    def new_range(self) -> range:
        """New-file line numbers covered by the hunk (empty if count is 0)."""
        return range(self.new_start, self.new_start + self.new_count)


@dataclass(frozen=True)
class Hunk:
    """A hunk header together with its raw body lines."""

    header: HunkHeader
    lines: tuple[str, ...]


@dataclass(frozen=True)
class FileDiff:
    """All hunks for one ``---``/``+++`` file pair."""

    old_path: str
    new_path: str
    hunks: tuple[Hunk, ...]


def _validate_side(name: str, start: int, count: int, line_number: int | None) -> None:
    if count > 0 and start == 0:
        raise DiffParseError(
            f"{name} start must be >= 1 when {name} count is {count}", line_number
        )


def parse_hunk_header(line: str, line_number: int | None = None) -> HunkHeader:
    """Parse a single ``@@`` hunk header line.

    ``line_number`` is only used to annotate error messages.
    """
    if not isinstance(line, str):
        raise TypeError(f"hunk header must be a str, got {type(line).__name__}")
    match = _HUNK_HEADER_RE.match(line.rstrip("\r\n"))
    if match is None:
        raise DiffParseError(f"malformed hunk header: {line!r}", line_number)
    old_start = int(match["old_start"])
    old_count = int(match["old_count"]) if match["old_count"] is not None else 1
    new_start = int(match["new_start"])
    new_count = int(match["new_count"]) if match["new_count"] is not None else 1
    _validate_side("old", old_start, old_count, line_number)
    _validate_side("new", new_start, new_count, line_number)
    return HunkHeader(
        old_start=old_start,
        old_count=old_count,
        new_start=new_start,
        new_count=new_count,
        section=match["section"] or "",
    )


def _strip_path(header_value: str) -> str:
    """Drop an optional tab-separated timestamp from a file header path."""
    path = header_value.split("\t", 1)[0].strip()
    if not path:
        raise ValueError("empty path")
    return path


class _HunkBuilder:
    """Accumulates body lines for one hunk and tracks remaining counts."""

    def __init__(self, header: HunkHeader, line_number: int) -> None:
        self.header = header
        self.line_number = line_number
        self.old_left = header.old_count
        self.new_left = header.new_count
        self.lines: list[str] = []

    @property
    def complete(self) -> bool:
        return self.old_left == 0 and self.new_left == 0

    def add(self, line: str, line_number: int) -> None:
        tag = line[:1]
        if tag in ("", " "):
            self.old_left -= 1
            self.new_left -= 1
        elif tag == "-":
            self.old_left -= 1
        elif tag == "+":
            self.new_left -= 1
        else:
            raise DiffParseError(f"unexpected line inside hunk: {line!r}", line_number)
        if self.old_left < 0 or self.new_left < 0:
            raise DiffParseError(
                "hunk body exceeds the line counts declared in its header",
                line_number,
            )
        self.lines.append(line)

    def build(self) -> Hunk:
        if not self.complete:
            header = self.header
            raise DiffParseError(
                "hunk body ended early: expected "
                f"{header.old_count} old/{header.new_count} new lines, missing "
                f"{self.old_left} old/{self.new_left} new",
                self.line_number,
            )
        return Hunk(header=self.header, lines=tuple(self.lines))


def parse_unified_diff(text: str) -> tuple[FileDiff, ...]:
    """Parse a unified diff into file sections with count-validated hunks.

    Lines outside file sections (``diff --git``, ``index``, mode lines, mail
    preambles) are ignored.  Within a file section, any non-header line that
    appears after a complete hunk is reported as a count mismatch.
    """
    if not isinstance(text, str):
        raise TypeError(f"diff text must be a str, got {type(text).__name__}")

    files: list[FileDiff] = []
    old_path: str | None = None
    new_path: str | None = None
    hunks: list[Hunk] = []
    builder: _HunkBuilder | None = None
    pending_old: tuple[str, int] | None = None

    def close_file() -> None:
        nonlocal old_path, new_path, hunks
        if old_path is not None and new_path is not None:
            files.append(FileDiff(old_path, new_path, tuple(hunks)))
        old_path = new_path = None
        hunks = []

    lines = text.splitlines()
    for index, line in enumerate(lines, start=1):
        if builder is not None:
            if not builder.complete:
                if line.startswith(_NO_NEWLINE_PREFIX):
                    continue
                builder.add(line, index)
                continue
            if line.startswith(_NO_NEWLINE_PREFIX):
                continue
            hunks.append(builder.build())
            builder = None

        if pending_old is not None:
            old_value, old_line = pending_old
            pending_old = None
            if not line.startswith(_NEW_FILE_PREFIX):
                raise DiffParseError(
                    f"expected '+++' header after '---' header on line {old_line}",
                    index,
                )
            close_file()
            try:
                old_path = _strip_path(old_value)
                new_path = _strip_path(line[len(_NEW_FILE_PREFIX):])
            except ValueError:
                raise DiffParseError("file header has an empty path", index) from None
            continue

        if line.startswith(_OLD_FILE_PREFIX):
            pending_old = (line[len(_OLD_FILE_PREFIX):], index)
        elif line.startswith("@@"):
            if old_path is None:
                raise DiffParseError("hunk header before any file header", index)
            builder = _HunkBuilder(parse_hunk_header(line, index), index)
        elif line.startswith("diff "):
            close_file()
        elif old_path is not None and hunks and line[:1] in (" ", "+", "-"):
            raise DiffParseError(
                f"line outside any hunk (header counts too small?): {line!r}", index
            )

    if pending_old is not None:
        raise DiffParseError("'---' header without matching '+++' header", pending_old[1])
    if builder is not None:
        hunks.append(builder.build())
    close_file()
    return tuple(files)
