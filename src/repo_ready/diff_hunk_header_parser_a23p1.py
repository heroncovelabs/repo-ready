"""Parse unified diffs and their ``@@`` hunk headers with strict validation.

``parse_hunk_header`` turns a single ``@@ -a,b +c,d @@ section`` line into a
:class:`HunkHeader`.  An omitted count means ``1``; a start of ``0`` is only
valid together with a count of ``0`` (the empty side of a creation/deletion).

``parse_unified_diff`` splits a whole diff into :class:`FilePatch` objects.
Each hunk body is consumed by counting lines against its header: context
(`` ``) lines count on both sides, ``-`` lines on the old side and ``+`` lines
on the new side, while ``\\ No newline at end of file`` markers count on
neither.  A hunk that ends early, overruns its counts, or overlaps the previous
hunk of the same file raises :class:`DiffParseError`.  Lines outside files and
hunks (``diff --git``, ``index`` and similar metadata) are ignored.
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
_HUNK_PREFIX = "@@"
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
    """Old/new line ranges declared by an ``@@`` header."""

    old_start: int
    old_count: int
    new_start: int
    new_count: int
    section: str = ""


@dataclass(frozen=True)
class Hunk:
    """A hunk header together with its raw body lines."""

    header: HunkHeader
    lines: tuple[str, ...]


@dataclass(frozen=True)
class FilePatch:
    """All hunks for one ``---``/``+++`` file pair."""

    old_path: str
    new_path: str
    hunks: tuple[Hunk, ...]


def parse_hunk_header(line: str) -> HunkHeader:
    """Parse one ``@@ -a[,b] +c[,d] @@[ section]`` line."""
    if not isinstance(line, str):
        raise TypeError(f"hunk header must be a str, got {type(line).__name__}")
    match = _HUNK_HEADER_RE.match(line.rstrip("\r\n"))
    if match is None:
        raise DiffParseError(f"malformed hunk header: {line!r}")
    old_start = int(match["old_start"])
    old_count = _count(match["old_count"])
    new_start = int(match["new_start"])
    new_count = _count(match["new_count"])
    _check_range("old", old_start, old_count)
    _check_range("new", new_start, new_count)
    return HunkHeader(
        old_start=old_start,
        old_count=old_count,
        new_start=new_start,
        new_count=new_count,
        section=match["section"] or "",
    )


def parse_unified_diff(text: str) -> tuple[FilePatch, ...]:
    """Parse a unified diff into file patches, validating every hunk."""
    if not isinstance(text, str):
        raise TypeError(f"diff text must be a str, got {type(text).__name__}")
    lines = text.splitlines()
    patches: list[FilePatch] = []
    index = 0
    while index < len(lines):
        if not lines[index].startswith(_OLD_FILE_PREFIX):
            if lines[index].startswith(_HUNK_PREFIX):
                raise DiffParseError("hunk header without file header", index + 1)
            index += 1
            continue
        patch, index = _parse_file_patch(lines, index)
        patches.append(patch)
    return tuple(patches)


def _parse_file_patch(lines: list[str], index: int) -> tuple[FilePatch, int]:
    old_path = _header_path(lines[index], _OLD_FILE_PREFIX, index + 1)
    index += 1
    if index >= len(lines) or not lines[index].startswith(_NEW_FILE_PREFIX):
        raise DiffParseError("expected '+++' file header", index + 1)
    new_path = _header_path(lines[index], _NEW_FILE_PREFIX, index + 1)
    index += 1

    hunks: list[Hunk] = []
    while index < len(lines) and lines[index].startswith(_HUNK_PREFIX):
        try:
            header = parse_hunk_header(lines[index])
        except DiffParseError as exc:
            raise DiffParseError(str(exc), index + 1) from None
        if hunks:
            _check_order(hunks[-1].header, header, index + 1)
        body, index = _consume_body(lines, index + 1, header)
        hunks.append(Hunk(header=header, lines=body))
    if not hunks:
        raise DiffParseError(f"file {new_path!r} has no hunks", index + 1)
    return FilePatch(old_path=old_path, new_path=new_path, hunks=tuple(hunks)), index


def _consume_body(
    lines: list[str], index: int, header: HunkHeader
) -> tuple[tuple[str, ...], int]:
    old_left = header.old_count
    new_left = header.new_count
    body: list[str] = []
    while old_left or new_left:
        line = lines[index] if index < len(lines) else ""
        tag = line[:1]
        if tag == " ":
            old_left -= 1
            new_left -= 1
        elif tag == "-":
            old_left -= 1
        elif tag == "+":
            new_left -= 1
        elif tag != _NO_NEWLINE_PREFIX:
            raise DiffParseError(
                f"hunk ended early: missing {old_left} old and {new_left} new lines",
                index + 1,
            )
        if old_left < 0 or new_left < 0:
            raise DiffParseError("hunk has more lines than its header declares", index + 1)
        body.append(line)
        index += 1
    while index < len(lines) and lines[index].startswith(_NO_NEWLINE_PREFIX):
        body.append(lines[index])
        index += 1
    if index < len(lines) and _is_body_line(lines[index]):
        raise DiffParseError("hunk has more lines than its header declares", index + 1)
    return tuple(body), index


def _is_body_line(line: str) -> bool:
    """True for a hunk body line; a ``---`` line starts the next file instead."""
    return line[:1] in (" ", "+", "-") and not line.startswith(_OLD_FILE_PREFIX)


def _check_order(previous: HunkHeader, current: HunkHeader, line_number: int) -> None:
    if current.old_start < previous.old_start + previous.old_count:
        raise DiffParseError("hunk overlaps or precedes the previous hunk", line_number)
    if current.new_start < previous.new_start + previous.new_count:
        raise DiffParseError("hunk overlaps or precedes the previous hunk", line_number)


def _count(raw: str | None) -> int:
    return 1 if raw is None else int(raw)


def _check_range(side: str, start: int, count: int) -> None:
    if start == 0 and count != 0:
        raise DiffParseError(f"{side} range starts at 0 but has {count} lines")


def _header_path(line: str, prefix: str, line_number: int) -> str:
    path = line[len(prefix):].split("\t", 1)[0]
    if not path:
        raise DiffParseError(f"empty path in {prefix.strip()!r} header", line_number)
    return path
