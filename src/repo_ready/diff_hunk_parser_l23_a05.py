"""Unified-diff parser extracting per-file change status and exact line ranges.

``parse_unified_diff`` understands the unified-diff syntax emitted by Git
(``diff --git`` headers, ``new``/``deleted file mode``, ``rename from``/``to``,
``Binary files ... differ`` and ``GIT binary patch`` markers, C-style quoted
paths) as well as plain ``---``/``+++`` diffs.  Each file becomes a
:class:`DiffFile` whose status is one of ``added``, ``modified``, ``deleted``
or ``renamed``; every hunk records its header ranges plus the exact line
ranges that were added (new-file numbering) and removed (old-file numbering).

Paths are validated fail-closed: absolute paths and ``..`` segments raise
:class:`UnsafePathError` instead of being silently skipped.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

ADDED = "added"
MODIFIED = "modified"
DELETED = "deleted"
RENAMED = "renamed"

_DEV_NULL = "/dev/null"
_DIFF_GIT_PREFIX = "diff --git "
_HUNK_RE = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")
_BINARY_RE = re.compile(r"^Binary files (.+) and (.+) differ$")
_DRIVE_RE = re.compile(r"^[A-Za-z]:")
_OCTAL_RE = re.compile(r"[0-7]{3}")
_ESCAPES = {
    "a": 0x07,
    "b": 0x08,
    "t": 0x09,
    "n": 0x0A,
    "v": 0x0B,
    "f": 0x0C,
    "r": 0x0D,
    "\\": 0x5C,
    '"': 0x22,
}


class DiffParseError(ValueError):
    """Raised when the diff text is malformed or truncated."""


class UnsafePathError(ValueError):
    """Raised when a diff names a path outside the repository root."""


def validate_path(path: str) -> str:
    """Return ``path`` unchanged, or raise if it is absolute or escapes the root."""
    if not path:
        raise UnsafePathError("empty path in diff")
    if path.startswith(("/", "\\")) or _DRIVE_RE.match(path):
        raise UnsafePathError(f"absolute path not allowed: {path!r}")
    if ".." in re.split(r"[\\/]", path):
        raise UnsafePathError(f"parent-directory segment not allowed: {path!r}")
    return path


@dataclass(frozen=True)
class LineRange:
    """Inclusive 1-based line range."""

    start: int
    end: int

    @property
    def length(self) -> int:
        return self.end - self.start + 1


@dataclass(frozen=True)
class Hunk:
    old_start: int
    old_count: int
    new_start: int
    new_count: int
    added: tuple[LineRange, ...] = ()
    removed: tuple[LineRange, ...] = ()

    @property
    def old_range(self) -> LineRange | None:
        if self.old_count == 0:
            return None
        return LineRange(self.old_start, self.old_start + self.old_count - 1)

    @property
    def new_range(self) -> LineRange | None:
        if self.new_count == 0:
            return None
        return LineRange(self.new_start, self.new_start + self.new_count - 1)


@dataclass(frozen=True)
class DiffFile:
    status: str
    old_path: str | None
    new_path: str | None
    hunks: tuple[Hunk, ...] = ()
    is_binary: bool = False

    @property
    def path(self) -> str:
        """The current path: the new side, or the old side for deletions."""
        return self.new_path or self.old_path or ""

    @property
    def paths(self) -> tuple[str, ...]:
        """Every repository path this change touches (both sides of a rename)."""
        return tuple(dict.fromkeys(p for p in (self.old_path, self.new_path) if p))

    @property
    def added_lines(self) -> tuple[LineRange, ...]:
        return tuple(r for hunk in self.hunks for r in hunk.added)

    @property
    def removed_lines(self) -> tuple[LineRange, ...]:
        return tuple(r for hunk in self.hunks for r in hunk.removed)


@dataclass
class _Section:
    """Mutable accumulator for one file's diff metadata."""

    from_git: bool = False
    header_old: str | None = None
    header_new: str | None = None
    minus: str | None = None
    plus: str | None = None
    rename_from: str | None = None
    rename_to: str | None = None
    new_file: bool = False
    deleted_file: bool = False
    binary: bool = False
    hunks: list[Hunk] = field(default_factory=list)


def parse_unified_diff(text: str) -> tuple[DiffFile, ...]:
    """Parse ``text`` into one :class:`DiffFile` per changed file, in diff order."""
    files: list[DiffFile] = []
    section: _Section | None = None
    lines = text.splitlines()
    index = 0
    while index < len(lines):
        line = lines[index]
        if line.startswith(_DIFF_GIT_PREFIX):
            if section is not None:
                files.append(_finish(section))
            old, new = _split_git_header(line[len(_DIFF_GIT_PREFIX):])
            section = _Section(from_git=True, header_old=old, header_new=new)
        elif (
            line.startswith("--- ")
            and index + 1 < len(lines)
            and lines[index + 1].startswith("+++ ")
        ):
            if (
                section is None
                or not section.from_git
                or section.hunks
                or section.minus is not None
            ):
                if section is not None:
                    files.append(_finish(section))
                section = _Section()
            section.minus = _header_path(line[4:], "a/")
            section.plus = _header_path(lines[index + 1][4:], "b/")
            index += 1
        elif section is None:
            pass  # preamble such as a commit message
        elif match := _HUNK_RE.match(line):
            hunk, index = _parse_hunk(match, lines, index + 1)
            section.hunks.append(hunk)
            continue
        elif line.startswith("new file mode"):
            section.new_file = True
        elif line.startswith("deleted file mode"):
            section.deleted_file = True
        elif line.startswith("rename from "):
            section.rename_from = _unquote(line[len("rename from "):])
        elif line.startswith("rename to "):
            section.rename_to = _unquote(line[len("rename to "):])
        elif match := _BINARY_RE.match(line):
            section.binary = True
            if section.minus is None:
                section.minus = _header_path(match.group(1), "a/")
                section.plus = _header_path(match.group(2), "b/")
        elif line == "GIT binary patch":
            section.binary = True
        index += 1
    if section is not None:
        files.append(_finish(section))
    return tuple(files)


def _finish(section: _Section) -> DiffFile:
    old = section.rename_from or section.minus or section.header_old
    new = section.rename_to or section.plus or section.header_new
    if section.new_file or old == _DEV_NULL:
        status, old = ADDED, None
    elif section.deleted_file or new == _DEV_NULL:
        status, new = DELETED, None
    elif old != new:
        status = RENAMED
    else:
        status = MODIFIED
    if old is None and new is None:
        raise DiffParseError("diff section names no file")
    for path in (old, new):
        if path is not None:
            validate_path(path)
    return DiffFile(
        status=status,
        old_path=old,
        new_path=new,
        hunks=tuple(section.hunks),
        is_binary=section.binary,
    )


def _parse_hunk(match: re.Match[str], lines: list[str], index: int) -> tuple[Hunk, int]:
    old_start, new_start = int(match.group(1)), int(match.group(3))
    old_count = int(match.group(2) or 1)
    new_count = int(match.group(4) or 1)
    old_left, new_left = old_count, new_count
    old_line, new_line = old_start, new_start
    added: list[int] = []
    removed: list[int] = []
    while old_left > 0 or new_left > 0:
        if index >= len(lines):
            raise DiffParseError(f"truncated hunk starting at line {old_start}")
        body = lines[index]
        tag = body[:1] or " "
        if tag == " ":
            old_line, new_line = old_line + 1, new_line + 1
            old_left, new_left = old_left - 1, new_left - 1
        elif tag == "-":
            removed.append(old_line)
            old_line, old_left = old_line + 1, old_left - 1
        elif tag == "+":
            added.append(new_line)
            new_line, new_left = new_line + 1, new_left - 1
        elif tag != "\\":
            raise DiffParseError(f"unexpected line in hunk: {body!r}")
        if old_left < 0 or new_left < 0:
            raise DiffParseError("hunk body exceeds its header counts")
        index += 1
    while index < len(lines) and lines[index].startswith("\\"):
        index += 1
    hunk = Hunk(
        old_start=old_start,
        old_count=old_count,
        new_start=new_start,
        new_count=new_count,
        added=_collapse(added),
        removed=_collapse(removed),
    )
    return hunk, index


def _collapse(numbers: list[int]) -> tuple[LineRange, ...]:
    ranges: list[LineRange] = []
    for number in numbers:
        if ranges and ranges[-1].end + 1 == number:
            ranges[-1] = LineRange(ranges[-1].start, number)
        else:
            ranges.append(LineRange(number, number))
    return tuple(ranges)


def _header_path(raw: str, prefix: str) -> str:
    if not raw.startswith('"'):
        raw = raw.split("\t", 1)[0]
    path = _unquote(raw.strip())
    if path == _DEV_NULL:
        return path
    return path[len(prefix):] if path.startswith(prefix) else path


def _split_git_header(rest: str) -> tuple[str, str]:
    if rest.startswith('"'):
        end = _closing_quote(rest)
        old, new = rest[: end + 1], rest[end + 1:].strip()
    elif rest.endswith('"') and ' "' in rest:
        split = rest.index(' "')
        old, new = rest[:split], rest[split + 1:]
    else:
        splits = [m.start() for m in re.finditer(" b/", rest)]
        if not splits:
            raise DiffParseError(f"malformed diff --git header: {rest!r}")
        # Prefer the split where both sides name the same file (a/X b/X).
        split = next((i for i in splits if rest[2:i] == rest[i + 3:]), splits[0])
        old, new = rest[:split], rest[split + 1:]
    return _header_path(old, "a/"), _header_path(new, "b/")


def _closing_quote(text: str) -> int:
    index = 1
    while index < len(text):
        if text[index] == "\\":
            index += 2
        elif text[index] == '"':
            return index
        else:
            index += 1
    raise DiffParseError(f"unterminated quoted path: {text!r}")


def _unquote(token: str) -> str:
    """Decode a Git C-style quoted path; unquoted tokens are returned as-is."""
    if len(token) < 2 or not (token.startswith('"') and token.endswith('"')):
        return token
    body = token[1:-1]
    out = bytearray()
    index = 0
    while index < len(body):
        char = body[index]
        if char != "\\":
            out += char.encode("utf-8")
            index += 1
            continue
        escape = body[index + 1: index + 2]
        if escape in _ESCAPES:
            out.append(_ESCAPES[escape])
            index += 2
        elif _OCTAL_RE.fullmatch(body[index + 1: index + 4]):
            out.append(int(body[index + 1: index + 4], 8))
            index += 4
        else:
            raise DiffParseError(f"invalid escape in quoted path: {token!r}")
    return out.decode("utf-8", errors="replace")
