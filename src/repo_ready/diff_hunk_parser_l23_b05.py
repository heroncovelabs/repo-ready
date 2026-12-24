"""Unified-diff parser producing per-file change records with exact line ranges.

The parser understands the Git flavour of unified diffs: ``diff --git``
headers, ``---``/``+++`` file headers, ``new file``/``deleted file`` mode
lines, ``rename from``/``rename to`` and ``copy from``/``copy to`` metadata,
C-style quoted paths, ``/dev/null`` markers, ``Binary files ... differ`` and
``GIT binary patch`` sections.  Plain ``---``/``+++`` diffs without a
``diff --git`` header are accepted as well.

Every path is validated before it is returned: absolute paths and paths
containing ``..`` segments raise :class:`PathTraversalError` and abort the
whole parse (fail-closed), so callers never see a partially trusted result.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass, field

ADDED = "added"
MODIFIED = "modified"
DELETED = "deleted"
RENAMED = "renamed"

_DEV_NULL = "/dev/null"
_HUNK_RE = re.compile(
    r"^@@ -(?P<old_start>\d+)(?:,(?P<old_count>\d+))? "
    r"\+(?P<new_start>\d+)(?:,(?P<new_count>\d+))? @@"
)
_DIFF_GIT_RE = re.compile(r'^diff --git (?P<a>"(?:[^"\\]|\\.)*"|\S+) (?P<b>"(?:[^"\\]|\\.)*"|\S+)$')
_DRIVE_RE = re.compile(r"^[A-Za-z]:")
_ESCAPES = {"a": 7, "b": 8, "t": 9, "n": 10, "v": 11, "f": 12, "r": 13, "\\": 92, '"': 34}


class DiffParseError(ValueError):
    """Raised when the diff text is structurally malformed."""


class PathTraversalError(DiffParseError):
    """Raised for absolute paths or paths containing ``..`` segments."""


@dataclass(frozen=True)
class LineRange:
    """Inclusive range of line numbers on one side of the diff."""

    start: int
    end: int


@dataclass(frozen=True)
class Hunk:
    """One ``@@`` hunk with the exact lines it adds and removes."""

    old_start: int
    old_count: int
    new_start: int
    new_count: int
    added: tuple[LineRange, ...] = ()
    removed: tuple[LineRange, ...] = ()


@dataclass(frozen=True)
class FileChange:
    """A single file touched by the diff.

    ``path`` is the new-side path, except for deletions where it is the path
    that was removed.  ``old_path`` is set only for renames and copies.
    """

    path: str
    status: str
    old_path: str | None = None
    is_binary: bool = False
    hunks: tuple[Hunk, ...] = ()

    @property
    def paths(self) -> tuple[str, ...]:
        """All repository paths touched by this change (old side first)."""
        if self.old_path is not None and self.old_path != self.path:
            return (self.old_path, self.path)
        return (self.path,)

    @property
    def added_lines(self) -> tuple[LineRange, ...]:
        return tuple(r for hunk in self.hunks for r in hunk.added)

    @property
    def removed_lines(self) -> tuple[LineRange, ...]:
        return tuple(r for hunk in self.hunks for r in hunk.removed)


@dataclass
class _Section:
    header_a: str | None = None
    header_b: str | None = None
    minus: str | None = None
    plus: str | None = None
    rename_from: str | None = None
    rename_to: str | None = None
    copy_from: str | None = None
    copy_to: str | None = None
    new_file: bool = False
    deleted_file: bool = False
    is_binary: bool = False
    hunks: list[Hunk] = field(default_factory=list)


def validate_path(path: str) -> str:
    """Return ``path`` unchanged if it is a safe repository-relative path.

    Raises :class:`PathTraversalError` for empty, absolute, drive-qualified,
    NUL-containing paths, or any path with a ``..`` segment.
    """
    if not path or "\x00" in path:
        raise PathTraversalError(f"invalid path in diff: {path!r}")
    if path.startswith(("/", "\\")) or _DRIVE_RE.match(path):
        raise PathTraversalError(f"absolute path in diff: {path!r}")
    if ".." in re.split(r"[\\/]", path):
        raise PathTraversalError(f"path traversal in diff: {path!r}")
    return path


def parse_unified_diff(text: str) -> list[FileChange]:
    """Parse ``text`` into one :class:`FileChange` per touched file."""
    lines = text.splitlines()
    sections: list[_Section] = []
    current: _Section | None = None
    i = 0
    while i < len(lines):
        line = lines[i]
        if line.startswith("diff --git "):
            current = _Section()
            sections.append(current)
            match = _DIFF_GIT_RE.match(line)
            if match:
                current.header_a = _unquote(match.group("a"))
                current.header_b = _unquote(match.group("b"))
        elif line.startswith("--- ") and i + 1 < len(lines) and lines[i + 1].startswith("+++ "):
            if current is None or current.hunks or current.minus is not None:
                current = _Section()
                sections.append(current)
            current.minus = _header_path(line[4:])
            current.plus = _header_path(lines[i + 1][4:])
            i += 1
        elif current is None:
            pass  # preamble such as a commit message
        elif line.startswith("@@"):
            hunk, i = _parse_hunk(lines, i)
            current.hunks.append(hunk)
            continue
        elif line.startswith("new file mode"):
            current.new_file = True
        elif line.startswith("deleted file mode"):
            current.deleted_file = True
        elif line.startswith("rename from "):
            current.rename_from = _unquote(line[len("rename from "):])
        elif line.startswith("rename to "):
            current.rename_to = _unquote(line[len("rename to "):])
        elif line.startswith("copy from "):
            current.copy_from = _unquote(line[len("copy from "):])
        elif line.startswith("copy to "):
            current.copy_to = _unquote(line[len("copy to "):])
        elif line.startswith("Binary files ") or line == "GIT binary patch":
            current.is_binary = True
            if line.startswith("Binary files "):
                _apply_binary_header(current, line)
        i += 1
    return [_to_change(section) for section in sections]


def _parse_hunk(lines: list[str], index: int) -> tuple[Hunk, int]:
    match = _HUNK_RE.match(lines[index])
    if not match:
        raise DiffParseError(f"malformed hunk header: {lines[index]!r}")
    old_start = int(match.group("old_start"))
    new_start = int(match.group("new_start"))
    old_count = _count(match.group("old_count"))
    new_count = _count(match.group("new_count"))
    old_line, new_line = old_start, new_start
    old_left, new_left = old_count, new_count
    added: list[int] = []
    removed: list[int] = []
    index += 1
    while old_left > 0 or new_left > 0:
        if index >= len(lines):
            raise DiffParseError("truncated hunk")
        body = lines[index]
        tag = body[:1]
        if tag == "+" and new_left > 0:
            added.append(new_line)
            new_line += 1
            new_left -= 1
        elif tag == "-" and old_left > 0:
            removed.append(old_line)
            old_line += 1
            old_left -= 1
        elif tag in (" ", "") and old_left > 0 and new_left > 0:
            old_line += 1
            new_line += 1
            old_left -= 1
            new_left -= 1
        elif tag != "\\":
            raise DiffParseError(f"unexpected line in hunk: {body!r}")
        index += 1
    while index < len(lines) and lines[index].startswith("\\"):
        index += 1  # "\ No newline at end of file"
    hunk = Hunk(
        old_start=old_start,
        old_count=old_count,
        new_start=new_start,
        new_count=new_count,
        added=_collapse(added),
        removed=_collapse(removed),
    )
    return hunk, index


def _count(raw: str | None) -> int:
    return 1 if raw is None else int(raw)


def _collapse(numbers: Iterable[int]) -> tuple[LineRange, ...]:
    ranges: list[LineRange] = []
    for number in numbers:
        if ranges and ranges[-1].end + 1 == number:
            ranges[-1] = LineRange(ranges[-1].start, number)
        else:
            ranges.append(LineRange(number, number))
    return tuple(ranges)


def _apply_binary_header(section: _Section, line: str) -> None:
    match = re.match(r"^Binary files (.+) and (.+) differ$", line)
    if match:
        section.minus = section.minus or _header_path(match.group(1))
        section.plus = section.plus or _header_path(match.group(2))


def _header_path(raw: str) -> str:
    return _unquote(raw.split("\t", 1)[0])


def _unquote(raw: str) -> str:
    raw = raw.strip()
    if not (len(raw) >= 2 and raw.startswith('"') and raw.endswith('"')):
        return raw
    body = raw[1:-1]
    out = bytearray()
    i = 0
    while i < len(body):
        char = body[i]
        if char != "\\" or i + 1 >= len(body):
            out.extend(char.encode("utf-8"))
            i += 1
            continue
        nxt = body[i + 1]
        if nxt in _ESCAPES:
            out.append(_ESCAPES[nxt])
            i += 2
        elif re.match(r"[0-7]{3}", body[i + 1:i + 4]):
            out.append(int(body[i + 1:i + 4], 8))
            i += 4
        else:
            raise DiffParseError(f"invalid escape in quoted path: {raw!r}")
    return out.decode("utf-8", errors="replace")


def _strip_prefix(path: str | None) -> str | None:
    if path is None or path == _DEV_NULL:
        return None
    if path.startswith(("a/", "b/")):
        path = path[2:]
    return validate_path(path)


def _to_change(section: _Section) -> FileChange:
    old = _strip_prefix(section.minus)
    new = _strip_prefix(section.plus)
    header_old = _strip_prefix(section.header_a)
    header_new = _strip_prefix(section.header_b)
    rename_from = section.rename_from and validate_path(section.rename_from)
    rename_to = section.rename_to and validate_path(section.rename_to)
    copy_from = section.copy_from and validate_path(section.copy_from)
    copy_to = section.copy_to and validate_path(section.copy_to)
    hunks = tuple(section.hunks)
    binary = section.is_binary

    if rename_from and rename_to:
        return FileChange(rename_to, RENAMED, rename_from, binary, hunks)
    if copy_from and copy_to:
        return FileChange(copy_to, ADDED, copy_from, binary, hunks)
    if section.deleted_file or (section.plus == _DEV_NULL and old):
        path = old or header_old
        if path is None:
            raise DiffParseError("deleted file without a path")
        return FileChange(path, DELETED, None, binary, hunks)
    path = new or header_new or old or header_old
    if path is None:
        raise DiffParseError("file section without a path")
    if section.new_file or (section.minus == _DEV_NULL and new):
        return FileChange(path, ADDED, None, binary, hunks)
    return FileChange(path, MODIFIED, None, binary, hunks)
