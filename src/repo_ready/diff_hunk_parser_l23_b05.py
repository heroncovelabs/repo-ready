"""Parse unified diffs into per-file changes with exact changed-line ranges.

The parser understands the subset of unified-diff syntax emitted by Git and
``diff -u``: ``diff --git`` headers, ``---``/``+++`` file headers,
``new file``/``deleted file``/``rename`` metadata, binary markers
(``Binary files ... differ`` and ``GIT binary patch``) and ``/dev/null``.

Every file path is validated: absolute paths and ``..`` segments raise
:class:`PathTraversalError` instead of being silently skipped, so callers fail
closed on hostile input.  Malformed or truncated hunks raise
:class:`DiffParseError`.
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
_HUNK_RE = re.compile(
    r"^@@ -(?P<old_start>\d+)(?:,(?P<old_count>\d+))? "
    r"\+(?P<new_start>\d+)(?:,(?P<new_count>\d+))? @@"
)
_DRIVE_RE = re.compile(r"^[A-Za-z]:")


class DiffParseError(ValueError):
    """Raised when the diff text is malformed or truncated."""


class PathTraversalError(ValueError):
    """Raised when a diff names an absolute path or one with ``..`` segments."""


@dataclass(frozen=True)
class LineRange:
    """An inclusive, 1-based range of line numbers."""

    start: int
    end: int

    @property
    def count(self) -> int:
        return self.end - self.start + 1


@dataclass(frozen=True)
class Hunk:
    """One ``@@`` hunk with its header ranges and exact changed lines."""

    old_start: int
    old_count: int
    new_start: int
    new_count: int
    added: tuple[LineRange, ...]
    removed: tuple[LineRange, ...]


@dataclass(frozen=True)
class FileChange:
    """One file's change; ``old_path`` is set for renames and deletions."""

    path: str
    status: str
    old_path: str | None = None
    binary: bool = False
    hunks: tuple[Hunk, ...] = ()

    @property
    def added_lines(self) -> tuple[LineRange, ...]:
        """Ranges of added lines, numbered in the new file."""
        return tuple(r for hunk in self.hunks for r in hunk.added)

    @property
    def removed_lines(self) -> tuple[LineRange, ...]:
        """Ranges of removed lines, numbered in the old file."""
        return tuple(r for hunk in self.hunks for r in hunk.removed)

    @property
    def paths(self) -> tuple[str, ...]:
        """Every repository path this change touches (old side first)."""
        if self.old_path is not None and self.old_path != self.path:
            return (self.old_path, self.path)
        return (self.path,)


def validate_repo_path(path: str) -> str:
    """Return ``path`` unchanged if it is a safe repository-relative path.

    Raises :class:`PathTraversalError` for empty, absolute (POSIX, UNC or
    drive-letter) paths and for any ``..`` segment.
    """
    if not path:
        raise PathTraversalError("empty path in diff")
    normalized = path.replace("\\", "/")
    if normalized.startswith("/") or _DRIVE_RE.match(normalized):
        raise PathTraversalError(f"absolute path in diff: {path!r}")
    if ".." in normalized.split("/"):
        raise PathTraversalError(f"path traversal in diff: {path!r}")
    return path


def _unquote(token: str) -> str:
    if len(token) >= 2 and token[0] == token[-1] == '"':
        body = token[1:-1]
        raw = body.encode("latin-1", "backslashreplace").decode("unicode_escape")
        return raw.encode("latin-1").decode("utf-8", "replace")
    return token


def _strip_prefix(token: str, prefix: str) -> str | None:
    """Convert a header token to a validated path, or ``None`` for /dev/null."""
    token = _unquote(token.split("\t", 1)[0].rstrip())
    if token == _DEV_NULL:
        return None
    if token.startswith(prefix):
        token = token[len(prefix):]
    return validate_repo_path(token)


def _split_git_header(rest: str) -> tuple[str, str] | None:
    """Split ``a/x b/y`` from a ``diff --git`` header line."""
    if rest.startswith('"'):
        match = re.match(r'^("(?:[^"\\]|\\.)*")\s+(.+)$', rest)
        if match:
            return match.group(1), match.group(2)
        return None
    # Unquoted names may contain spaces; prefer the split giving equal names.
    candidates = [m.start() for m in re.finditer(r" b/", rest)]
    for index in candidates:
        old, new = rest[:index], rest[index + 1:]
        if old[2:] == new[2:]:
            return old, new
    if candidates:
        index = candidates[-1]
        return rest[:index], rest[index + 1:]
    return None


def _collapse(lines: list[int]) -> tuple[LineRange, ...]:
    ranges: list[LineRange] = []
    for number in lines:
        if ranges and ranges[-1].end + 1 == number:
            ranges[-1] = LineRange(ranges[-1].start, number)
        else:
            ranges.append(LineRange(number, number))
    return tuple(ranges)


@dataclass
class _Section:
    old: str | None = None
    new: str | None = None
    has_old: bool = False
    has_new: bool = False
    rename_from: str | None = None
    rename_to: str | None = None
    new_file: bool = False
    deleted_file: bool = False
    binary: bool = False
    hunks: list[Hunk] = field(default_factory=list)

    def finish(self) -> FileChange:
        old = self.rename_from if self.rename_from is not None else self.old
        new = self.rename_to if self.rename_to is not None else self.new
        if self.new_file or (self.has_old and old is None):
            if new is None:
                raise DiffParseError("added file without a path")
            return FileChange(new, ADDED, binary=self.binary, hunks=tuple(self.hunks))
        if self.deleted_file or (self.has_new and new is None):
            if old is None:
                raise DiffParseError("deleted file without a path")
            return FileChange(
                old, DELETED, old_path=old, binary=self.binary, hunks=tuple(self.hunks)
            )
        if old is None or new is None:
            raise DiffParseError("file section without paths")
        status = RENAMED if old != new else MODIFIED
        return FileChange(
            new,
            status,
            old_path=old if status == RENAMED else None,
            binary=self.binary,
            hunks=tuple(self.hunks),
        )


def _parse_hunk(lines: list[str], index: int) -> tuple[Hunk, int]:
    """Parse the hunk whose header is ``lines[index]``; return it and the next index."""
    match = _HUNK_RE.match(lines[index])
    if match is None:
        raise DiffParseError(f"malformed hunk header: {lines[index]!r}")
    old_start = int(match.group("old_start"))
    new_start = int(match.group("new_start"))
    old_count = int(match.group("old_count") or 1)
    new_count = int(match.group("new_count") or 1)
    old_line, new_line = old_start, new_start
    old_left, new_left = old_count, new_count
    added: list[int] = []
    removed: list[int] = []
    index += 1
    while old_left > 0 or new_left > 0:
        if index >= len(lines):
            raise DiffParseError("truncated hunk at end of diff")
        line = lines[index]
        marker = line[:1]
        if marker == "+" and new_left > 0:
            added.append(new_line)
            new_line += 1
            new_left -= 1
        elif marker == "-" and old_left > 0:
            removed.append(old_line)
            old_line += 1
            old_left -= 1
        elif marker in (" ", "") and old_left > 0 and new_left > 0:
            old_line += 1
            new_line += 1
            old_left -= 1
            new_left -= 1
        elif marker != "\\":
            raise DiffParseError(f"unexpected line in hunk: {line!r}")
        index += 1
    while index < len(lines) and lines[index].startswith("\\"):
        index += 1
    hunk = Hunk(old_start, old_count, new_start, new_count, _collapse(added), _collapse(removed))
    return hunk, index


def parse_unified_diff(text: str) -> list[FileChange]:
    """Parse ``text`` into one :class:`FileChange` per file, in diff order."""
    lines = text.splitlines()
    changes: list[FileChange] = []
    section: _Section | None = None
    index = 0
    while index < len(lines):
        line = lines[index]
        if line.startswith(_DIFF_GIT_PREFIX):
            if section is not None:
                changes.append(section.finish())
            section = _Section()
            split = _split_git_header(line[len(_DIFF_GIT_PREFIX):])
            if split is not None:
                section.old = _strip_prefix(split[0], "a/")
                section.new = _strip_prefix(split[1], "b/")
        elif line.startswith("--- ") and index + 1 < len(lines) and lines[index + 1].startswith("+++ "):
            if section is None or section.hunks or section.has_old:
                if section is not None:
                    changes.append(section.finish())
                section = _Section()
            section.old = _strip_prefix(line[4:], "a/")
            section.new = _strip_prefix(lines[index + 1][4:], "b/")
            section.has_old = section.has_new = True
            index += 1
        elif line.startswith("@@"):
            if section is None:
                raise DiffParseError("hunk before any file header")
            hunk, index = _parse_hunk(lines, index)
            section.hunks.append(hunk)
            continue
        elif section is not None:
            if line.startswith("new file mode"):
                section.new_file = True
            elif line.startswith("deleted file mode"):
                section.deleted_file = True
            elif line.startswith("rename from "):
                section.rename_from = validate_repo_path(_unquote(line[len("rename from "):]))
            elif line.startswith("rename to "):
                section.rename_to = validate_repo_path(_unquote(line[len("rename to "):]))
            elif line.startswith("Binary files ") or line == "GIT binary patch":
                section.binary = True
        index += 1
    if section is not None:
        changes.append(section.finish())
    return changes
