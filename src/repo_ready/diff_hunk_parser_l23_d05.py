"""Parse Git-style unified diffs into per-file changes with exact line ranges.

Each file section becomes a :class:`FileChange` whose ``status`` is one of
``added``, ``modified``, ``deleted`` or ``renamed``.  Text changes carry their
hunks, and every hunk records the exact old/new line numbers it removes and
adds.  Binary sections (``Binary files ... differ`` or ``GIT binary patch``)
are reported with ``is_binary`` set and no hunks.

Every path is validated fail-closed: absolute paths and paths containing a
``..`` segment raise :class:`PathTraversalError` instead of being skipped.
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
_BINARY_RE = re.compile(r"^Binary files (?P<old>.+) and (?P<new>.+) differ$")
_DRIVE_RE = re.compile(r"^[A-Za-z]:")


class DiffParseError(ValueError):
    """Raised when the diff text is structurally malformed."""


class PathTraversalError(ValueError):
    """Raised when a diff path is absolute or escapes the repository."""


def validate_repo_path(path: str) -> str:
    """Return ``path`` if it is a safe repository-relative path, else raise."""
    if not path or "\x00" in path:
        raise PathTraversalError(f"invalid path: {path!r}")
    if path.startswith(("/", "\\")) or _DRIVE_RE.match(path):
        raise PathTraversalError(f"absolute path not allowed: {path!r}")
    if ".." in re.split(r"[/\\]", path):
        raise PathTraversalError(f"path traversal not allowed: {path!r}")
    return path


@dataclass(frozen=True)
class Hunk:
    """One ``@@`` hunk with its header counts and exact changed lines."""

    old_start: int
    old_count: int
    new_start: int
    new_count: int
    removed_lines: tuple[int, ...] = ()
    added_lines: tuple[int, ...] = ()

    @property
    def old_range(self) -> tuple[int, int] | None:
        """Inclusive ``(first, last)`` old-side lines, or ``None`` if empty."""
        return _span(self.old_start, self.old_count)

    @property
    def new_range(self) -> tuple[int, int] | None:
        """Inclusive ``(first, last)`` new-side lines, or ``None`` if empty."""
        return _span(self.new_start, self.new_count)


@dataclass(frozen=True)
class FileChange:
    """One file's change; ``old_path``/``new_path`` are ``None`` when absent."""

    status: str
    old_path: str | None
    new_path: str | None
    hunks: tuple[Hunk, ...] = ()
    is_binary: bool = False

    def __post_init__(self) -> None:
        if self.status not in (ADDED, MODIFIED, DELETED, RENAMED):
            raise ValueError(f"unknown status: {self.status!r}")
        for path in self.paths:
            validate_repo_path(path)

    @property
    def path(self) -> str:
        """The current path of the file (the old path for deletions)."""
        return self.new_path or self.old_path or ""

    @property
    def paths(self) -> tuple[str, ...]:
        """Every distinct path touched by this change, old side first."""
        return tuple(dict.fromkeys(p for p in (self.old_path, self.new_path) if p))


@dataclass
class _Section:
    old_path: str | None = None
    new_path: str | None = None
    new_file: bool = False
    deleted_file: bool = False
    renamed: bool = False
    is_binary: bool = False
    hunks: list[Hunk] = field(default_factory=list)


def parse_unified_diff(diff_text: str) -> tuple[FileChange, ...]:
    """Parse ``diff_text`` into file changes in diff order."""
    if not isinstance(diff_text, str):
        raise TypeError("diff_text must be a string")

    sections: list[_Section] = []
    current: _Section | None = None
    lines = diff_text.splitlines()
    index = 0
    while index < len(lines):
        line = lines[index]
        index += 1
        if line.startswith(_DIFF_GIT_PREFIX):
            current = _Section()
            current.old_path, current.new_path = _parse_diff_git(
                line[len(_DIFF_GIT_PREFIX) :]
            )
            sections.append(current)
        elif line.startswith("--- ") and _starts_plain_section(current, lines, index):
            current = _Section()
            sections.append(current)
            current.old_path = _header_path(line[4:], "a/")
        elif current is None:
            continue
        elif line.startswith("--- "):
            current.old_path = _header_path(line[4:], "a/")
        elif line.startswith("+++ "):
            current.new_path = _header_path(line[4:], "b/")
        elif line.startswith("new file mode"):
            current.new_file = True
        elif line.startswith("deleted file mode"):
            current.deleted_file = True
        elif line.startswith("rename from "):
            current.renamed = True
            current.old_path = line[len("rename from ") :]
        elif line.startswith("rename to "):
            current.renamed = True
            current.new_path = line[len("rename to ") :]
        elif line.startswith("copy to "):
            current.new_file = True
            current.new_path = line[len("copy to ") :]
        elif line.startswith("GIT binary patch"):
            current.is_binary = True
        elif binary := _BINARY_RE.match(line):
            current.is_binary = True
            current.old_path = _header_path(binary["old"], "a/")
            current.new_path = _header_path(binary["new"], "b/")
        elif line.startswith("@@"):
            hunk, index = _parse_hunk(line, lines, index)
            current.hunks.append(hunk)

    return tuple(_to_change(section) for section in sections)


def _starts_plain_section(
    current: _Section | None, lines: list[str], index: int
) -> bool:
    """True when a ``---`` line opens a new section without ``diff --git``."""
    if index >= len(lines) or not lines[index].startswith("+++ "):
        return False
    return current is None or bool(current.hunks) or current.is_binary


def _parse_diff_git(rest: str) -> tuple[str | None, str | None]:
    """Split ``a/<old> b/<new>``, preferring the symmetric split for spaces."""
    if len(rest) % 2 == 1:
        half = len(rest) // 2
        left, right = rest[:half], rest[half + 1 :]
        if left.startswith("a/") and right.startswith("b/") and left[2:] == right[2:]:
            return left[2:], right[2:]
    left, sep, right = rest.partition(" b/")
    if not sep or not left.startswith("a/"):
        raise DiffParseError(f"malformed diff --git header: {rest!r}")
    return left[2:], right


def _header_path(raw: str, prefix: str) -> str | None:
    """Return the path from a ``---``/``+++`` value, or ``None`` for /dev/null."""
    path = raw.split("\t", 1)[0]
    if path == _DEV_NULL:
        return None
    if path.startswith(prefix):
        return path[len(prefix) :]
    return path


def _parse_hunk(header: str, lines: list[str], index: int) -> tuple[Hunk, int]:
    """Consume one hunk body, recording exact removed and added line numbers."""
    match = _HUNK_RE.match(header)
    if match is None:
        raise DiffParseError(f"malformed hunk header: {header!r}")
    old_start = int(match["old_start"])
    new_start = int(match["new_start"])
    old_count = int(match["old_count"] or 1)
    new_count = int(match["new_count"] or 1)

    old_line, new_line = old_start, new_start
    old_left, new_left = old_count, new_count
    removed: list[int] = []
    added: list[int] = []
    while old_left > 0 or new_left > 0:
        if index >= len(lines):
            raise DiffParseError(f"truncated hunk: {header!r}")
        body = lines[index]
        index += 1
        if body.startswith("\\"):
            continue
        marker = body[:1]
        if marker == "-" and old_left > 0:
            removed.append(old_line)
            old_line, old_left = old_line + 1, old_left - 1
        elif marker == "+" and new_left > 0:
            added.append(new_line)
            new_line, new_left = new_line + 1, new_left - 1
        elif marker in (" ", "") and old_left > 0 and new_left > 0:
            old_line, old_left = old_line + 1, old_left - 1
            new_line, new_left = new_line + 1, new_left - 1
        else:
            raise DiffParseError(f"hunk body does not match header: {header!r}")
    while index < len(lines) and lines[index].startswith("\\"):
        index += 1
    hunk = Hunk(old_start, old_count, new_start, new_count, tuple(removed), tuple(added))
    return hunk, index


def _to_change(section: _Section) -> FileChange:
    old_path, new_path = section.old_path, section.new_path
    if section.deleted_file or (new_path is None and old_path is not None):
        status, new_path = DELETED, None
    elif section.new_file or (old_path is None and new_path is not None):
        status, old_path = ADDED, None
    elif section.renamed or old_path != new_path:
        status = RENAMED
    else:
        status = MODIFIED
    if old_path is None and new_path is None:
        raise DiffParseError("file section without any path")
    return FileChange(status, old_path, new_path, tuple(section.hunks), section.is_binary)


def _span(start: int, count: int) -> tuple[int, int] | None:
    return (start, start + count - 1) if count else None
