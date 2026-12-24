"""Unified-diff parser producing per-file change records with exact hunk lines.

The parser understands the unified-diff syntax emitted by ``git diff``
(``diff --git`` sections with ``new file``/``deleted file``/``rename`` metadata
and ``Binary files ... differ`` markers) as well as plain ``---``/``+++``
unified diffs.  Each file becomes a :class:`FileChange` classified as
``added``, ``modified``, ``deleted`` or ``renamed``; text changes carry their
hunks with the exact old-side and new-side line numbers that were touched.

Parsing is fail-closed: a path that is absolute or contains a ``..`` segment
raises :class:`PathTraversalError`, and structurally broken input (bad hunk
headers, truncated hunk bodies) raises :class:`DiffParseError`.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

ADDED = "added"
MODIFIED = "modified"
DELETED = "deleted"
RENAMED = "renamed"

_DEV_NULL = "/dev/null"
_DIFF_GIT_RE = re.compile(r"^diff --git a/(?P<old>.+?) b/(?P<new>.+)$")
_HUNK_RE = re.compile(
    r"^@@ -(?P<old_start>\d+)(?:,(?P<old_count>\d+))? "
    r"\+(?P<new_start>\d+)(?:,(?P<new_count>\d+))? @@"
)
_DRIVE_RE = re.compile(r"^[A-Za-z]:")


class DiffParseError(ValueError):
    """Raised when diff text is structurally malformed."""


class PathTraversalError(ValueError):
    """Raised when a diff names a path outside the repository root."""


def validate_repo_path(path: str) -> str:
    """Return ``path`` if it is a safe repository-relative POSIX path.

    Absolute paths (POSIX, UNC or drive-letter), backslash separators hiding
    ``..`` segments, and any ``..`` segment raise :class:`PathTraversalError`.
    """
    if not path or "\x00" in path:
        raise PathTraversalError(f"invalid path: {path!r}")
    normalized = path.replace("\\", "/")
    if normalized.startswith("/") or _DRIVE_RE.match(normalized):
        raise PathTraversalError(f"absolute path rejected: {path!r}")
    if ".." in normalized.split("/"):
        raise PathTraversalError(f"path traversal rejected: {path!r}")
    return path


@dataclass(frozen=True)
class Hunk:
    """One ``@@`` hunk with the exact line numbers it removed and added."""

    old_start: int
    old_count: int
    new_start: int
    new_count: int
    removed_lines: tuple[int, ...] = ()
    added_lines: tuple[int, ...] = ()

    @property
    def old_range(self) -> tuple[int, int]:
        """Inclusive ``(first, last)`` old-side lines; empty hunks end before start."""
        return (self.old_start, self.old_start + self.old_count - 1)

    @property
    def new_range(self) -> tuple[int, int]:
        """Inclusive ``(first, last)`` new-side lines; empty hunks end before start."""
        return (self.new_start, self.new_start + self.new_count - 1)


@dataclass(frozen=True)
class FileChange:
    """A single file touched by the diff.

    ``path`` is the post-change path (the old path for deletions) and
    ``old_path`` is the pre-change path (``None`` for additions).
    """

    status: str
    path: str
    old_path: str | None
    hunks: tuple[Hunk, ...] = ()
    is_binary: bool = False

    @property
    def paths(self) -> tuple[str, ...]:
        """Every repository path affected by this change, sorted and unique."""
        return tuple(sorted({p for p in (self.path, self.old_path) if p}))


@dataclass
class _Section:
    git_old: str | None = None
    git_new: str | None = None
    minus: str | None = None
    plus: str | None = None
    minus_seen: bool = False
    plus_seen: bool = False
    rename_from: str | None = None
    rename_to: str | None = None
    new_file: bool = False
    deleted_file: bool = False
    is_binary: bool = False
    hunks: list[Hunk] = field(default_factory=list)


def _header_path(raw: str, prefix: str) -> str | None:
    """Decode a ``---``/``+++`` header path, dropping timestamps and prefixes."""
    value = raw.split("\t", 1)[0].rstrip()
    if len(value) >= 2 and value[0] == value[-1] == '"':
        value = value[1:-1]
    if value == _DEV_NULL:
        return None
    if value.startswith(prefix):
        value = value[len(prefix):]
    return value


def _finish(section: _Section) -> FileChange:
    old = section.rename_from or (section.minus if section.minus_seen else section.git_old)
    new = section.rename_to or (section.plus if section.plus_seen else section.git_new)
    if section.new_file or (section.minus_seen and section.minus is None):
        status, path, old_path = ADDED, new, None
    elif section.deleted_file or (section.plus_seen and section.plus is None):
        status, path, old_path = DELETED, old, old
    elif section.rename_from or section.rename_to or (old and new and old != new):
        status, path, old_path = RENAMED, new, old
    else:
        status, path, old_path = MODIFIED, new, old
    if not path:
        raise DiffParseError("diff section has no resolvable file path")
    validate_repo_path(path)
    if old_path:
        validate_repo_path(old_path)
    return FileChange(
        status=status,
        path=path,
        old_path=old_path,
        hunks=tuple(section.hunks),
        is_binary=section.is_binary,
    )


def _read_hunk(header: str, lines: list[str], index: int) -> tuple[Hunk, int]:
    """Parse the hunk whose header is ``header``; body starts at ``lines[index]``."""
    match = _HUNK_RE.match(header)
    if not match:
        raise DiffParseError(f"malformed hunk header: {header!r}")
    old_start = int(match["old_start"])
    new_start = int(match["new_start"])
    old_count = int(match["old_count"]) if match["old_count"] is not None else 1
    new_count = int(match["new_count"]) if match["new_count"] is not None else 1
    old_line, new_line = old_start, new_start
    old_left, new_left = old_count, new_count
    removed: list[int] = []
    added: list[int] = []
    while old_left or new_left:
        if index >= len(lines):
            raise DiffParseError(f"truncated hunk: {header!r}")
        line = lines[index]
        index += 1
        if line.startswith("\\"):
            continue
        marker = line[:1]
        if marker == "-" and old_left:
            removed.append(old_line)
            old_line += 1
            old_left -= 1
        elif marker == "+" and new_left:
            added.append(new_line)
            new_line += 1
            new_left -= 1
        elif marker in (" ", "") and old_left and new_left:
            old_line += 1
            new_line += 1
            old_left -= 1
            new_left -= 1
        else:
            raise DiffParseError(f"unexpected line in hunk {header!r}: {line!r}")
    while index < len(lines) and lines[index].startswith("\\"):
        index += 1
    hunk = Hunk(old_start, old_count, new_start, new_count, tuple(removed), tuple(added))
    return hunk, index


def parse_unified_diff(text: str) -> tuple[FileChange, ...]:
    """Parse ``text`` into file changes in diff order."""
    lines = text.splitlines()
    changes: list[FileChange] = []
    section: _Section | None = None
    index = 0
    while index < len(lines):
        line = lines[index]
        index += 1
        if line.startswith("diff --git "):
            if section is not None:
                changes.append(_finish(section))
            match = _DIFF_GIT_RE.match(line)
            if not match:
                raise DiffParseError(f"malformed diff header: {line!r}")
            section = _Section(git_old=match["old"], git_new=match["new"])
        elif line.startswith("--- ") and (section is None or section.hunks or section.minus_seen):
            if section is not None:
                changes.append(_finish(section))
            section = _Section(minus=_header_path(line[4:], "a/"), minus_seen=True)
        elif section is None:
            continue
        elif line.startswith("--- "):
            section.minus, section.minus_seen = _header_path(line[4:], "a/"), True
        elif line.startswith("+++ "):
            section.plus, section.plus_seen = _header_path(line[4:], "b/"), True
        elif line.startswith("@@"):
            hunk, index = _read_hunk(line, lines, index)
            section.hunks.append(hunk)
        elif line.startswith("new file mode"):
            section.new_file = True
        elif line.startswith("deleted file mode"):
            section.deleted_file = True
        elif line.startswith("rename from "):
            section.rename_from = line[len("rename from "):]
        elif line.startswith("rename to "):
            section.rename_to = line[len("rename to "):]
        elif line.startswith("Binary files ") or line == "GIT binary patch":
            section.is_binary = True
            if line.startswith("Binary files /dev/null "):
                section.new_file = True
            elif line.endswith(" /dev/null differ"):
                section.deleted_file = True
    if section is not None:
        changes.append(_finish(section))
    return tuple(changes)
