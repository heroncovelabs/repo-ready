"""Parse Git-style unified diffs into per-file changes with exact hunk ranges.

The parser understands ``diff --git`` sections (including ``new file mode``,
``deleted file mode``, ``rename from``/``rename to``, ``similarity index`` and
binary markers) as well as plain ``---``/``+++`` unified diffs.  Every file is
reported as ``added``, ``modified``, ``deleted`` or ``renamed`` together with
its hunks, and every hunk records the exact old/new ranges plus the line
numbers that were removed from the old file and added to the new file.

All paths are validated fail-closed: absolute paths and paths containing
``..`` segments raise :class:`PathTraversalError` instead of being skipped.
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
_SIMILARITY_RE = re.compile(r"^similarity index (?P<value>\d+)%$")
_DRIVE_RE = re.compile(r"^[A-Za-z]:")


class DiffParseError(ValueError):
    """Raised when the diff text is structurally malformed."""


class PathTraversalError(ValueError):
    """Raised when a diff path is absolute or escapes the repository root."""


@dataclass(frozen=True)
class Hunk:
    """One ``@@`` hunk with its exact old/new line ranges."""

    old_start: int
    old_count: int
    new_start: int
    new_count: int
    removed_lines: tuple[int, ...] = ()
    added_lines: tuple[int, ...] = ()

    @property
    def old_range(self) -> tuple[int, int]:
        """Inclusive ``(first, last)`` old-file lines; empty ranges give last < first."""
        return (self.old_start, self.old_start + self.old_count - 1)

    @property
    def new_range(self) -> tuple[int, int]:
        """Inclusive ``(first, last)`` new-file lines; empty ranges give last < first."""
        return (self.new_start, self.new_start + self.new_count - 1)


@dataclass(frozen=True)
class FileChange:
    """A single file touched by the diff.

    ``path`` is the post-image path, or the removed path for deletions.
    ``old_path`` is the pre-image path, or ``None`` for added files.
    """

    status: str
    path: str
    old_path: str | None
    hunks: tuple[Hunk, ...] = ()
    is_binary: bool = False
    similarity: int | None = None

    @property
    def paths(self) -> tuple[str, ...]:
        """Every repository path this change touches, sorted and unique."""
        return tuple(sorted({p for p in (self.path, self.old_path) if p}))


def validate_repo_path(path: str) -> str:
    """Return ``path`` as a normalized repository-relative POSIX path.

    Raises :class:`PathTraversalError` for empty, absolute or ``..`` paths.
    """
    if not path or "\x00" in path:
        raise PathTraversalError(f"invalid diff path: {path!r}")
    if path.startswith(("/", "\\")) or _DRIVE_RE.match(path):
        raise PathTraversalError(f"absolute diff path rejected: {path!r}")
    segments = re.split(r"[\\/]", path)
    if ".." in segments:
        raise PathTraversalError(f"path traversal rejected: {path!r}")
    kept = [segment for segment in segments if segment not in ("", ".")]
    if not kept:
        raise PathTraversalError(f"invalid diff path: {path!r}")
    return "/".join(kept)


def _unquote(raw: str) -> str:
    if len(raw) >= 2 and raw[0] == raw[-1] == '"':
        return raw[1:-1].replace('\\"', '"').replace("\\\\", "\\")
    return raw


def _header_path(raw: str, prefix: str) -> str | None:
    """Path from a ``---``/``+++`` line value; ``None`` means ``/dev/null``."""
    value = _unquote(raw.split("\t", 1)[0].rstrip())
    if value == _DEV_NULL:
        return None
    if value.startswith(prefix):
        value = value[len(prefix):]
    return validate_repo_path(value)


def _git_header_paths(rest: str) -> tuple[str | None, str | None]:
    """Best-effort ``a/<old> b/<new>`` split of a ``diff --git`` line."""
    if rest.startswith('"') or rest.endswith('"'):
        parts = re.findall(r'"(?:[^"\\]|\\.)*"|\S+', rest)
        if len(parts) == 2:
            old, new = (_unquote(part) for part in parts)
            return old.removeprefix("a/"), new.removeprefix("b/")
        return None, None
    if not rest.startswith("a/"):
        return None, None
    half = (len(rest) - 1) // 2
    if len(rest) % 2 == 1 and rest[half] == " " and rest[2:half] == rest[half + 3:]:
        return rest[2:half], rest[half + 3:]
    split = rest.find(" b/")
    if split == -1:
        return None, None
    return rest[2:split], rest[split + 3:]


@dataclass
class _Section:
    header_old: str | None = None
    header_new: str | None = None
    minus: str | None = None
    plus: str | None = None
    saw_minus: bool = False
    saw_plus: bool = False
    rename_from: str | None = None
    rename_to: str | None = None
    new_file: bool = False
    deleted_file: bool = False
    is_binary: bool = False
    similarity: int | None = None
    hunks: list[Hunk] = field(default_factory=list)

    def build(self) -> FileChange:
        old = self.minus if self.saw_minus else self.header_old
        new = self.plus if self.saw_plus else self.header_new
        if self.rename_from is not None:
            old = self.rename_from
        if self.rename_to is not None:
            new = self.rename_to
        deleted = self.deleted_file or (self.saw_plus and self.plus is None)
        added = self.new_file or (self.saw_minus and self.minus is None)
        if deleted and added:
            raise DiffParseError("file section is both added and deleted")
        if deleted:
            if old is None:
                raise DiffParseError("deleted file without a path")
            return self._change(DELETED, old, old)
        if added:
            if new is None:
                raise DiffParseError("added file without a path")
            return self._change(ADDED, new, None)
        if old is None or new is None:
            raise DiffParseError("file section without a path")
        status = RENAMED if old != new else MODIFIED
        return self._change(status, new, old)

    def _change(self, status: str, path: str, old_path: str | None) -> FileChange:
        return FileChange(
            status=status,
            path=validate_repo_path(path),
            old_path=None if old_path is None else validate_repo_path(old_path),
            hunks=tuple(self.hunks),
            is_binary=self.is_binary,
            similarity=self.similarity,
        )


def _parse_hunk(lines: list[str], start: int) -> tuple[Hunk, int]:
    """Parse the hunk whose ``@@`` header is at ``start``; return it and the next index."""
    match = _HUNK_RE.match(lines[start])
    if match is None:
        raise DiffParseError(f"malformed hunk header at line {start + 1}")
    old_start = int(match["old_start"])
    old_count = int(match["old_count"] or 1)
    new_start = int(match["new_start"])
    new_count = int(match["new_count"] or 1)
    old_left, new_left = old_count, new_count
    old_line, new_line = old_start, new_start
    removed: list[int] = []
    added: list[int] = []
    index = start + 1
    while old_left or new_left:
        if index >= len(lines):
            raise DiffParseError(f"truncated hunk starting at line {start + 1}")
        line = lines[index]
        marker = line[:1]
        if marker == "\\":
            pass
        elif marker in (" ", "") and old_left and new_left:
            old_left, new_left = old_left - 1, new_left - 1
            old_line, new_line = old_line + 1, new_line + 1
        elif marker == "-" and old_left:
            removed.append(old_line)
            old_left, old_line = old_left - 1, old_line + 1
        elif marker == "+" and new_left:
            added.append(new_line)
            new_left, new_line = new_left - 1, new_line + 1
        else:
            raise DiffParseError(f"unexpected hunk line {index + 1}: {line!r}")
        index += 1
    while index < len(lines) and lines[index].startswith("\\"):
        index += 1
    hunk = Hunk(old_start, old_count, new_start, new_count, tuple(removed), tuple(added))
    return hunk, index


def parse_unified_diff(text: str) -> tuple[FileChange, ...]:
    """Parse ``text`` into one :class:`FileChange` per file section, in diff order."""
    lines = text.splitlines()
    changes: list[FileChange] = []
    section: _Section | None = None
    index = 0
    while index < len(lines):
        line = lines[index]
        if line.startswith(_DIFF_GIT_PREFIX):
            if section is not None:
                changes.append(section.build())
            section = _Section()
            header_old, header_new = _git_header_paths(line[len(_DIFF_GIT_PREFIX):])
            if header_old is not None and header_new is not None:
                section.header_old = validate_repo_path(header_old)
                section.header_new = validate_repo_path(header_new)
        elif line.startswith("--- ") and index + 1 < len(lines) and lines[index + 1].startswith("+++ "):
            if section is None or section.saw_minus or section.hunks:
                if section is not None:
                    changes.append(section.build())
                section = _Section()
            section.minus = _header_path(line[4:], "a/")
            section.plus = _header_path(lines[index + 1][4:], "b/")
            section.saw_minus = section.saw_plus = True
            index += 1
        elif section is None:
            pass
        elif line.startswith("@@"):
            hunk, index = _parse_hunk(lines, index)
            section.hunks.append(hunk)
            continue
        elif line.startswith("new file mode"):
            section.new_file = True
        elif line.startswith("deleted file mode"):
            section.deleted_file = True
        elif line.startswith("rename from "):
            section.rename_from = validate_repo_path(_unquote(line[len("rename from "):]))
        elif line.startswith("rename to "):
            section.rename_to = validate_repo_path(_unquote(line[len("rename to "):]))
        elif line.startswith("Binary files ") or line == "GIT binary patch":
            section.is_binary = True
        elif match := _SIMILARITY_RE.match(line):
            section.similarity = int(match["value"])
        index += 1
    if section is not None:
        changes.append(section.build())
    return tuple(changes)
