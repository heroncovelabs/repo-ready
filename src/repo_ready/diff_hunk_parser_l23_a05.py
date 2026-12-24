"""Unified-diff parser that extracts per-file changes with exact line ranges.

The parser accepts the unified-diff dialect emitted by ``git diff`` (``diff
--git`` headers, ``new file``/``deleted file`` modes, ``rename from``/``rename
to`` metadata, ``Binary files ... differ`` and ``GIT binary patch`` markers) as
well as plain ``---``/``+++`` unified diffs.  Hunk bodies are consumed by their
declared line counts, so content lines that happen to start with ``---`` or
``+++`` are never mistaken for file headers.

Every path is validated before it is returned: absolute paths and paths with
``..`` segments raise :class:`PathTraversalError` and abort the whole parse
(fail-closed), so callers never see a partially trusted result.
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
    """Raised when a diff names an absolute path or a path escaping the repo."""


@dataclass(frozen=True)
class Hunk:
    """One ``@@`` hunk with its header ranges and the exact changed lines."""

    old_start: int
    old_count: int
    new_start: int
    new_count: int
    removed_lines: tuple[int, ...] = ()
    added_lines: tuple[int, ...] = ()

    @property
    def old_range(self) -> tuple[int, int] | None:
        """Inclusive ``(first, last)`` old-side line range, or None if empty."""
        if self.old_count == 0:
            return None
        return (self.old_start, self.old_start + self.old_count - 1)

    @property
    def new_range(self) -> tuple[int, int] | None:
        """Inclusive ``(first, last)`` new-side line range, or None if empty."""
        if self.new_count == 0:
            return None
        return (self.new_start, self.new_start + self.new_count - 1)


@dataclass(frozen=True)
class FileChange:
    """All changes the diff makes to a single file."""

    status: str
    path: str
    old_path: str | None = None
    is_binary: bool = False
    hunks: tuple[Hunk, ...] = ()

    @property
    def paths(self) -> tuple[str, ...]:
        """Every repository path touched by this change (both rename sides)."""
        if self.old_path is not None and self.old_path != self.path:
            return (self.old_path, self.path)
        return (self.path,)


@dataclass
class _Section:
    header_old: str | None = None
    header_new: str | None = None
    old: str | None = None
    new: str | None = None
    rename_from: str | None = None
    rename_to: str | None = None
    new_file: bool = False
    deleted_file: bool = False
    is_binary: bool = False
    hunks: list[Hunk] = field(default_factory=list)


def validate_repo_path(path: str) -> str:
    """Return ``path`` if it is a safe repository-relative POSIX path.

    Raises :class:`PathTraversalError` for empty, absolute (POSIX, UNC or
    drive-letter) paths and for any ``..`` segment.
    """
    if not path:
        raise PathTraversalError("empty path in diff")
    if path.startswith(("/", "\\")) or _DRIVE_RE.match(path):
        raise PathTraversalError(f"absolute path in diff: {path!r}")
    if any(segment == ".." for segment in re.split(r"[/\\]", path)):
        raise PathTraversalError(f"path traversal in diff: {path!r}")
    return path


def _unquote(raw: str) -> str:
    """Decode a C-style quoted Git path; unquoted paths are returned as-is."""
    if len(raw) >= 2 and raw[0] == raw[-1] == '"':
        decoded = raw[1:-1].encode("latin-1", "backslashreplace")
        return decoded.decode("unicode_escape").encode("latin-1").decode("utf-8")
    return raw


def _strip_prefix(raw: str) -> str | None:
    """Turn a ``---``/``+++`` operand into a repo path (None for /dev/null)."""
    path = _unquote(raw.split("\t", 1)[0].rstrip())
    if path == _DEV_NULL:
        return None
    if path.startswith(("a/", "b/")):
        return path[2:]
    return path


def _split_git_header(rest: str) -> tuple[str | None, str | None]:
    """Best-effort split of ``a/<old> b/<new>`` from a ``diff --git`` line."""
    if rest.startswith('"'):
        match = re.match(r'^("(?:[^"\\]|\\.)*") (.+)$', rest)
        if match:
            return _strip_prefix(match.group(1)), _strip_prefix(match.group(2))
        return None, None
    # Identical old/new names (the common case) split exactly in the middle,
    # which stays correct even when the name itself contains " b/".
    half = (len(rest) - 1) // 2
    if len(rest) % 2 == 1 and rest[half] == " " and rest[2:half] == rest[half + 3 :]:
        return _strip_prefix(rest[:half]), _strip_prefix(rest[half + 1 :])
    old, sep, new = rest.partition(" b/")
    if not sep:
        return None, None
    return _strip_prefix(old), new


def _parse_hunk(lines: list[str], index: int) -> tuple[Hunk, int]:
    """Parse the hunk whose header is at ``lines[index]``."""
    match = _HUNK_RE.match(lines[index])
    if match is None:
        raise DiffParseError(f"malformed hunk header: {lines[index]!r}")
    old_start = int(match["old_start"])
    new_start = int(match["new_start"])
    old_count = int(match["old_count"]) if match["old_count"] is not None else 1
    new_count = int(match["new_count"]) if match["new_count"] is not None else 1
    old_left, new_left = old_count, new_count
    old_line, new_line = old_start, new_start
    removed: list[int] = []
    added: list[int] = []
    index += 1
    while index < len(lines) and (old_left > 0 or new_left > 0):
        line = lines[index]
        marker = line[:1]
        if marker == "\\":
            pass  # "\ No newline at end of file"
        elif marker == "-" and old_left > 0:
            removed.append(old_line)
            old_line += 1
            old_left -= 1
        elif marker == "+" and new_left > 0:
            added.append(new_line)
            new_line += 1
            new_left -= 1
        elif marker in (" ", "") and old_left > 0 and new_left > 0:
            old_line += 1
            new_line += 1
            old_left -= 1
            new_left -= 1
        else:
            raise DiffParseError(f"unexpected line in hunk: {line!r}")
        index += 1
    if old_left or new_left:
        raise DiffParseError("hunk body is shorter than its header declares")
    while index < len(lines) and lines[index].startswith("\\"):
        index += 1
    hunk = Hunk(old_start, old_count, new_start, new_count, tuple(removed), tuple(added))
    return hunk, index


def _finish(section: _Section) -> FileChange:
    # Fail closed: every name the section mentions must be safe, used or not.
    for path in (
        section.header_old,
        section.header_new,
        section.old,
        section.new,
        section.rename_from,
        section.rename_to,
    ):
        if path is not None:
            validate_repo_path(path)

    old = section.rename_from or section.old
    new = section.rename_to or section.new
    if old is None and new is None:
        # Mode-only or empty-file sections carry names only in the git header.
        old, new = section.header_old, section.header_new
    if section.deleted_file:
        new = None
    if section.new_file:
        old = None
    if old is None and new is None:
        raise DiffParseError("diff section names no file")

    if new is None:
        status, path, old_path = DELETED, old, None
    elif old is None:
        status, path, old_path = ADDED, new, None
    elif old != new:
        status, path, old_path = RENAMED, new, old
    else:
        status, path, old_path = MODIFIED, new, None
    return FileChange(
        status=status,
        path=path,
        old_path=old_path,
        is_binary=section.is_binary,
        hunks=tuple(section.hunks),
    )


def parse_unified_diff(text: str) -> tuple[FileChange, ...]:
    """Parse ``text`` into one :class:`FileChange` per file, in diff order.

    Raises :class:`PathTraversalError` if any path is unsafe and
    :class:`DiffParseError` for malformed hunks.
    """
    lines = text.splitlines()
    changes: list[FileChange] = []
    section: _Section | None = None
    index = 0
    while index < len(lines):
        line = lines[index]
        if line.startswith(_DIFF_GIT_PREFIX):
            if section is not None:
                changes.append(_finish(section))
            section = _Section()
            section.header_old, section.header_new = _split_git_header(
                line[len(_DIFF_GIT_PREFIX) :]
            )
        elif line.startswith("--- ") and lines[index + 1 : index + 2] and lines[
            index + 1
        ].startswith("+++ "):
            if section is None or section.hunks:
                if section is not None:
                    changes.append(_finish(section))
                section = _Section()
            section.old = _strip_prefix(line[4:])
            section.new = _strip_prefix(lines[index + 1][4:])
            if section.old is None:
                section.new_file = True
            if section.new is None:
                section.deleted_file = True
            index += 1
        elif section is None:
            pass  # preamble such as a commit message
        elif line.startswith("@@"):
            hunk, index = _parse_hunk(lines, index)
            section.hunks.append(hunk)
            continue
        elif line.startswith("new file mode"):
            section.new_file = True
        elif line.startswith("deleted file mode"):
            section.deleted_file = True
        elif line.startswith("rename from "):
            section.rename_from = _unquote(line[len("rename from ") :])
        elif line.startswith("rename to "):
            section.rename_to = _unquote(line[len("rename to ") :])
        elif line == "GIT binary patch":
            section.is_binary = True
        else:
            binary = _BINARY_RE.match(line)
            if binary:
                section.is_binary = True
                section.old = _strip_prefix(binary["old"])
                section.new = _strip_prefix(binary["new"])
                if section.old is None:
                    section.new_file = True
                if section.new is None:
                    section.deleted_file = True
        index += 1
    if section is not None:
        changes.append(_finish(section))
    return tuple(changes)
