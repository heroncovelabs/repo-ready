"""Unified-diff parser that extracts per-file changes with exact line ranges.

The parser understands the subset of unified-diff syntax emitted by Git:
``diff --git`` headers, ``new file``/``deleted file`` modes, ``rename``/``copy``
metadata, ``---``/``+++`` file headers (including ``/dev/null`` and C-style
quoted paths), ``@@`` hunks with ``\\ No newline at end of file`` markers, and
binary markers (``Binary files ... differ`` / ``GIT binary patch``).  Plain
unified diffs without a ``diff --git`` line are accepted as well.

Every path is validated fail-closed: absolute paths, drive-letter paths and
paths containing ``..`` segments raise :class:`PathTraversalError`.
Structurally broken input (bad hunk headers, truncated hunks) raises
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
_ESCAPES = {"a": "\a", "b": "\b", "t": "\t", "n": "\n", "v": "\v", "f": "\f", "r": "\r", "\\": "\\", '"': '"'}


class DiffParseError(ValueError):
    """Raised when the diff text is structurally malformed."""


class PathTraversalError(ValueError):
    """Raised when a diff path is absolute or escapes the repository root."""


def validate_repo_path(path: str) -> str:
    """Return ``path`` if it is a safe repository-relative POSIX path.

    Raises :class:`PathTraversalError` for empty, absolute, drive-letter or
    backslash-separated paths and for any path containing a ``..`` segment.
    """
    if not path or "\x00" in path:
        raise PathTraversalError(f"invalid empty or NUL-containing path: {path!r}")
    if path.startswith("/") or "\\" in path or _DRIVE_RE.match(path):
        raise PathTraversalError(f"absolute or non-POSIX path rejected: {path!r}")
    if any(segment == ".." for segment in path.split("/")):
        raise PathTraversalError(f"path traversal rejected: {path!r}")
    return path


def collapse_ranges(lines: tuple[int, ...]) -> tuple[tuple[int, int], ...]:
    """Collapse sorted line numbers into inclusive ``(start, end)`` ranges."""
    ranges: list[tuple[int, int]] = []
    for line in lines:
        if ranges and ranges[-1][1] + 1 == line:
            ranges[-1] = (ranges[-1][0], line)
        else:
            ranges.append((line, line))
    return tuple(ranges)


@dataclass(frozen=True)
class Hunk:
    """One ``@@`` hunk with the exact line numbers it adds and removes."""

    old_start: int
    old_count: int
    new_start: int
    new_count: int
    added_lines: tuple[int, ...]
    removed_lines: tuple[int, ...]

    @property
    def old_range(self) -> tuple[int, int] | None:
        """Inclusive old-side line span, or ``None`` for an empty side."""
        if self.old_count == 0:
            return None
        return (self.old_start, self.old_start + self.old_count - 1)

    @property
    def new_range(self) -> tuple[int, int] | None:
        """Inclusive new-side line span, or ``None`` for an empty side."""
        if self.new_count == 0:
            return None
        return (self.new_start, self.new_start + self.new_count - 1)


@dataclass(frozen=True)
class FileChange:
    """All changes to one file.

    ``path`` is the new-side path, or the old path for deletions.
    ``old_path`` is set for renames and copies.
    """

    path: str
    status: str
    old_path: str | None = None
    is_binary: bool = False
    hunks: tuple[Hunk, ...] = ()

    @property
    def paths(self) -> tuple[str, ...]:
        """Every repository path touched by this change (old and new sides)."""
        if self.old_path and self.old_path != self.path:
            return (self.old_path, self.path)
        return (self.path,)

    @property
    def added_ranges(self) -> tuple[tuple[int, int], ...]:
        lines = tuple(line for hunk in self.hunks for line in hunk.added_lines)
        return collapse_ranges(lines)

    @property
    def removed_ranges(self) -> tuple[tuple[int, int], ...]:
        lines = tuple(line for hunk in self.hunks for line in hunk.removed_lines)
        return collapse_ranges(lines)


@dataclass
class _Section:
    git_old: str | None = None
    git_new: str | None = None
    minus: str | None = None
    plus: str | None = None
    new_file: bool = False
    deleted_file: bool = False
    rename_from: str | None = None
    rename_to: str | None = None
    copy_from: str | None = None
    copy_to: str | None = None
    is_binary: bool = False
    saw_minus: bool = False
    hunks: list[Hunk] = field(default_factory=list)

    def build(self) -> FileChange:
        # Explicit ---/+++ headers win over ``diff --git`` operands because
        # they encode /dev/null (as ``None``) for added and deleted files.
        old = self.rename_from or self.copy_from or (self.minus if self.saw_minus else self.git_old)
        new = self.rename_to or self.copy_to or (self.plus if self.saw_minus else self.git_new)
        if old is None and new is None:
            raise DiffParseError("diff section without a file path")
        if self.deleted_file or new is None:
            status, path, old_path = DELETED, old, None
        elif self.new_file or old is None:
            status, path, old_path = ADDED, new, None
        elif self.copy_to is not None:
            status, path, old_path = ADDED, new, old
        elif old != new:
            status, path, old_path = RENAMED, new, old
        else:
            status, path, old_path = MODIFIED, new, None
        return FileChange(
            path=validate_repo_path(path),
            status=status,
            old_path=validate_repo_path(old_path) if old_path else None,
            is_binary=self.is_binary,
            hunks=tuple(self.hunks),
        )


def _unquote(text: str) -> tuple[str, str]:
    """Parse a C-style quoted string at the start of ``text``.

    Returns the decoded value and the unconsumed remainder.
    """
    out = bytearray()
    i = 1
    while i < len(text):
        char = text[i]
        if char == '"':
            return out.decode("utf-8", errors="surrogateescape"), text[i + 1 :]
        if char == "\\" and i + 1 < len(text):
            nxt = text[i + 1]
            if nxt in "01234567":
                out.append(int(text[i + 1 : i + 4], 8))
                i += 4
                continue
            if nxt in _ESCAPES:
                out.extend(_ESCAPES[nxt].encode())
                i += 2
                continue
            raise DiffParseError(f"invalid escape in quoted path: {text!r}")
        out.extend(char.encode("utf-8", errors="surrogateescape"))
        i += 1
    raise DiffParseError(f"unterminated quoted path: {text!r}")


def _strip_prefix(path: str, prefix: str) -> str:
    return path[len(prefix) :] if path.startswith(prefix) else path


def _header_path(raw: str, prefix: str) -> str | None:
    """Decode a ``---``/``+++``/``rename`` path; ``None`` means ``/dev/null``."""
    if raw.startswith('"'):
        raw = _unquote(raw)[0]
    else:
        raw = raw.split("\t", 1)[0]  # drop optional timestamp
    if raw == _DEV_NULL:
        return None
    return _strip_prefix(raw, prefix)


def _parse_git_header(rest: str) -> tuple[str, str]:
    """Split the operands of ``diff --git a/X b/Y``."""
    if rest.startswith('"'):
        old, remainder = _unquote(rest)
        remainder = remainder.lstrip(" ")
    else:
        # Unquoted paths may contain spaces; prefer the symmetric split
        # ``a/P b/P`` and fall back to the last `` b/`` separator.
        half = (len(rest) - 1) // 2
        if rest[half : half + 3] == " b/" and rest[2:half] == rest[half + 3 :]:
            old, remainder = rest[:half], rest[half + 1 :]
        else:
            old, sep, tail = rest.rpartition(" b/")
            if not sep:
                raise DiffParseError(f"malformed diff --git header: {rest!r}")
            remainder = "b/" + tail
    new = _unquote(remainder)[0] if remainder.startswith('"') else remainder
    return _strip_prefix(old, "a/"), _strip_prefix(new, "b/")


def _parse_hunk_header(line: str) -> tuple[int, int, int, int]:
    match = _HUNK_RE.match(line)
    if match is None:
        raise DiffParseError(f"malformed hunk header: {line!r}")
    old_count = match.group("old_count")
    new_count = match.group("new_count")
    return (
        int(match.group("old_start")),
        1 if old_count is None else int(old_count),
        int(match.group("new_start")),
        1 if new_count is None else int(new_count),
    )


def parse_unified_diff(text: str) -> tuple[FileChange, ...]:
    """Parse ``text`` into one :class:`FileChange` per file, in diff order."""
    changes: list[FileChange] = []
    section: _Section | None = None
    lines = text.splitlines()
    i = 0

    def flush() -> None:
        if section is not None:
            changes.append(section.build())

    while i < len(lines):
        line = lines[i]
        if line.startswith(_DIFF_GIT_PREFIX):
            flush()
            section = _Section()
            section.git_old, section.git_new = _parse_git_header(line[len(_DIFF_GIT_PREFIX) :])
        elif line.startswith("--- ") and (i + 1 < len(lines) and lines[i + 1].startswith("+++ ")):
            if section is None or section.saw_minus:
                flush()
                section = _Section()
            section.saw_minus = True
            section.minus = _header_path(line[4:], "a/")
            section.plus = _header_path(lines[i + 1][4:], "b/")
            i += 1
        elif section is None:
            pass  # preamble such as a commit message
        elif line.startswith("@@"):
            i = _read_hunk(lines, i, section)
            continue
        elif line.startswith("new file mode"):
            section.new_file = True
        elif line.startswith("deleted file mode"):
            section.deleted_file = True
        elif line.startswith("rename from "):
            section.rename_from = _header_path(line[len("rename from ") :], "")
        elif line.startswith("rename to "):
            section.rename_to = _header_path(line[len("rename to ") :], "")
        elif line.startswith("copy from "):
            section.copy_from = _header_path(line[len("copy from ") :], "")
        elif line.startswith("copy to "):
            section.copy_to = _header_path(line[len("copy to ") :], "")
        elif line.startswith("Binary files ") or line == "GIT binary patch":
            section.is_binary = True
            if line.startswith("Binary files ") and line.endswith(" differ"):
                body = line[len("Binary files ") : -len(" differ")]
                minus, sep, plus = body.partition(" and ")
                if sep:
                    section.saw_minus = True
                    section.minus = _header_path(minus, "a/")
                    section.plus = _header_path(plus, "b/")
        i += 1
    flush()
    return tuple(changes)


def _read_hunk(lines: list[str], i: int, section: _Section) -> int:
    """Consume the hunk starting at ``lines[i]``; return the next line index."""
    old_start, old_count, new_start, new_count = _parse_hunk_header(lines[i])
    old_line, new_line = old_start, new_start
    old_left, new_left = old_count, new_count
    added: list[int] = []
    removed: list[int] = []
    i += 1
    while i < len(lines) and (old_left > 0 or new_left > 0):
        line = lines[i]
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
        i += 1
    if old_left > 0 or new_left > 0:
        raise DiffParseError(f"truncated hunk at line {i}")
    while i < len(lines) and lines[i].startswith("\\"):
        i += 1
    section.hunks.append(
        Hunk(old_start, old_count, new_start, new_count, tuple(added), tuple(removed))
    )
    return i
