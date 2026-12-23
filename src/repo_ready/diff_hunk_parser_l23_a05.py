"""Parse git unified diffs into per-file change records with hunk line ranges.

:func:`parse_unified_diff` returns one :class:`FileChange` per file in the diff,
in the order the files appear.  Each file has a ``status`` of ``added``,
``modified``, ``deleted`` or ``renamed``, the repository-relative POSIX ``path``
(the new side, or the old side for deletions), the ``old_path`` for renames,
a ``binary`` flag for binary changes, and its :class:`Hunk` records.

Hunks carry the exact 1-based inclusive line ranges on each side;
``new_range``/``old_range`` are ``None`` when that side has no lines (for
example the old side of a pure insertion).

Every path is checked by :func:`validate_repo_path`.  Absolute paths and paths
with ``..`` segments raise :class:`PathTraversalError`; the whole diff is
rejected rather than partly parsed.  Malformed hunk headers and truncated hunks
raise ``ValueError``.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

__all__ = [
    "ADDED",
    "DELETED",
    "MODIFIED",
    "RENAMED",
    "FileChange",
    "Hunk",
    "PathTraversalError",
    "parse_unified_diff",
    "validate_repo_path",
]

ADDED = "added"
MODIFIED = "modified"
DELETED = "deleted"
RENAMED = "renamed"

_GIT_PREFIX = "diff --git "
_NULL_PATH = "/dev/null"
_HUNK_RE = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")
_DRIVE_RE = re.compile(r"^[A-Za-z]:")


class PathTraversalError(ValueError):
    """Raised for absolute paths or paths containing ``..`` segments."""


@dataclass(frozen=True)
class Hunk:
    """One ``@@ -old_start,old_count +new_start,new_count @@`` hunk."""

    old_start: int
    old_count: int
    new_start: int
    new_count: int

    @property
    def old_range(self) -> tuple[int, int] | None:
        """Inclusive ``(first, last)`` old-side lines, or ``None`` if empty."""
        return _line_range(self.old_start, self.old_count)

    @property
    def new_range(self) -> tuple[int, int] | None:
        """Inclusive ``(first, last)`` new-side lines, or ``None`` if empty."""
        return _line_range(self.new_start, self.new_count)


@dataclass(frozen=True)
class FileChange:
    """The change to one file in a diff."""

    path: str
    status: str
    old_path: str | None = None
    binary: bool = False
    hunks: tuple[Hunk, ...] = ()

    @property
    def new_line_ranges(self) -> tuple[tuple[int, int], ...]:
        """Inclusive new-side line ranges of all non-empty hunks, in order."""
        return tuple(r for r in (h.new_range for h in self.hunks) if r is not None)

    @property
    def old_line_ranges(self) -> tuple[tuple[int, int], ...]:
        """Inclusive old-side line ranges of all non-empty hunks, in order."""
        return tuple(r for r in (h.old_range for h in self.hunks) if r is not None)


@dataclass
class _Record:
    """Mutable state for one file while its diff lines are read."""

    git_old: str | None = None
    git_new: str | None = None
    old: str | None = None
    new: str | None = None
    old_null: bool = False
    new_null: bool = False
    has_minus: bool = False
    has_plus: bool = False
    new_file: bool = False
    deleted_file: bool = False
    rename_from: str | None = None
    rename_to: str | None = None
    binary: bool = False
    hunks: list[Hunk] = field(default_factory=list)


def _line_range(start: int, count: int) -> tuple[int, int] | None:
    if count == 0:
        return None
    return (start, start + count - 1)


def validate_repo_path(path: str) -> str:
    """Return ``path`` as a normalized repository-relative POSIX path.

    Raises :class:`PathTraversalError` for absolute paths (including Windows
    drive paths) and for any ``..`` segment, and ``ValueError`` for empty or
    ``.``-only paths.
    """
    if not isinstance(path, str):
        raise TypeError("path must be a string")
    text = path.replace("\\", "/")
    if not text.strip():
        raise ValueError("path must be non-empty")
    if text.startswith("/") or _DRIVE_RE.match(text):
        raise PathTraversalError(f"absolute path rejected: {path!r}")
    parts = text.split("/")
    if ".." in parts:
        raise PathTraversalError(f"path escapes the repository: {path!r}")
    normalized = "/".join(part for part in parts if part not in ("", "."))
    if not normalized:
        raise ValueError(f"path has no file name: {path!r}")
    return normalized


def parse_unified_diff(text: str) -> tuple[FileChange, ...]:
    """Parse unified diff ``text`` into one :class:`FileChange` per file.

    Supports git ``diff --git`` sections as well as plain ``---``/``+++``
    diffs.  Raises ``TypeError`` for non-string input, ``ValueError`` for
    malformed hunks, and :class:`PathTraversalError` for unsafe paths.
    """
    if not isinstance(text, str):
        raise TypeError("diff text must be a string")

    records: list[_Record] = []
    current: _Record | None = None
    lines = text.splitlines()
    index = 0
    while index < len(lines):
        line = lines[index]
        if line.startswith(_GIT_PREFIX):
            old, new = _split_git_header(line[len(_GIT_PREFIX) :])
            current = _Record(git_old=old, git_new=new)
            records.append(current)
            index += 1
        elif line.startswith("@@"):
            if current is None:
                raise ValueError("hunk appears before any file header")
            match = _HUNK_RE.match(line)
            if match is None:
                raise ValueError(f"malformed hunk header: {line!r}")
            hunk, index = _read_hunk(lines, index, match)
            current.hunks.append(hunk)
        elif line.startswith("--- "):
            if current is None or current.has_minus:
                current = _Record()
                records.append(current)
            current.has_minus = True
            if _header_value(line[4:]) == _NULL_PATH:
                current.old_null = True
            else:
                current.old = _strip_side_prefix(_header_value(line[4:]))
            index += 1
        elif line.startswith("+++ "):
            if current is None or current.has_plus:
                current = _Record()
                records.append(current)
            current.has_plus = True
            if _header_value(line[4:]) == _NULL_PATH:
                current.new_null = True
            else:
                current.new = _strip_side_prefix(_header_value(line[4:]))
            index += 1
        else:
            if current is not None:
                _read_metadata(current, line)
            index += 1

    return tuple(_finalize(record) for record in records)


def _read_metadata(record: _Record, line: str) -> None:
    if line.startswith("new file mode"):
        record.new_file = True
    elif line.startswith("deleted file mode"):
        record.deleted_file = True
    elif line.startswith("rename from "):
        record.rename_from = line[len("rename from ") :].rstrip()
    elif line.startswith("rename to "):
        record.rename_to = line[len("rename to ") :].rstrip()
    elif line.startswith("Binary files ") or line == "GIT binary patch":
        record.binary = True


def _read_hunk(lines: list[str], index: int, match: re.Match[str]) -> tuple[Hunk, int]:
    old_start = int(match.group(1))
    old_count = int(match.group(2)) if match.group(2) is not None else 1
    new_start = int(match.group(3))
    new_count = int(match.group(4)) if match.group(4) is not None else 1
    old_left, new_left = old_count, new_count
    index += 1
    while (old_left > 0 or new_left > 0) and index < len(lines):
        line = lines[index]
        if line.startswith("\\"):
            index += 1
            continue
        if line.startswith("+"):
            new_left -= 1
        elif line.startswith("-"):
            old_left -= 1
        elif line.startswith(" ") or line == "":
            old_left -= 1
            new_left -= 1
        else:
            break
        index += 1
    if old_left != 0 or new_left != 0:
        raise ValueError(f"truncated hunk: {match.group(0)!r}")
    return Hunk(old_start, old_count, new_start, new_count), index


def _finalize(record: _Record) -> FileChange:
    old = None if record.old_null else (record.old or record.git_old)
    new = None if record.new_null else (record.new or record.git_new)
    if record.rename_from is not None:
        old = record.rename_from
    if record.rename_to is not None:
        new = record.rename_to
    if old is not None:
        old = validate_repo_path(old)
    if new is not None:
        new = validate_repo_path(new)

    if record.new_file or record.old_null:
        status, path, old_path = ADDED, new, None
    elif record.deleted_file or record.new_null:
        status, path, old_path = DELETED, old, None
    elif old is not None and new is not None and old != new:
        status, path, old_path = RENAMED, new, old
    else:
        status, path, old_path = MODIFIED, new or old, None

    if path is None:
        raise ValueError("file section has no usable path")
    return FileChange(
        path=path,
        status=status,
        old_path=old_path,
        binary=record.binary,
        hunks=tuple(record.hunks),
    )


def _header_value(raw: str) -> str:
    """Return a ---/+++ header path without a trailing timestamp."""
    return raw.split("\t", 1)[0].rstrip()


def _strip_side_prefix(path: str) -> str:
    return path[2:] if path.startswith(("a/", "b/")) else path


def _split_git_header(rest: str) -> tuple[str | None, str | None]:
    """Split the text after ``diff --git`` into old and new side paths."""
    rest = rest.rstrip()
    if " b/" in rest:
        position = rest.index(" b/")
        a_side, b_side = rest[:position], rest[position + 1 :]
    else:
        parts = rest.split(" ")
        if len(parts) != 2:
            return None, None
        a_side, b_side = parts
    old = _strip_side_prefix(a_side) if a_side else None
    new = _strip_side_prefix(b_side) if b_side else None
    return old or None, new or None
