"""Parse unified git diffs into per-file change records with exact line ranges.

:func:`parse_diff` reads the text of a unified diff (as produced by
``git diff``) and returns one :class:`FileChange` per file, sorted by path.
Each file is classified as ``added``, ``modified``, ``deleted`` or
``renamed``.  Hunk headers are kept as :class:`Hunk` records with the exact
1-based ``start`` and ``count`` of the old and new sides, as written in the
``@@ -a,b +c,d @@`` header (a missing count means 1, a count of 0 is kept).

Binary changes (``Binary files ... differ`` or ``GIT binary patch``) are
reported with ``is_binary=True`` and no hunks.  Header lines that carry no
path information (index lines, mode lines, similarity lines) are skipped.

Every path is checked by :func:`validate_repo_path`.  Absolute paths, drive
letters and any ``..`` segment raise :class:`PathTraversalError` (fail-closed:
the whole diff is rejected rather than partially parsed).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

__all__ = [
    "DiffParseError",
    "FileChange",
    "Hunk",
    "PathTraversalError",
    "parse_diff",
    "validate_repo_path",
]

STATUSES = ("added", "modified", "deleted", "renamed")

_HUNK_RE = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")
_DRIVE_RE = re.compile(r"^[A-Za-z]:")
_BINARY_MARKERS = ("Binary files ", "GIT binary patch")


class DiffParseError(ValueError):
    """Raised when a diff is malformed (for example a hunk header is invalid)."""


class PathTraversalError(ValueError):
    """Raised when a diff path is absolute or contains a ``..`` segment."""


@dataclass(frozen=True)
class Hunk:
    """One ``@@`` hunk: exact old and new 1-based start lines and line counts."""

    old_start: int
    old_count: int
    new_start: int
    new_count: int


@dataclass(frozen=True)
class FileChange:
    """The change to one file.

    ``path`` is the file's current (new-side) path, or the old path for a
    deletion.  ``old_path`` is set for renames and otherwise equals ``path``
    for modified and deleted files, and is ``None`` for added files.
    """

    status: str
    path: str
    old_path: str | None
    is_binary: bool = False
    hunks: tuple[Hunk, ...] = field(default_factory=tuple)


def validate_repo_path(path: str) -> str:
    """Return ``path`` normalised to a repo-relative POSIX path, or raise.

    Backslashes are treated as separators, ``.`` and empty segments are
    dropped.  Raises :class:`PathTraversalError` for absolute paths, drive
    letters, or any ``..`` segment, and :class:`ValueError` for an empty path
    (or one that normalises to nothing).
    """
    if not isinstance(path, str):
        raise TypeError("path must be a string")
    raw = path.replace("\\", "/")
    if not raw.strip():
        raise ValueError("path must be non-empty")
    if raw.startswith("/") or _DRIVE_RE.match(raw):
        raise PathTraversalError(f"absolute path rejected: {path!r}")
    segments = raw.split("/")
    if ".." in segments:
        raise PathTraversalError(f"path traversal rejected: {path!r}")
    normalized = "/".join(part for part in segments if part not in ("", "."))
    if not normalized:
        raise ValueError(f"path normalises to nothing: {path!r}")
    return normalized


@dataclass
class _Section:
    """Mutable accumulator for one file's diff lines."""

    header_old: str | None = None
    header_new: str | None = None
    git_old: str | None = None
    git_new: str | None = None
    rename_from: str | None = None
    rename_to: str | None = None
    new_file: bool = False
    deleted_file: bool = False
    is_binary: bool = False
    has_minus_header: bool = False
    has_plus_header: bool = False
    hunks: list[Hunk] = field(default_factory=list)


def parse_diff(diff_text: str) -> tuple[FileChange, ...]:
    """Parse unified diff text into :class:`FileChange` records sorted by path.

    Raises :class:`DiffParseError` for malformed hunk headers or hunks whose
    body does not match the counts in their header, and
    :class:`PathTraversalError` for unsafe paths.  Empty input yields ``()``.
    """
    if not isinstance(diff_text, str):
        raise TypeError("diff_text must be a string")
    sections: list[_Section] = []
    current: _Section | None = None
    lines = diff_text.splitlines()
    index = 0
    while index < len(lines):
        line = lines[index]
        if line.startswith("diff --git "):
            current = _Section()
            current.git_old, current.git_new = _split_git_header(line[len("diff --git ") :])
            sections.append(current)
            index += 1
        elif line.startswith("@@"):
            if current is None:
                current = _Section()
                sections.append(current)
            hunk, index = _read_hunk(lines, index)
            current.hunks.append(hunk)
        elif line.startswith("--- "):
            if current is None or current.has_minus_header:
                current = _Section()
                sections.append(current)
            current.has_minus_header = True
            current.header_old = _header_path(line[4:])
            index += 1
        elif line.startswith("+++ "):
            if current is None or current.has_plus_header:
                current = _Section()
                sections.append(current)
            current.has_plus_header = True
            current.header_new = _header_path(line[4:])
            index += 1
        else:
            if current is not None:
                _apply_meta(current, line)
            index += 1
    changes = [_to_change(section) for section in sections]
    changes = [change for change in changes if change is not None]
    return tuple(sorted(changes, key=lambda change: (change.path, change.status)))


def _read_hunk(lines: list[str], index: int) -> tuple[Hunk, int]:
    """Read the hunk starting at ``index``; return it and the next index.

    Body lines are consumed according to the header counts so that body lines
    such as ``+++ x`` or ``--- x`` are never mistaken for file headers.
    """
    header = lines[index]
    match = _HUNK_RE.match(header)
    if match is None:
        raise DiffParseError(f"malformed hunk header: {header!r}")
    old_start, old_count_raw, new_start, new_count_raw = match.groups()
    old_count = 1 if old_count_raw is None else int(old_count_raw)
    new_count = 1 if new_count_raw is None else int(new_count_raw)
    hunk = Hunk(int(old_start), old_count, int(new_start), new_count)
    old_left, new_left = old_count, new_count
    index += 1
    while (old_left > 0 or new_left > 0) and index < len(lines):
        body = lines[index]
        if body.startswith("\\"):
            index += 1
            continue
        if body.startswith("+"):
            new_left -= 1
        elif body.startswith("-"):
            old_left -= 1
        elif body.startswith(" ") or body == "":
            old_left -= 1
            new_left -= 1
        else:
            break
        index += 1
    if old_left != 0 or new_left != 0:
        raise DiffParseError(f"hunk body does not match header: {header!r}")
    while index < len(lines) and lines[index].startswith("\\"):
        index += 1
    return hunk, index


def _apply_meta(section: _Section, line: str) -> None:
    """Record a metadata line (mode, rename, binary marker) on ``section``."""
    if line.startswith("new file mode"):
        section.new_file = True
    elif line.startswith("deleted file mode"):
        section.deleted_file = True
    elif line.startswith("rename from "):
        section.rename_from = validate_repo_path(line[len("rename from ") :].rstrip())
    elif line.startswith("rename to "):
        section.rename_to = validate_repo_path(line[len("rename to ") :].rstrip())
    elif line.startswith(_BINARY_MARKERS):
        section.is_binary = True


def _split_git_header(rest: str) -> tuple[str | None, str | None]:
    """Split the text after ``diff --git`` into raw old and new paths.

    Paths containing spaces are handled by preferring the split point where
    both sides name the same path (the usual case for modified files).
    """
    rest = rest.rstrip()
    positions = [m.start() for m in re.finditer(r" b/", rest)]
    if not positions:
        parts = rest.split(" ")
        if len(parts) == 2:
            return _strip_side(parts[0]), _strip_side(parts[1])
        return None, None
    chosen = positions[0]
    for position in positions:
        old_side = rest[:position]
        new_side = rest[position + 1 :]
        if old_side[2:] == new_side[2:]:
            chosen = position
            break
    return _strip_side(rest[:chosen]), _strip_side(rest[chosen + 1 :])


def _strip_side(raw: str) -> str | None:
    """Drop the ``a/`` or ``b/`` prefix from a ``diff --git`` side."""
    if not raw:
        return None
    if raw.startswith(("a/", "b/")):
        return raw[2:]
    return raw


def _header_path(raw: str) -> str | None:
    """Return the repo path from a ``---``/``+++`` header, or ``None`` for /dev/null."""
    token = raw.split("\t", 1)[0].rstrip()
    if token == "/dev/null":
        return None
    if token.startswith(("a/", "b/")):
        token = token[2:]
    return validate_repo_path(token)


def _to_change(section: _Section) -> FileChange:
    """Classify one accumulated file section as a :class:`FileChange`."""
    minus_is_null = section.has_minus_header and section.header_old is None
    plus_is_null = section.has_plus_header and section.header_new is None
    old_path = section.header_old if section.has_minus_header else section.git_old
    new_path = section.header_new if section.has_plus_header else section.git_new
    if old_path is not None:
        old_path = validate_repo_path(old_path)
    if new_path is not None:
        new_path = validate_repo_path(new_path)
    hunks = tuple(section.hunks)

    if section.rename_from is not None or section.rename_to is not None:
        source = section.rename_from or old_path
        target = section.rename_to or new_path
        if source is None or target is None:
            raise DiffParseError("rename without resolvable paths")
        return FileChange("renamed", target, source, section.is_binary, hunks)

    if section.new_file or minus_is_null:
        if new_path is None:
            raise DiffParseError("added file without a new path")
        return FileChange("added", new_path, None, section.is_binary, hunks)

    if section.deleted_file or plus_is_null:
        if old_path is None:
            raise DiffParseError("deleted file without an old path")
        return FileChange("deleted", old_path, old_path, section.is_binary, hunks)

    if new_path is None:
        raise DiffParseError("diff section without a file path")
    return FileChange("modified", new_path, old_path or new_path, section.is_binary, hunks)
