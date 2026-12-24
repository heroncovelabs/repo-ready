"""Unified-diff parser that extracts per-file changes with exact line ranges.

The parser understands the Git flavour of unified diffs: ``diff --git``
headers, ``new file``/``deleted file`` modes, ``rename from``/``rename to``
and ``copy from``/``copy to`` metadata, ``Binary files ... differ`` and
``GIT binary patch`` markers, C-style quoted paths, ``/dev/null`` markers
and ``@@`` hunks.  Plain ``---``/``+++`` diffs without Git headers are also
accepted.

Every path is validated fail-closed: absolute paths and paths containing
``..`` segments raise :class:`PathTraversalError` instead of being skipped.
Structurally broken input (hunks outside a file, truncated hunk bodies)
raises :class:`DiffParseError`.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass, field

ADDED = "added"
MODIFIED = "modified"
DELETED = "deleted"
RENAMED = "renamed"
STATUSES = (ADDED, MODIFIED, DELETED, RENAMED)

_DEV_NULL = "/dev/null"
_DIFF_GIT_PREFIX = "diff --git "
_HUNK_RE = re.compile(
    r"^@@ -(?P<old_start>\d+)(?:,(?P<old_count>\d+))? "
    r"\+(?P<new_start>\d+)(?:,(?P<new_count>\d+))? @@"
)
_WINDOWS_DRIVE_RE = re.compile(r"^[A-Za-z]:")
_ESCAPES = {"a": 7, "b": 8, "t": 9, "n": 10, "v": 11, "f": 12, "r": 13, "\\": 92, '"': 34}


class DiffParseError(ValueError):
    """Raised when the diff text is structurally invalid."""


class PathTraversalError(ValueError):
    """Raised when a diff path is absolute or escapes the repository."""


def validate_repo_path(path: str) -> str:
    """Return ``path`` as a normalised repository-relative POSIX path.

    Raises :class:`PathTraversalError` for empty, absolute or ``..`` paths.
    """
    if not path or "\x00" in path:
        raise PathTraversalError(f"invalid path: {path!r}")
    posix = path.replace("\\", "/")
    if posix.startswith("/") or _WINDOWS_DRIVE_RE.match(posix):
        raise PathTraversalError(f"absolute path rejected: {path!r}")
    segments = [segment for segment in posix.split("/") if segment not in ("", ".")]
    if ".." in segments:
        raise PathTraversalError(f"path traversal rejected: {path!r}")
    if not segments:
        raise PathTraversalError(f"invalid path: {path!r}")
    return "/".join(segments)


@dataclass(frozen=True)
class LineRange:
    """Inclusive range of 1-based line numbers."""

    start: int
    end: int

    def __post_init__(self) -> None:
        if self.start < 1 or self.end < self.start:
            raise ValueError(f"invalid line range: {self.start}-{self.end}")

    @property
    def count(self) -> int:
        return self.end - self.start + 1


@dataclass(frozen=True)
class Hunk:
    """One ``@@`` hunk with its header counts and exact changed lines."""

    old_start: int
    old_count: int
    new_start: int
    new_count: int
    added: tuple[LineRange, ...] = ()
    removed: tuple[LineRange, ...] = ()


@dataclass(frozen=True)
class FileChange:
    """A single file touched by the diff.

    ``path`` is the new-side path, or the old-side path for deletions.
    ``old_path`` is set for renames (and copies, which are reported as adds).
    """

    path: str
    status: str
    old_path: str | None = None
    binary: bool = False
    hunks: tuple[Hunk, ...] = ()

    def __post_init__(self) -> None:
        if self.status not in STATUSES:
            raise ValueError(f"unknown status: {self.status!r}")
        object.__setattr__(self, "path", validate_repo_path(self.path))
        if self.old_path is not None:
            object.__setattr__(self, "old_path", validate_repo_path(self.old_path))

    @property
    def added_lines(self) -> tuple[LineRange, ...]:
        return tuple(r for hunk in self.hunks for r in hunk.added)

    @property
    def removed_lines(self) -> tuple[LineRange, ...]:
        return tuple(r for hunk in self.hunks for r in hunk.removed)

    @property
    def touched_paths(self) -> tuple[str, ...]:
        """Paths whose owners are affected: both sides of a rename."""
        paths = {self.path}
        if self.old_path is not None:
            paths.add(self.old_path)
        return tuple(sorted(paths))


@dataclass
class _Section:
    header_old: str | None = None
    header_new: str | None = None
    minus: str | None = None
    plus: str | None = None
    saw_plus: bool = False
    rename_from: str | None = None
    rename_to: str | None = None
    copy_from: str | None = None
    copy_to: str | None = None
    new_mode: bool = False
    deleted_mode: bool = False
    binary: bool = False
    hunks: list[Hunk] = field(default_factory=list)


def _unquote(raw: str) -> str:
    if not (len(raw) >= 2 and raw.startswith('"') and raw.endswith('"')):
        return raw
    body = raw[1:-1]
    out = bytearray()
    i = 0
    while i < len(body):
        char = body[i]
        if char != "\\":
            out.extend(char.encode("utf-8"))
            i += 1
            continue
        nxt = body[i + 1 : i + 2]
        if nxt in _ESCAPES:
            out.append(_ESCAPES[nxt])
            i += 2
        elif re.fullmatch(r"[0-7]{3}", body[i + 1 : i + 4]):
            out.append(int(body[i + 1 : i + 4], 8))
            i += 4
        else:
            raise DiffParseError(f"invalid escape in quoted path: {raw!r}")
    return out.decode("utf-8", errors="surrogateescape")


def _strip_prefix(path: str) -> str:
    if path.startswith(("a/", "b/")):
        return path[2:]
    return path


def _file_header_path(value: str) -> str | None:
    """Parse the path of a ``---``/``+++`` line; ``None`` means /dev/null."""
    value = value.split("\t", 1)[0] if not value.startswith('"') else value
    value = _unquote(value.rstrip())
    if value == _DEV_NULL:
        return None
    return _strip_prefix(value)


def _git_header_paths(rest: str) -> tuple[str | None, str | None]:
    """Best-effort split of ``a/<old> b/<new>`` from a ``diff --git`` line."""
    if rest.startswith('"'):
        end = rest.find('" ', 1)
        if end == -1:
            return None, None
        return _strip_prefix(_unquote(rest[: end + 1])), _strip_prefix(_unquote(rest[end + 2 :]))
    if rest.endswith('"'):
        start = rest.rfind(' "')
        if start == -1:
            return None, None
        return _strip_prefix(rest[:start]), _strip_prefix(_unquote(rest[start + 1 :]))
    candidates = [m.start() for m in re.finditer(" b/", rest)]
    for index in candidates:
        old, new = _strip_prefix(rest[:index]), rest[index + 3 :]
        if old == new:
            return old, new
    if candidates:
        index = candidates[0]
        return _strip_prefix(rest[:index]), rest[index + 3 :]
    return None, None


def _ranges(lines: Iterable[int]) -> tuple[LineRange, ...]:
    ranges: list[LineRange] = []
    for line in lines:
        if ranges and ranges[-1].end + 1 == line:
            ranges[-1] = LineRange(ranges[-1].start, line)
        else:
            ranges.append(LineRange(line, line))
    return tuple(ranges)


def _finish(section: _Section) -> FileChange:
    old = section.rename_from or section.copy_from
    new = section.rename_to or section.copy_to
    if section.saw_plus:
        old = old or section.minus
        new = new or section.plus
    old = old or section.header_old
    new = new or section.header_new
    is_deleted = section.deleted_mode or (section.saw_plus and section.plus is None)
    is_added = section.new_mode or (section.saw_plus and section.minus is None)

    if is_deleted:
        if old is None:
            raise DiffParseError("deleted file without a path")
        return FileChange(old, DELETED, binary=section.binary, hunks=tuple(section.hunks))
    if new is None:
        raise DiffParseError("file section without a path")
    if is_added:
        return FileChange(new, ADDED, binary=section.binary, hunks=tuple(section.hunks))
    if section.copy_to is not None:
        return FileChange(
            new, ADDED, old_path=old, binary=section.binary, hunks=tuple(section.hunks)
        )
    if old is not None and validate_repo_path(old) != validate_repo_path(new):
        return FileChange(
            new, RENAMED, old_path=old, binary=section.binary, hunks=tuple(section.hunks)
        )
    return FileChange(new, MODIFIED, binary=section.binary, hunks=tuple(section.hunks))


def _parse_hunk(header: str, lines: list[str], index: int) -> tuple[Hunk, int]:
    """Parse the hunk starting at ``lines[index]``; return it and the next index."""
    match = _HUNK_RE.match(header)
    if match is None:
        raise DiffParseError(f"malformed hunk header: {header!r}")
    old_start = int(match["old_start"])
    new_start = int(match["new_start"])
    old_count = int(match["old_count"]) if match["old_count"] is not None else 1
    new_count = int(match["new_count"]) if match["new_count"] is not None else 1
    old_line, new_line = old_start, new_start
    old_left, new_left = old_count, new_count
    added: list[int] = []
    removed: list[int] = []
    while old_left > 0 or new_left > 0:
        if index >= len(lines):
            raise DiffParseError(f"truncated hunk: {header!r}")
        line = lines[index]
        index += 1
        if line.startswith("\\"):
            continue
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
        else:
            raise DiffParseError(f"unexpected line in hunk {header!r}: {line!r}")
    while index < len(lines) and lines[index].startswith("\\"):
        index += 1
    hunk = Hunk(old_start, old_count, new_start, new_count, _ranges(added), _ranges(removed))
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
        if line.startswith(_DIFF_GIT_PREFIX):
            if section is not None:
                changes.append(_finish(section))
            old, new = _git_header_paths(line[len(_DIFF_GIT_PREFIX) :])
            section = _Section(header_old=old, header_new=new)
        elif line.startswith("--- ") and (section is None or section.saw_plus):
            if section is not None:
                changes.append(_finish(section))
            section = _Section(minus=_file_header_path(line[4:]))
        elif section is None:
            if line.startswith("@@"):
                raise DiffParseError("hunk found before any file header")
            continue  # preamble such as commit messages
        elif line.startswith("--- "):
            section.minus = _file_header_path(line[4:])
        elif line.startswith("+++ "):
            section.plus = _file_header_path(line[4:])
            section.saw_plus = True
        elif line.startswith("@@"):
            if not section.saw_plus:
                raise DiffParseError("hunk found before '+++' header")
            hunk, index = _parse_hunk(line, lines, index)
            section.hunks.append(hunk)
        elif line.startswith("new file mode"):
            section.new_mode = True
        elif line.startswith("deleted file mode"):
            section.deleted_mode = True
        elif line.startswith("rename from "):
            section.rename_from = _unquote(line[len("rename from ") :])
        elif line.startswith("rename to "):
            section.rename_to = _unquote(line[len("rename to ") :])
        elif line.startswith("copy from "):
            section.copy_from = _unquote(line[len("copy from ") :])
        elif line.startswith("copy to "):
            section.copy_to = _unquote(line[len("copy to ") :])
        elif line.startswith("Binary files ") or line == "GIT binary patch":
            section.binary = True
    if section is not None:
        changes.append(_finish(section))
    return tuple(changes)
