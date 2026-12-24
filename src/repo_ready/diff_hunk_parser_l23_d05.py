"""Parse Git-style unified diffs into per-file changes with exact line ranges.

``parse_unified_diff`` understands ``diff --git`` headers, ``---``/``+++``
file headers (including ``/dev/null``), ``new file``/``deleted file`` modes,
``rename from``/``rename to`` metadata, C-style quoted paths, binary markers
(``Binary files ... differ`` and ``GIT binary patch``) and ``@@`` hunks.

Every file is classified as ``added``, ``modified``, ``deleted`` or
``renamed``.  Hunk bodies are consumed by their declared line counts, so the
reported ranges are exact: added lines are numbered on the new side and
removed lines on the old side, both as inclusive ``(start, end)`` runs.

Paths are validated fail-closed: an absolute path or any ``..`` segment
raises :class:`PathTraversalError` instead of being silently skipped.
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
_WINDOWS_DRIVE_RE = re.compile(r"^[A-Za-z]:")
_MISSING = object()


class DiffParseError(ValueError):
    """Raised when the diff text is malformed or truncated."""


class PathTraversalError(ValueError):
    """Raised when a diff path is absolute or escapes the repository."""


LineRange = tuple[int, int]


@dataclass(frozen=True)
class Hunk:
    """One ``@@`` hunk with the exact line runs it adds and removes."""

    old_start: int
    old_count: int
    new_start: int
    new_count: int
    added_lines: tuple[LineRange, ...] = ()
    removed_lines: tuple[LineRange, ...] = ()


@dataclass(frozen=True)
class FileChange:
    """A single file's change; ``old_path``/``new_path`` are ``None`` for /dev/null."""

    status: str
    old_path: str | None
    new_path: str | None
    hunks: tuple[Hunk, ...] = ()
    is_binary: bool = False
    similarity: int | None = None

    @property
    def path(self) -> str:
        """The path the change lives at after the diff (old path if deleted)."""
        return self.new_path if self.new_path is not None else self.old_path

    @property
    def touched_paths(self) -> tuple[str, ...]:
        """Every repository path affected by the change (both sides of a rename)."""
        return tuple(sorted({p for p in (self.old_path, self.new_path) if p is not None}))

    @property
    def added_lines(self) -> tuple[LineRange, ...]:
        return tuple(r for hunk in self.hunks for r in hunk.added_lines)

    @property
    def removed_lines(self) -> tuple[LineRange, ...]:
        return tuple(r for hunk in self.hunks for r in hunk.removed_lines)


def validate_path(path: str) -> str:
    """Return ``path`` as a POSIX repo path or raise :class:`PathTraversalError`."""
    if not path:
        raise PathTraversalError("empty path in diff")
    normalized = path.replace("\\", "/")
    if normalized.startswith("/") or _WINDOWS_DRIVE_RE.match(normalized):
        raise PathTraversalError(f"absolute path in diff: {path!r}")
    if ".." in normalized.split("/"):
        raise PathTraversalError(f"path escapes repository: {path!r}")
    return normalized


def _unquote(raw: str) -> str:
    """Decode a Git C-style quoted path; unquoted paths are returned unchanged."""
    if len(raw) >= 2 and raw.startswith('"') and raw.endswith('"'):
        escaped = raw[1:-1].encode("latin-1", "backslashreplace")
        return escaped.decode("unicode_escape").encode("latin-1").decode("utf-8")
    return raw


def _strip_prefix(path: str, prefix: str) -> str:
    return path[len(prefix):] if path.startswith(prefix) else path


def _header_path(raw: str, prefix: str) -> str | None:
    """Parse a ``---``/``+++`` path, dropping timestamps and the a/ or b/ prefix."""
    raw = raw.split("\t", 1)[0].rstrip()
    path = _unquote(raw)
    if path == _DEV_NULL:
        return None
    return _strip_prefix(path, prefix)


def _git_header_paths(rest: str) -> tuple[str, str]:
    """Split the ``a/... b/...`` tail of a ``diff --git`` line."""
    if rest.startswith('"'):
        end = rest.index('"', 1)
        while rest[end - 1] == "\\":
            end = rest.index('"', end + 1)
        old, new = rest[: end + 1], rest[end + 1:].strip()
    elif len(rest) % 2 == 1 and rest[: len(rest) // 2][2:] == rest[len(rest) // 2 + 1:][2:]:
        old, new = rest[: len(rest) // 2], rest[len(rest) // 2 + 1:]
    elif " b/" in rest:
        old, new = rest.split(" b/", 1)
        new = "b/" + new
    else:
        raise DiffParseError(f"cannot parse diff header: {_DIFF_GIT_PREFIX}{rest}")
    return _strip_prefix(_unquote(old), "a/"), _strip_prefix(_unquote(new), "b/")


def _to_ranges(numbers: list[int]) -> tuple[LineRange, ...]:
    ranges: list[LineRange] = []
    for number in numbers:
        if ranges and ranges[-1][1] == number - 1:
            ranges[-1] = (ranges[-1][0], number)
        else:
            ranges.append((number, number))
    return tuple(ranges)


def _parse_hunk(lines: list[str], index: int) -> tuple[Hunk, int]:
    """Consume the hunk starting at ``lines[index]``; return it and the next index."""
    match = _HUNK_RE.match(lines[index])
    if match is None:
        raise DiffParseError(f"malformed hunk header: {lines[index]!r}")
    old_start = int(match["old_start"])
    new_start = int(match["new_start"])
    old_count = int(match["old_count"]) if match["old_count"] is not None else 1
    new_count = int(match["new_count"]) if match["new_count"] is not None else 1

    old_left, new_left = old_count, new_count
    old_no, new_no = old_start, new_start
    added: list[int] = []
    removed: list[int] = []
    index += 1
    while old_left or new_left:
        if index >= len(lines):
            raise DiffParseError(f"truncated hunk starting at old line {old_start}")
        line = lines[index]
        marker = line[:1]
        if marker in (" ", "") and old_left and new_left:
            old_no, new_no = old_no + 1, new_no + 1
            old_left, new_left = old_left - 1, new_left - 1
        elif marker == "-" and old_left:
            removed.append(old_no)
            old_no, old_left = old_no + 1, old_left - 1
        elif marker == "+" and new_left:
            added.append(new_no)
            new_no, new_left = new_no + 1, new_left - 1
        elif marker != "\\":
            raise DiffParseError(f"unexpected line in hunk: {line!r}")
        index += 1
    if index < len(lines) and lines[index].startswith("\\"):
        index += 1
    hunk = Hunk(
        old_start=old_start,
        old_count=old_count,
        new_start=new_start,
        new_count=new_count,
        added_lines=_to_ranges(added),
        removed_lines=_to_ranges(removed),
    )
    return hunk, index


@dataclass
class _Section:
    """Mutable accumulator for one file's diff metadata."""

    git_old: str | None = None
    git_new: str | None = None
    header_old: object = _MISSING
    header_new: object = _MISSING
    rename_from: str | None = None
    rename_to: str | None = None
    new_file: bool = False
    deleted_file: bool = False
    is_binary: bool = False
    similarity: int | None = None
    hunks: list[Hunk] = field(default_factory=list)

    @property
    def has_file_headers(self) -> bool:
        return self.header_old is not _MISSING

    def apply_extended(self, line: str) -> None:
        if line.startswith("new file mode"):
            self.new_file = True
        elif line.startswith("deleted file mode"):
            self.deleted_file = True
        elif line.startswith("rename from "):
            self.rename_from = _unquote(line[len("rename from "):])
        elif line.startswith("rename to "):
            self.rename_to = _unquote(line[len("rename to "):])
        elif line.startswith("similarity index "):
            self.similarity = int(line[len("similarity index "):].rstrip("%"))
        elif line.startswith("Binary files ") or line == "GIT binary patch":
            self.is_binary = True

    def build(self) -> FileChange:
        old = self.header_old if self.has_file_headers else self.git_old
        new = self.header_new if self.has_file_headers else self.git_new
        if self.rename_from is not None:
            old = self.rename_from
        if self.rename_to is not None:
            new = self.rename_to
        if self.new_file:
            old = None
        if self.deleted_file:
            new = None
        if old is None and new is None:
            raise DiffParseError("diff section has neither an old nor a new path")

        if old is None:
            status = ADDED
        elif new is None:
            status = DELETED
        elif old != new:
            status = RENAMED
        else:
            status = MODIFIED
        return FileChange(
            status=status,
            old_path=validate_path(old) if old is not None else None,
            new_path=validate_path(new) if new is not None else None,
            hunks=tuple(self.hunks),
            is_binary=self.is_binary,
            similarity=self.similarity,
        )


def parse_unified_diff(text: str) -> tuple[FileChange, ...]:
    """Parse ``text`` into file changes in diff order.

    Raises :class:`DiffParseError` for malformed hunks and
    :class:`PathTraversalError` for unsafe paths.
    """
    lines = text.splitlines()
    sections: list[_Section] = []
    current: _Section | None = None
    index = 0
    while index < len(lines):
        line = lines[index]
        if line.startswith(_DIFF_GIT_PREFIX):
            old, new = _git_header_paths(line[len(_DIFF_GIT_PREFIX):])
            current = _Section(git_old=old, git_new=new)
            sections.append(current)
        elif (
            line.startswith("--- ")
            and index + 1 < len(lines)
            and lines[index + 1].startswith("+++ ")
        ):
            if current is None or current.has_file_headers or current.hunks:
                current = _Section()
                sections.append(current)
            current.header_old = _header_path(line[4:], "a/")
            current.header_new = _header_path(lines[index + 1][4:], "b/")
            index += 2
            continue
        elif line.startswith("@@"):
            if current is None:
                raise DiffParseError("hunk found before any file header")
            hunk, index = _parse_hunk(lines, index)
            current.hunks.append(hunk)
            continue
        elif current is not None:
            current.apply_extended(line)
        index += 1
    return tuple(section.build() for section in sections)
