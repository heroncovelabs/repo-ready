"""Parse git unified diffs into per-file records with exact line ranges.

:func:`parse_diff` returns one :class:`FileDiff` per file in the diff, sorted by
``path``.  Each record carries its status (``added``, ``modified``,
``deleted`` or ``renamed``), the old and new repository-relative paths
(``None`` on the missing side), whether git reported it as binary, its hunks,
and the inclusive line ranges of added lines (new side) and removed lines
(old side).

Any path that is absolute, contains a ``..`` segment or is otherwise unsafe
raises :class:`UnsafePathError`; the parser never silently drops such files.
Malformed diffs raise :class:`DiffParseError`.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

__all__ = [
    "DiffParseError",
    "FileDiff",
    "Hunk",
    "LineRange",
    "UnsafePathError",
    "parse_diff",
    "validate_repo_path",
]

_DIFF_GIT = "diff --git "
_DEV_NULL = "/dev/null"
_HUNK_RE = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")
_WINDOWS_DRIVE_RE = re.compile(r"^[A-Za-z]:")
_MISSING = object()


class DiffParseError(ValueError):
    """Raised when diff text is malformed."""


class UnsafePathError(ValueError):
    """Raised when a path is absolute, escapes the repository or is empty."""


@dataclass(frozen=True)
class LineRange:
    """Inclusive 1-based line range ``start..end``."""

    start: int
    end: int


@dataclass(frozen=True)
class Hunk:
    """One ``@@ -old_start,old_count +new_start,new_count @@`` hunk."""

    old_start: int
    old_count: int
    new_start: int
    new_count: int


@dataclass(frozen=True)
class FileDiff:
    """Everything the diff says about one file."""

    status: str
    path: str
    old_path: str | None
    new_path: str | None
    is_binary: bool
    hunks: tuple[Hunk, ...]
    added_lines: tuple[LineRange, ...]
    removed_lines: tuple[LineRange, ...]

    @property
    def touched_paths(self) -> tuple[str, ...]:
        """Every repo path this change touches, old side first, deduplicated."""
        seen: list[str] = []
        for candidate in (self.old_path, self.new_path):
            if candidate is not None and candidate not in seen:
                seen.append(candidate)
        return tuple(seen)


def validate_repo_path(raw: str) -> str:
    """Return ``raw`` as a normalised POSIX repo-relative path or fail closed.

    Rejects empty paths, absolute paths (leading ``/``, backslash or drive
    letter) and any ``..`` segment.  ``.`` and empty segments are dropped.
    """
    if not isinstance(raw, str):
        raise UnsafePathError(f"path must be a string, got {type(raw).__name__}")
    if raw == "":
        raise UnsafePathError("path must not be empty")
    if raw.startswith("/") or "\\" in raw or _WINDOWS_DRIVE_RE.match(raw):
        raise UnsafePathError(f"absolute path rejected: {raw!r}")
    segments = raw.split("/")
    if ".." in segments:
        raise UnsafePathError(f"path traversal rejected: {raw!r}")
    parts = [segment for segment in segments if segment not in ("", ".")]
    if not parts:
        raise UnsafePathError(f"path has no components: {raw!r}")
    return "/".join(parts)


@dataclass
class _Section:
    """Mutable state for one file while its diff section is being read."""

    git_old: str | None = None
    git_new: str | None = None
    minus: object = _MISSING
    plus: object = _MISSING
    rename_from: str | None = None
    rename_to: str | None = None
    new_file: bool = False
    deleted_file: bool = False
    is_binary: bool = False
    hunks: list[Hunk] = field(default_factory=list)
    added: list[int] = field(default_factory=list)
    removed: list[int] = field(default_factory=list)


def _strip_timestamp(raw: str) -> str:
    return raw.split("\t", 1)[0].rstrip()


def _header_path(raw: str, prefix: str) -> str | None:
    """Parse the path of a ``---``/``+++``/``rename`` header value."""
    token = _strip_timestamp(raw)
    if token == _DEV_NULL:
        return None
    if token.startswith(prefix):
        token = token[len(prefix) :]
    return validate_repo_path(token)


def _parse_diff_git(rest: str) -> tuple[str | None, str | None]:
    """Split the text after ``diff --git`` into validated old/new paths."""
    rest = _strip_timestamp(rest)
    positions = [m.start() for m in re.finditer(r" b/", rest)]
    if not positions:
        raise DiffParseError(f"malformed diff --git header: {rest!r}")
    chosen = positions[0]
    for position in positions:
        left = rest[:position]
        right = rest[position + 1 :]
        if left.startswith("a/") and left[2:] == right[2:]:
            chosen = position
            break
    raw_a = rest[:chosen]
    raw_b = rest[chosen + 1 :]
    old = _header_path(raw_a, "a/")
    new = _header_path(raw_b, "b/")
    return old, new


def _consolidate(numbers: list[int]) -> tuple[LineRange, ...]:
    """Collapse sorted line numbers into maximal inclusive ranges."""
    ranges: list[LineRange] = []
    for number in sorted(set(numbers)):
        if ranges and number == ranges[-1].end + 1:
            ranges[-1] = LineRange(ranges[-1].start, number)
        else:
            ranges.append(LineRange(number, number))
    return tuple(ranges)


def _plain_path(raw: str) -> str:
    """Validate a bare path from ``rename from``/``rename to`` metadata."""
    return validate_repo_path(_strip_timestamp(raw))


def _read_hunk(lines: list[str], index: int, section: _Section) -> int:
    """Record the hunk starting at ``index`` and return the index after it."""
    match = _HUNK_RE.match(lines[index])
    if match is None:
        raise DiffParseError(f"malformed hunk header: {lines[index]!r}")
    old_start = int(match.group(1))
    old_count = int(match.group(2)) if match.group(2) is not None else 1
    new_start = int(match.group(3))
    new_count = int(match.group(4)) if match.group(4) is not None else 1
    section.hunks.append(Hunk(old_start, old_count, new_start, new_count))

    old_line, new_line = old_start, new_start
    old_left, new_left = old_count, new_count
    index += 1
    while old_left > 0 or new_left > 0:
        if index >= len(lines):
            raise DiffParseError("truncated hunk: input ends before its line counts")
        body = lines[index]
        if body.startswith("\\"):
            index += 1
            continue
        marker = body[:1]
        if marker == "+":
            section.added.append(new_line)
            new_line += 1
            new_left -= 1
        elif marker == "-":
            section.removed.append(old_line)
            old_line += 1
            old_left -= 1
        elif marker == " " or body == "":
            old_line += 1
            new_line += 1
            old_left -= 1
            new_left -= 1
        else:
            raise DiffParseError(f"unexpected line inside hunk: {body!r}")
        if old_left < 0 or new_left < 0:
            raise DiffParseError("hunk body disagrees with its header line counts")
        index += 1
    while index < len(lines) and lines[index].startswith("\\"):
        index += 1
    return index


def _classify(section: _Section) -> FileDiff:
    """Resolve a finished section's paths and status into a :class:`FileDiff`."""
    old = section.minus if section.minus is not _MISSING else section.git_old
    new = section.plus if section.plus is not _MISSING else section.git_new
    if section.rename_from is not None:
        old = section.rename_from
    if section.rename_to is not None:
        new = section.rename_to
    if section.new_file:
        old = None
    if section.deleted_file:
        new = None
    if old is None and new is None:
        raise DiffParseError("file section names no path on either side")

    if section.rename_from is not None or section.rename_to is not None:
        status = "renamed"
    elif old is None:
        status = "added"
    elif new is None:
        status = "deleted"
    else:
        status = "modified"

    return FileDiff(
        status=status,
        path=new if new is not None else old,  # type: ignore[arg-type]
        old_path=old,
        new_path=new,
        is_binary=section.is_binary,
        hunks=tuple(section.hunks),
        added_lines=_consolidate(section.added),
        removed_lines=_consolidate(section.removed),
    )


def parse_diff(diff_text: str) -> tuple[FileDiff, ...]:
    """Parse git unified diff text into one :class:`FileDiff` per file.

    Results are sorted by ``(path, status)``.  Empty input gives an empty tuple.
    Raises :class:`UnsafePathError` for unsafe paths and :class:`DiffParseError`
    for malformed structure (hunk before a header, truncated or inconsistent
    hunk bodies, metadata before any file header).
    """
    if not isinstance(diff_text, str):
        raise TypeError("diff_text must be a string")

    sections: list[_Section] = []
    current: _Section | None = None
    lines = diff_text.splitlines()
    index = 0

    def require_current(line: str) -> _Section:
        if current is None:
            raise DiffParseError(f"file metadata before any file header: {line!r}")
        return current

    while index < len(lines):
        line = lines[index]

        if line.startswith(_DIFF_GIT):
            git_old, git_new = _parse_diff_git(line[len(_DIFF_GIT) :])
            current = _Section(git_old=git_old, git_new=git_new)
            sections.append(current)
            index += 1
        elif line.startswith("@@"):
            index = _read_hunk(lines, index, require_current(line))
        elif line.startswith("--- "):
            if current is None or current.minus is not _MISSING:
                current = _Section()
                sections.append(current)
            current.minus = _header_path(line[4:], "a/")
            index += 1
        elif line.startswith("+++ "):
            if current is None or current.plus is not _MISSING:
                current = _Section()
                sections.append(current)
            current.plus = _header_path(line[4:], "b/")
            index += 1
        elif line.startswith("rename from "):
            require_current(line).rename_from = _plain_path(line[len("rename from ") :])
            index += 1
        elif line.startswith("rename to "):
            require_current(line).rename_to = _plain_path(line[len("rename to ") :])
            index += 1
        elif line.startswith("new file mode"):
            require_current(line).new_file = True
            index += 1
        elif line.startswith("deleted file mode"):
            require_current(line).deleted_file = True
            index += 1
        elif line.startswith("Binary files ") or line.startswith("GIT binary patch"):
            require_current(line).is_binary = True
            index += 1
        else:
            index += 1

    records = [_classify(section) for section in sections]
    return tuple(sorted(records, key=lambda record: (record.path, record.status)))
