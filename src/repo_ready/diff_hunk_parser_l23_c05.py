"""Unified-diff parser producing per-file change records with exact line ranges.

``parse_unified_diff`` understands Git-style diffs (``diff --git`` headers,
``new file``/``deleted file`` modes, ``rename from``/``rename to`` metadata,
``similarity index``, binary markers and C-style quoted paths) as well as plain
``---``/``+++`` unified diffs.  Each file becomes a :class:`FileChange` with a
status of ``added``, ``modified``, ``deleted`` or ``renamed`` and the hunks it
contains, including the exact old/new line numbers that were removed or added.

Every path is validated with :func:`validate_repo_path`; absolute paths and
paths containing ``..`` segments raise :class:`PathTraversalError` so callers
fail closed instead of silently ignoring a suspicious diff.  Malformed or
truncated hunks raise :class:`DiffParseError`.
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
_HUNK_RE = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")
_SIMILARITY_RE = re.compile(r"^similarity index (\d+)%$")
_DRIVE_RE = re.compile(r"^[A-Za-z]:")
_ESCAPES = {
    "a": 0x07,
    "b": 0x08,
    "t": 0x09,
    "n": 0x0A,
    "v": 0x0B,
    "f": 0x0C,
    "r": 0x0D,
    "\\": 0x5C,
    '"': 0x22,
}


class DiffParseError(ValueError):
    """Raised when the diff text is malformed or truncated."""


class PathTraversalError(ValueError):
    """Raised when a diff names an absolute path or one escaping the repo."""


def validate_repo_path(path: str) -> str:
    """Return ``path`` as a normalized repository-relative POSIX path.

    Raises :class:`PathTraversalError` for empty paths, NUL bytes, absolute
    paths (POSIX or drive-letter) and any ``..`` segment.
    """
    if not path or "\x00" in path:
        raise PathTraversalError(f"invalid path: {path!r}")
    normalized = path.replace("\\", "/")
    if normalized.startswith("/") or _DRIVE_RE.match(normalized):
        raise PathTraversalError(f"absolute path rejected: {path!r}")
    segments = normalized.split("/")
    if ".." in segments:
        raise PathTraversalError(f"path traversal rejected: {path!r}")
    kept = [segment for segment in segments if segment not in ("", ".")]
    if not kept:
        raise PathTraversalError(f"invalid path: {path!r}")
    return "/".join(kept)


def _span(start: int, count: int) -> tuple[int, int] | None:
    return None if count == 0 else (start, start + count - 1)


def _collapse(numbers: tuple[int, ...]) -> tuple[tuple[int, int], ...]:
    """Collapse sorted line numbers into inclusive ``(first, last)`` ranges."""
    ranges: list[tuple[int, int]] = []
    for number in numbers:
        if ranges and ranges[-1][1] + 1 == number:
            ranges[-1] = (ranges[-1][0], number)
        else:
            ranges.append((number, number))
    return tuple(ranges)


@dataclass(frozen=True)
class Hunk:
    """One ``@@`` hunk with the exact line numbers it removes and adds."""

    old_start: int
    old_count: int
    new_start: int
    new_count: int
    added_lines: tuple[int, ...]
    removed_lines: tuple[int, ...]

    @property
    def old_range(self) -> tuple[int, int] | None:
        """Inclusive old-side line span, or ``None`` for an empty side."""
        return _span(self.old_start, self.old_count)

    @property
    def new_range(self) -> tuple[int, int] | None:
        """Inclusive new-side line span, or ``None`` for an empty side."""
        return _span(self.new_start, self.new_count)


@dataclass(frozen=True)
class FileChange:
    """A single file's change; ``path`` is the old path for deletions."""

    status: str
    path: str
    old_path: str | None = None
    is_binary: bool = False
    hunks: tuple[Hunk, ...] = ()
    similarity: int | None = None

    @property
    def touched_paths(self) -> tuple[str, ...]:
        """Every repository path this change affects (both sides of a rename)."""
        paths = {self.path}
        if self.old_path is not None:
            paths.add(self.old_path)
        return tuple(sorted(paths))

    @property
    def added_lines(self) -> tuple[int, ...]:
        return tuple(line for hunk in self.hunks for line in hunk.added_lines)

    @property
    def removed_lines(self) -> tuple[int, ...]:
        return tuple(line for hunk in self.hunks for line in hunk.removed_lines)

    @property
    def added_ranges(self) -> tuple[tuple[int, int], ...]:
        return _collapse(self.added_lines)

    @property
    def removed_ranges(self) -> tuple[tuple[int, int], ...]:
        return _collapse(self.removed_lines)


@dataclass
class _Section:
    """Mutable accumulator for one file's diff metadata."""

    header_old: str | None = None
    header_new: str | None = None
    minus: str | None = None
    plus: str | None = None
    rename_from: str | None = None
    rename_to: str | None = None
    new_file: bool = False
    deleted_file: bool = False
    binary: bool = False
    similarity: int | None = None
    hunks: list[Hunk] = field(default_factory=list)


def _take_quoted(text: str) -> tuple[str, str]:
    """Decode a leading C-style quoted token; return ``(value, remainder)``."""
    out = bytearray()
    index = 1
    while index < len(text):
        char = text[index]
        if char == '"':
            return out.decode("utf-8", errors="replace"), text[index + 1 :]
        if char != "\\":
            out.extend(char.encode("utf-8"))
            index += 1
            continue
        escape = text[index + 1 : index + 2]
        if escape in _ESCAPES:
            out.append(_ESCAPES[escape])
            index += 2
        elif escape.isdigit():
            digits = re.match(r"[0-7]{1,3}", text[index + 1 :])
            if digits is None:
                raise DiffParseError(f"invalid escape in quoted path: {text!r}")
            out.append(int(digits.group(), 8) & 0xFF)
            index += 1 + len(digits.group())
        else:
            raise DiffParseError(f"invalid escape in quoted path: {text!r}")
    raise DiffParseError(f"unterminated quoted path: {text!r}")


def _strip_prefix(path: str) -> str:
    if path != _DEV_NULL and path[:2] in ("a/", "b/"):
        return path[2:]
    return path


def _header_path(raw: str) -> str:
    """Path from a ``---``/``+++`` line, minus prefix and trailing timestamp."""
    if raw.startswith('"'):
        path = _take_quoted(raw)[0]
    else:
        path = raw.split("\t", 1)[0]
    return _strip_prefix(path)


def _meta_path(raw: str) -> str:
    """Path from ``rename from``/``rename to`` lines (never prefixed)."""
    return _take_quoted(raw)[0] if raw.startswith('"') else raw


def _split_git_header(rest: str) -> tuple[str, str]:
    """Split the ``a/... b/...`` part of a ``diff --git`` line."""
    if rest.startswith('"'):
        old, tail = _take_quoted(rest)
        tail = tail.lstrip(" ")
        new = _take_quoted(tail)[0] if tail.startswith('"') else tail
    elif rest.endswith('"') and ' "' in rest:
        index = rest.index(' "')
        old, new = rest[:index], _take_quoted(rest[index + 1 :])[0]
    else:
        half = len(rest) // 2
        if len(rest) % 2 == 1 and rest[half] == " " and rest[2:half] == rest[half + 3 :]:
            old, new = rest[:half], rest[half + 1 :]
        else:
            index = rest.rfind(" b/")
            if index < 0:
                raise DiffParseError(f"unparseable diff header: {rest!r}")
            old, new = rest[:index], rest[index + 1 :]
    return _strip_prefix(old), _strip_prefix(new)


def _read_hunk(lines: list[str], start: int, match: re.Match[str]) -> tuple[Hunk, int]:
    """Consume a hunk body; return it and the index of its last line."""
    old_start, new_start = int(match[1]), int(match[3])
    old_count = 1 if match[2] is None else int(match[2])
    new_count = 1 if match[4] is None else int(match[4])
    old_left, new_left = old_count, new_count
    old_no, new_no = old_start, new_start
    added: list[int] = []
    removed: list[int] = []
    index = start
    while old_left or new_left:
        index += 1
        if index >= len(lines):
            raise DiffParseError(f"truncated hunk starting at line {start + 1}")
        marker = lines[index][:1]
        if marker == "\\":
            continue
        if marker in (" ", ""):
            old_no, new_no = old_no + 1, new_no + 1
            old_left, new_left = old_left - 1, new_left - 1
        elif marker == "-":
            removed.append(old_no)
            old_no, old_left = old_no + 1, old_left - 1
        elif marker == "+":
            added.append(new_no)
            new_no, new_left = new_no + 1, new_left - 1
        else:
            raise DiffParseError(f"unexpected line {index + 1} in hunk: {lines[index]!r}")
        if old_left < 0 or new_left < 0:
            raise DiffParseError(f"hunk at line {start + 1} exceeds its header counts")
    while index + 1 < len(lines) and lines[index + 1].startswith("\\"):
        index += 1
    hunk = Hunk(old_start, old_count, new_start, new_count, tuple(added), tuple(removed))
    return hunk, index


def _finish(section: _Section) -> FileChange:
    old = section.minus if section.minus is not None else section.header_old
    new = section.plus if section.plus is not None else section.header_new
    if section.rename_from is not None:
        old = section.rename_from
    if section.rename_to is not None:
        new = section.rename_to
    old_path = None
    if section.new_file or old == _DEV_NULL:
        status, path = ADDED, new
    elif section.deleted_file or new == _DEV_NULL:
        status, path = DELETED, old
    elif old != new:
        status, path = RENAMED, new
        old_path = validate_repo_path(old)
    else:
        status, path = MODIFIED, new
    if path is None or path == _DEV_NULL:
        raise DiffParseError("file section has no usable path")
    return FileChange(
        status=status,
        path=validate_repo_path(path),
        old_path=old_path,
        is_binary=section.binary,
        hunks=tuple(section.hunks),
        similarity=section.similarity,
    )


def parse_unified_diff(text: str) -> tuple[FileChange, ...]:
    """Parse ``text`` into one :class:`FileChange` per file, in diff order.

    Text before the first file header (e.g. a commit message) is ignored.
    """
    changes: list[FileChange] = []
    section: _Section | None = None
    lines = text.splitlines()
    index = 0
    while index < len(lines):
        line = lines[index]
        next_line = lines[index + 1] if index + 1 < len(lines) else ""
        if line.startswith(_DIFF_GIT_PREFIX):
            if section is not None:
                changes.append(_finish(section))
            section = _Section()
            section.header_old, section.header_new = _split_git_header(
                line[len(_DIFF_GIT_PREFIX) :]
            )
        elif line.startswith("--- ") and next_line.startswith("+++ "):
            if section is None or section.plus is not None:
                if section is not None:
                    changes.append(_finish(section))
                section = _Section()
            section.minus = _header_path(line[4:])
            section.plus = _header_path(next_line[4:])
            index += 1
        elif section is None:
            pass
        elif match := _HUNK_RE.match(line):
            if section.plus is None:
                raise DiffParseError(f"hunk at line {index + 1} precedes its file header")
            hunk, index = _read_hunk(lines, index, match)
            section.hunks.append(hunk)
        elif line.startswith("new file mode"):
            section.new_file = True
        elif line.startswith("deleted file mode"):
            section.deleted_file = True
        elif line.startswith("rename from "):
            section.rename_from = _meta_path(line[len("rename from ") :])
        elif line.startswith("rename to "):
            section.rename_to = _meta_path(line[len("rename to ") :])
        elif similarity := _SIMILARITY_RE.match(line):
            section.similarity = int(similarity[1])
        elif line.startswith("Binary files ") or line == "GIT binary patch":
            section.binary = True
        index += 1
    if section is not None:
        changes.append(_finish(section))
    return tuple(changes)
