"""Unified-diff parser producing per-file changes with exact line ranges.

The parser understands the unified-diff syntax emitted by Git: ``diff --git``
headers, ``new file``/``deleted file`` mode lines, ``rename``/``copy``
metadata, ``---``/``+++`` file headers (including ``/dev/null`` and C-style
quoted paths), ``@@`` hunk headers and binary markers (``Binary files ...
differ`` and ``GIT binary patch``).  Bare ``---``/``+++`` diffs without a
``diff --git`` header are accepted as well.

Every path is validated fail-closed: absolute paths, Windows drive paths and
any ``..`` segment raise :class:`PathTraversalError`.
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
_ESCAPES = {"a": 7, "b": 8, "t": 9, "n": 10, "v": 11, "f": 12, "r": 13, "\\": 92, '"': 34}


class DiffParseError(ValueError):
    """Raised when the diff text is structurally malformed."""


class PathTraversalError(ValueError):
    """Raised when a diff path is absolute or escapes the repository."""


def validate_path(path: str) -> str:
    """Return ``path`` unchanged if it is a safe repository-relative path."""
    if not path:
        raise PathTraversalError("empty path in diff")
    if path.startswith(("/", "\\")) or _DRIVE_RE.match(path):
        raise PathTraversalError(f"absolute path rejected: {path!r}")
    if ".." in re.split(r"[/\\]", path):
        raise PathTraversalError(f"path traversal rejected: {path!r}")
    return path


@dataclass(frozen=True)
class Hunk:
    """One ``@@`` hunk with the exact old/new line numbers it touches."""

    old_start: int
    old_count: int
    new_start: int
    new_count: int
    added_lines: tuple[int, ...] = ()
    deleted_lines: tuple[int, ...] = ()

    @property
    def old_range(self) -> tuple[int, int] | None:
        """Inclusive old-side line span covered by the hunk, or ``None``."""
        if self.old_count == 0:
            return None
        return (self.old_start, self.old_start + self.old_count - 1)

    @property
    def new_range(self) -> tuple[int, int] | None:
        """Inclusive new-side line span covered by the hunk, or ``None``."""
        if self.new_count == 0:
            return None
        return (self.new_start, self.new_start + self.new_count - 1)


@dataclass(frozen=True)
class FileChange:
    """A single file touched by a diff."""

    status: str
    old_path: str | None
    new_path: str | None
    hunks: tuple[Hunk, ...] = ()
    is_binary: bool = False
    similarity: int | None = None

    def __post_init__(self) -> None:
        if self.status not in (ADDED, MODIFIED, DELETED, RENAMED):
            raise ValueError(f"unknown change status: {self.status!r}")
        if self.old_path is None and self.new_path is None:
            raise ValueError("file change needs at least one path")
        for path in (self.old_path, self.new_path):
            if path is not None:
                validate_path(path)

    @property
    def path(self) -> str:
        """The current path of the file (the old path for deletions)."""
        return self.new_path if self.new_path is not None else self.old_path  # type: ignore[return-value]

    @property
    def paths(self) -> tuple[str, ...]:
        """All distinct paths involved in the change (both sides of a rename)."""
        found = [p for p in (self.old_path, self.new_path) if p is not None]
        return tuple(dict.fromkeys(found))

    @property
    def added_ranges(self) -> tuple[tuple[int, int], ...]:
        """Inclusive new-side line ranges of added lines."""
        return _collapse(n for hunk in self.hunks for n in hunk.added_lines)

    @property
    def deleted_ranges(self) -> tuple[tuple[int, int], ...]:
        """Inclusive old-side line ranges of deleted lines."""
        return _collapse(n for hunk in self.hunks for n in hunk.deleted_lines)


@dataclass
class _Section:
    header_old: str | None = None
    header_new: str | None = None
    minus: str | None = None
    plus: str | None = None
    rename_from: str | None = None
    rename_to: str | None = None
    copy_from: str | None = None
    copy_to: str | None = None
    new_file: bool = False
    deleted_file: bool = False
    is_binary: bool = False
    similarity: int | None = None
    hunks: list[Hunk] = field(default_factory=list)

    def build(self) -> FileChange:
        old = self.rename_from or self.copy_from or _side(self.minus, self.header_old)
        new = self.rename_to or self.copy_to or _side(self.plus, self.header_new)
        if self.deleted_file or self.plus == _DEV_NULL:
            status, new = DELETED, None
        elif self.copy_to is not None:
            status = ADDED
        elif self.new_file or self.minus == _DEV_NULL:
            status, old = ADDED, None
        elif old is not None and new is not None and old != new:
            status = RENAMED
        else:
            status = MODIFIED
        if old is None and new is None:
            raise DiffParseError("diff section has no file paths")
        return FileChange(
            status=status,
            old_path=old,
            new_path=new,
            hunks=tuple(self.hunks),
            is_binary=self.is_binary,
            similarity=self.similarity,
        )


def parse_unified_diff(text: str) -> list[FileChange]:
    """Parse ``text`` into one :class:`FileChange` per file section."""
    lines = text.splitlines()
    changes: list[FileChange] = []
    section: _Section | None = None
    i = 0
    while i < len(lines):
        line = lines[i]
        if line.startswith(_DIFF_GIT_PREFIX):
            if section is not None:
                changes.append(section.build())
            section = _Section()
            section.header_old, section.header_new = _split_git_header(line[len(_DIFF_GIT_PREFIX):])
        elif line.startswith("--- ") and _is_file_header(lines, i):
            if section is None or section.minus is not None:
                if section is not None:
                    changes.append(section.build())
                section = _Section()
            section.minus = _header_path(line[4:])
            section.plus = _header_path(lines[i + 1][4:])
            i += 1
        elif section is None:
            pass  # preamble such as a commit message
        elif line.startswith("@@"):
            hunk, i = _parse_hunk(lines, i)
            section.hunks.append(hunk)
            continue
        else:
            _apply_extended_header(section, line)
        i += 1
    if section is not None:
        changes.append(section.build())
    return changes


def _apply_extended_header(section: _Section, line: str) -> None:
    if line.startswith("new file mode"):
        section.new_file = True
    elif line.startswith("deleted file mode"):
        section.deleted_file = True
    elif line.startswith("rename from "):
        section.rename_from = _unquote(line[len("rename from "):])
    elif line.startswith("rename to "):
        section.rename_to = _unquote(line[len("rename to "):])
    elif line.startswith("copy from "):
        section.copy_from = _unquote(line[len("copy from "):])
    elif line.startswith("copy to "):
        section.copy_to = _unquote(line[len("copy to "):])
    elif line.startswith("similarity index "):
        section.similarity = int(line[len("similarity index "):].rstrip("%"))
    elif line.startswith("Binary files ") or line == "GIT binary patch":
        section.is_binary = True


def _parse_hunk(lines: list[str], start: int) -> tuple[Hunk, int]:
    match = _HUNK_RE.match(lines[start])
    if match is None:
        raise DiffParseError(f"malformed hunk header: {lines[start]!r}")
    old_start = int(match["old_start"])
    new_start = int(match["new_start"])
    old_count = int(match["old_count"]) if match["old_count"] is not None else 1
    new_count = int(match["new_count"]) if match["new_count"] is not None else 1
    old_left, new_left = old_count, new_count
    old_line, new_line = old_start, new_start
    added: list[int] = []
    deleted: list[int] = []
    i = start + 1
    while (old_left > 0 or new_left > 0) and i < len(lines):
        body = lines[i]
        marker = body[:1]
        if marker == "+" and new_left > 0:
            added.append(new_line)
            new_line += 1
            new_left -= 1
        elif marker == "-" and old_left > 0:
            deleted.append(old_line)
            old_line += 1
            old_left -= 1
        elif marker in (" ", "") and old_left > 0 and new_left > 0:
            old_line += 1
            new_line += 1
            old_left -= 1
            new_left -= 1
        elif marker != "\\":
            raise DiffParseError(f"unexpected line in hunk at line {i + 1}: {body!r}")
        i += 1
    if old_left > 0 or new_left > 0:
        raise DiffParseError(f"truncated hunk starting at line {start + 1}")
    while i < len(lines) and lines[i].startswith("\\"):
        i += 1
    hunk = Hunk(old_start, old_count, new_start, new_count, tuple(added), tuple(deleted))
    return hunk, i


def _is_file_header(lines: list[str], i: int) -> bool:
    return i + 1 < len(lines) and lines[i + 1].startswith("+++ ")


def _header_path(raw: str) -> str:
    raw = raw.split("\t", 1)[0]
    path = _unquote(raw)
    if path == _DEV_NULL:
        return path
    return validate_path(_strip_prefix(path))


def _side(header_path: str | None, git_path: str | None) -> str | None:
    if header_path is not None and header_path != _DEV_NULL:
        return header_path
    return git_path if header_path is None else None


def _split_git_header(rest: str) -> tuple[str | None, str | None]:
    if rest.startswith('"'):
        old, remainder = _take_quoted(rest)
        new = _unquote(remainder.strip())
    else:
        half = (len(rest) - 1) // 2
        if rest[half:half + 1] == " " and rest[2:half] == rest[half + 3:]:
            old, new = rest[:half], rest[half + 1:]
        elif ' "' in rest:
            old, quoted = rest.split(' "', 1)
            new = _unquote('"' + quoted)
        elif " b/" in rest:
            old, new = rest.rsplit(" b/", 1)
            new = "b/" + new
        else:
            raise DiffParseError(f"cannot split diff --git header: {rest!r}")
    return validate_path(_strip_prefix(old)), validate_path(_strip_prefix(new))


def _take_quoted(text: str) -> tuple[str, str]:
    i = 1
    while i < len(text):
        if text[i] == "\\":
            i += 2
            continue
        if text[i] == '"':
            return _unquote(text[: i + 1]), text[i + 1:]
        i += 1
    raise DiffParseError(f"unterminated quoted path: {text!r}")


def _unquote(raw: str) -> str:
    if len(raw) < 2 or not (raw.startswith('"') and raw.endswith('"')):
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
        nxt = body[i + 1: i + 2]
        if nxt in _ESCAPES:
            out.append(_ESCAPES[nxt])
            i += 2
        elif re.fullmatch(r"[0-7]{3}", body[i + 1: i + 4]):
            out.append(int(body[i + 1: i + 4], 8))
            i += 4
        else:
            raise DiffParseError(f"invalid escape in quoted path: {raw!r}")
    return out.decode("utf-8", errors="surrogateescape")


def _strip_prefix(path: str) -> str:
    if path.startswith(("a/", "b/")):
        return path[2:]
    return path


def _collapse(numbers) -> tuple[tuple[int, int], ...]:
    ranges: list[tuple[int, int]] = []
    for number in sorted(set(numbers)):
        if ranges and number == ranges[-1][1] + 1:
            ranges[-1] = (ranges[-1][0], number)
        else:
            ranges.append((number, number))
    return tuple(ranges)
