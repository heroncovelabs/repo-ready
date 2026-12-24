"""Unified-diff parser that extracts per-file changes with exact line ranges.

The parser understands the unified-diff dialect emitted by Git (``diff --git``
headers, ``new``/``deleted file mode``, ``rename from``/``rename to``, binary
markers, C-style quoted paths) as well as plain ``---``/``+++`` diffs.  Every
file is classified as ``added``, ``modified``, ``deleted`` or ``renamed`` and
carries its hunks with the exact old/new line numbers that were touched.

Paths are validated fail-closed: absolute paths and paths containing ``..``
segments raise :class:`PathTraversalError` instead of being silently skipped.
"""

from __future__ import annotations

import codecs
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
    """Raised when the diff text is malformed or truncated."""


class PathTraversalError(ValueError):
    """Raised when a diff names a file outside the repository root."""


@dataclass(frozen=True)
class Hunk:
    """One ``@@`` hunk with the exact line numbers it adds and removes."""

    old_start: int
    old_count: int
    new_start: int
    new_count: int
    added_lines: tuple[int, ...] = ()
    deleted_lines: tuple[int, ...] = ()

    @property
    def old_range(self) -> tuple[int, int]:
        """Inclusive ``(first, last)`` old-side lines; empty hunks give ``(start, start - 1)``."""
        return (self.old_start, self.old_start + self.old_count - 1)

    @property
    def new_range(self) -> tuple[int, int]:
        """Inclusive ``(first, last)`` new-side lines; empty hunks give ``(start, start - 1)``."""
        return (self.new_start, self.new_start + self.new_count - 1)


@dataclass(frozen=True)
class FileChange:
    """A single file touched by the diff."""

    path: str
    status: str
    old_path: str | None = None
    is_binary: bool = False
    similarity: int | None = None
    hunks: tuple[Hunk, ...] = ()

    @property
    def touched_paths(self) -> tuple[str, ...]:
        """Every repository path affected: both sides of a rename."""
        if self.old_path is not None and self.old_path != self.path:
            return (self.old_path, self.path)
        return (self.path,)


def validate_path(path: str) -> str:
    """Return *path* if it is a safe repository-relative POSIX path.

    Raises :class:`PathTraversalError` for empty, absolute, drive-qualified,
    NUL-containing or ``..``-escaping paths.
    """
    if not path or "\x00" in path:
        raise PathTraversalError(f"invalid path in diff: {path!r}")
    if path.startswith(("/", "\\")) or _DRIVE_RE.match(path):
        raise PathTraversalError(f"absolute path in diff: {path!r}")
    segments = re.split(r"[\\/]", path)
    if ".." in segments:
        raise PathTraversalError(f"path traversal in diff: {path!r}")
    return path


def _unquote(token: str) -> str:
    if len(token) >= 2 and token[0] == token[-1] == '"':
        raw = codecs.escape_decode(token[1:-1].encode("utf-8"))[0]
        return raw.decode("utf-8", errors="surrogateescape")
    return token


def _strip_prefix(token: str, prefix: str) -> str | None:
    """Turn a ``---``/``+++`` token into a repo path, or ``None`` for /dev/null."""
    token = _unquote(token.split("\t", 1)[0].rstrip())
    if token == _DEV_NULL:
        return None
    if token.startswith(prefix):
        token = token[len(prefix):]
    return validate_path(token)


def _split_git_header(rest: str) -> tuple[str, str]:
    """Split the ``a/... b/...`` part of a ``diff --git`` line."""
    if rest.startswith('"'):
        end = rest.index('"', 1)
        while rest[end - 1] == "\\":
            end = rest.index('"', end + 1)
        old, new = rest[: end + 1], rest[end + 1:].strip()
        return _unquote(old), _unquote(new)
    # Prefer the split where both halves name the same path (unrenamed file).
    candidates = [m.start() for m in re.finditer(r" b/", rest)]
    for idx in candidates:
        old, new = rest[:idx], rest[idx + 1:]
        if old[2:] == new[2:]:
            return old, new
    if candidates:
        idx = candidates[0]
        return rest[:idx], _unquote(rest[idx + 1:])
    raise DiffParseError(f"malformed diff --git header: {rest!r}")


@dataclass
class _Section:
    header_old: str | None = None
    header_new: str | None = None
    minus: str | None = None
    plus: str | None = None
    minus_seen: bool = False
    plus_seen: bool = False
    rename_from: str | None = None
    rename_to: str | None = None
    new_file: bool = False
    deleted_file: bool = False
    is_binary: bool = False
    similarity: int | None = None
    hunks: list[Hunk] = field(default_factory=list)

    def finish(self) -> FileChange:
        old = self.rename_from if self.rename_from is not None else (
            self.minus if self.minus_seen else self.header_old
        )
        new = self.rename_to if self.rename_to is not None else (
            self.plus if self.plus_seen else self.header_new
        )
        if self.deleted_file or (self.plus_seen and self.plus is None):
            status, path, old_path = DELETED, old, None
        elif self.new_file or (self.minus_seen and self.minus is None):
            status, path, old_path = ADDED, new, None
        elif old is not None and new is not None and old != new:
            status, path, old_path = RENAMED, new, old
        else:
            status, path, old_path = MODIFIED, new if new is not None else old, None
        if path is None:
            raise DiffParseError("file section without a resolvable path")
        return FileChange(
            path=validate_path(path),
            status=status,
            old_path=validate_path(old_path) if old_path is not None else None,
            is_binary=self.is_binary,
            similarity=self.similarity,
            hunks=tuple(self.hunks),
        )


def _parse_hunk(header: re.Match[str], lines: list[str], pos: int) -> tuple[Hunk, int]:
    old_start = int(header["old_start"])
    new_start = int(header["new_start"])
    old_count = int(header["old_count"]) if header["old_count"] is not None else 1
    new_count = int(header["new_count"]) if header["new_count"] is not None else 1
    old_line, new_line = old_start, new_start
    old_left, new_left = old_count, new_count
    added: list[int] = []
    deleted: list[int] = []
    while old_left > 0 or new_left > 0:
        if pos >= len(lines):
            raise DiffParseError(f"truncated hunk starting at old line {old_start}")
        line = lines[pos]
        pos += 1
        marker = line[:1]
        if marker == "\\":
            continue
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
        else:
            raise DiffParseError(f"unexpected line in hunk: {line!r}")
    while pos < len(lines) and lines[pos].startswith("\\"):
        pos += 1
    hunk = Hunk(old_start, old_count, new_start, new_count, tuple(added), tuple(deleted))
    return hunk, pos


def parse_unified_diff(text: str) -> tuple[FileChange, ...]:
    """Parse *text* into one :class:`FileChange` per file, in diff order."""
    lines = text.splitlines()
    changes: list[FileChange] = []
    section: _Section | None = None
    pos = 0

    def flush() -> None:
        if section is not None:
            changes.append(section.finish())

    while pos < len(lines):
        line = lines[pos]
        pos += 1
        if line.startswith(_DIFF_GIT_PREFIX):
            flush()
            old, new = _split_git_header(line[len(_DIFF_GIT_PREFIX):])
            section = _Section(
                header_old=_strip_prefix(old, "a/"),
                header_new=_strip_prefix(new, "b/"),
            )
            continue
        if line.startswith("--- ") and (section is None or section.minus_seen or section.hunks):
            # Plain (non-git) diffs start a new file at each ``---`` header.
            flush()
            section = _Section()
        if section is None:
            continue
        if line.startswith("--- "):
            section.minus, section.minus_seen = _strip_prefix(line[4:], "a/"), True
        elif line.startswith("+++ "):
            section.plus, section.plus_seen = _strip_prefix(line[4:], "b/"), True
        elif line.startswith("new file mode"):
            section.new_file = True
        elif line.startswith("deleted file mode"):
            section.deleted_file = True
        elif line.startswith("rename from "):
            section.rename_from = validate_path(_unquote(line[len("rename from "):]))
        elif line.startswith("rename to "):
            section.rename_to = validate_path(_unquote(line[len("rename to "):]))
        elif line.startswith("similarity index "):
            section.similarity = int(line[len("similarity index "):].rstrip("%"))
        elif line == "GIT binary patch" or _BINARY_RE.match(line):
            section.is_binary = True
        elif match := _HUNK_RE.match(line):
            hunk, pos = _parse_hunk(match, lines, pos)
            section.hunks.append(hunk)
    flush()
    return tuple(changes)
