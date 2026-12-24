"""Unified-diff parser that reports per-file changes with exact line ranges.

``parse_unified_diff`` understands Git-style diffs (``diff --git`` headers,
``new``/``deleted file mode``, ``rename``/``copy`` metadata, ``Binary files``
markers and ``GIT binary patch`` payloads) as well as plain ``---``/``+++``
unified diffs.  Each file is returned as a :class:`FileChange` with a status of
``added``, ``modified``, ``deleted`` or ``renamed`` and the inclusive line
ranges that were added (new-file numbering) and deleted (old-file numbering).

Every path is validated fail-closed: absolute paths, drive-qualified paths and
paths containing ``..`` segments raise :class:`UnsafePathError`.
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
_ESCAPES = {"a": 7, "b": 8, "t": 9, "n": 10, "v": 11, "f": 12, "r": 13}

LineRange = tuple[int, int]


class DiffParseError(ValueError):
    """Raised when the diff text is structurally malformed."""


class UnsafePathError(ValueError):
    """Raised for absolute paths or paths escaping the repository root."""


def validate_repo_path(path: str) -> str:
    """Return ``path`` unchanged if it is a safe repository-relative path."""
    if not path:
        raise UnsafePathError("empty path in diff")
    if path.startswith(("/", "\\")) or _DRIVE_RE.match(path):
        raise UnsafePathError(f"absolute path in diff: {path!r}")
    if ".." in re.split(r"[/\\]", path):
        raise UnsafePathError(f"path escapes repository: {path!r}")
    return path


@dataclass(frozen=True)
class Hunk:
    """One ``@@`` hunk with the exact lines it added and deleted."""

    old_start: int
    old_count: int
    new_start: int
    new_count: int
    added: tuple[LineRange, ...] = ()
    deleted: tuple[LineRange, ...] = ()


@dataclass(frozen=True)
class FileChange:
    """A single file touched by the diff.

    ``path`` is the post-change location (the old location for deletions);
    ``old_path`` is the pre-change location and is ``None`` for added files.
    """

    path: str
    status: str
    old_path: str | None = None
    is_binary: bool = False
    hunks: tuple[Hunk, ...] = ()

    @property
    def added_lines(self) -> tuple[LineRange, ...]:
        return tuple(r for hunk in self.hunks for r in hunk.added)

    @property
    def deleted_lines(self) -> tuple[LineRange, ...]:
        return tuple(r for hunk in self.hunks for r in hunk.deleted)

    @property
    def paths(self) -> tuple[str, ...]:
        """Every repository path this change touches (old and new sides)."""
        if self.old_path is None or self.old_path == self.path:
            return (self.path,)
        return (self.old_path, self.path)


@dataclass
class _Section:
    old: str | None = None
    new: str | None = None
    old_seen: bool = False
    new_file: bool = False
    deleted_file: bool = False
    renamed: bool = False
    copied: bool = False
    is_binary: bool = False
    in_binary_patch: bool = False
    hunks: list[Hunk] = field(default_factory=list)

    def finish(self) -> FileChange:
        old = None if self.old == _DEV_NULL else self.old
        new = None if self.new == _DEV_NULL else self.new
        if old is None and new is None:
            raise DiffParseError("diff section without file paths")
        if new is None or self.deleted_file:
            status, path, old_path = DELETED, old or new, old or new
        elif old is None or self.new_file or self.copied:
            status, path, old_path = ADDED, new, None
        elif self.renamed or old != new:
            status, path, old_path = RENAMED, new, old
        else:
            status, path, old_path = MODIFIED, new, old
        validate_repo_path(path)
        if old_path is not None:
            validate_repo_path(old_path)
        return FileChange(
            path=path,
            status=status,
            old_path=old_path,
            is_binary=self.is_binary,
            hunks=tuple(self.hunks),
        )


def _unquote(raw: str) -> str:
    """Decode a Git C-style quoted path; unquoted paths drop any tab suffix."""
    if not (len(raw) >= 2 and raw[0] == raw[-1] == '"'):
        return raw.split("\t", 1)[0]
    out = bytearray()
    body = raw[1:-1]
    i = 0
    while i < len(body):
        ch = body[i]
        if ch != "\\":
            out += ch.encode("utf-8")
            i += 1
            continue
        nxt = body[i + 1 : i + 2]
        if nxt in _ESCAPES:
            out.append(_ESCAPES[nxt])
            i += 2
        elif nxt.isdigit():
            out.append(int(body[i + 1 : i + 4], 8))
            i += 4
        else:
            out += nxt.encode("utf-8")
            i += 2
    return out.decode("utf-8", errors="surrogateescape")


def _strip_prefix(path: str, prefix: str) -> str:
    if path == _DEV_NULL:
        return path
    return path[len(prefix) :] if path.startswith(prefix) else path


def _header_paths(rest: str) -> tuple[str, str] | None:
    """Split ``a/X b/Y`` from a ``diff --git`` line, preferring X == Y."""
    if rest.startswith('"'):
        match = re.match(r'^("(?:[^"\\]|\\.)*"|\S+) ("(?:[^"\\]|\\.)*"|\S+)$', rest)
        if not match:
            return None
        return _unquote(match.group(1)), _unquote(match.group(2))
    half = (len(rest) - 1) // 2
    if rest[half : half + 1] == " " and rest[:half][2:] == rest[half + 1 :][2:]:
        return rest[:half], rest[half + 1 :]
    old, sep, new = rest.partition(" b/")
    return (old, "b/" + new) if sep else None


def _to_ranges(lines: list[int]) -> tuple[LineRange, ...]:
    ranges: list[LineRange] = []
    for number in lines:
        if ranges and ranges[-1][1] == number - 1:
            ranges[-1] = (ranges[-1][0], number)
        else:
            ranges.append((number, number))
    return tuple(ranges)


def _read_hunk(header: str, lines: list[str], start: int) -> tuple[Hunk, int]:
    match = _HUNK_RE.match(header)
    if not match:
        raise DiffParseError(f"malformed hunk header: {header!r}")
    old_start = int(match["old_start"])
    new_start = int(match["new_start"])
    old_count = int(match["old_count"] or 1)
    new_count = int(match["new_count"] or 1)
    old_line, new_line = old_start, new_start
    old_left, new_left = old_count, new_count
    added: list[int] = []
    deleted: list[int] = []
    index = start
    while old_left or new_left:
        if index >= len(lines):
            raise DiffParseError(f"truncated hunk: {header!r}")
        line = lines[index]
        index += 1
        tag = line[:1]
        if tag == "\\":
            continue
        if tag == "+" and new_left:
            added.append(new_line)
            new_line += 1
            new_left -= 1
        elif tag == "-" and old_left:
            deleted.append(old_line)
            old_line += 1
            old_left -= 1
        elif tag in (" ", "") and old_left and new_left:
            old_line += 1
            new_line += 1
            old_left -= 1
            new_left -= 1
        else:
            raise DiffParseError(f"unexpected line in hunk {header!r}: {line!r}")
    while index < len(lines) and lines[index].startswith("\\"):
        index += 1
    hunk = Hunk(
        old_start=old_start,
        old_count=old_count,
        new_start=new_start,
        new_count=new_count,
        added=_to_ranges(added),
        deleted=_to_ranges(deleted),
    )
    return hunk, index


def parse_unified_diff(text: str) -> tuple[FileChange, ...]:
    """Parse ``text`` into file changes in the order they appear."""
    lines = text.splitlines()
    changes: list[FileChange] = []
    section: _Section | None = None
    index = 0

    def flush() -> None:
        if section is not None:
            changes.append(section.finish())

    while index < len(lines):
        line = lines[index]
        index += 1
        if line.startswith(_DIFF_GIT_PREFIX):
            flush()
            section = _Section()
            paths = _header_paths(line[len(_DIFF_GIT_PREFIX) :])
            if paths:
                section.old = _strip_prefix(paths[0], "a/")
                section.new = _strip_prefix(paths[1], "b/")
            continue
        if section is not None and section.in_binary_patch:
            continue
        if line.startswith("--- ") and (
            section is None or section.hunks or section.old_seen
        ):
            flush()
            section = _Section()
        if section is None:
            continue
        if line.startswith("--- "):
            section.old = _strip_prefix(_unquote(line[4:]), "a/")
            section.old_seen = True
        elif line.startswith("+++ "):
            section.new = _strip_prefix(_unquote(line[4:]), "b/")
        elif line.startswith("@@"):
            hunk, index = _read_hunk(line, lines, index)
            section.hunks.append(hunk)
        elif line.startswith("new file mode"):
            section.new_file = True
        elif line.startswith("deleted file mode"):
            section.deleted_file = True
        elif line.startswith("rename from "):
            section.old, section.renamed = _unquote(line[12:]), True
        elif line.startswith("rename to "):
            section.new, section.renamed = _unquote(line[10:]), True
        elif line.startswith("copy from "):
            section.old, section.copied = _unquote(line[10:]), True
        elif line.startswith("copy to "):
            section.new, section.copied = _unquote(line[8:]), True
        elif line == "GIT binary patch":
            section.is_binary = section.in_binary_patch = True
        elif match := _BINARY_RE.match(line):
            section.is_binary = True
            section.old = _strip_prefix(_unquote(match["old"]), "a/")
            section.new = _strip_prefix(_unquote(match["new"]), "b/")
    flush()
    return tuple(changes)
