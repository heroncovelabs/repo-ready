"""Unified-diff parser that reports changed files with exact line ranges.

The parser understands the unified-diff dialect emitted by Git (``diff --git``
headers, ``new file``/``deleted file`` modes, ``rename from``/``rename to``
metadata, binary markers and C-style quoted paths) as well as plain
``diff -u`` output that only carries ``---``/``+++`` headers.

Each file becomes a :class:`FileChange` with a status of ``added``,
``modified``, ``deleted`` or ``renamed`` and the hunks that touched it.  Hunk
bodies are walked line by line so that ``added_lines``/``removed_lines`` hold
the exact new-side/old-side line numbers rather than the context-padded hunk
header ranges.

Paths are validated fail-closed: any absolute path or path containing a ``..``
segment raises :class:`PathTraversalError` instead of being silently skipped.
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
_ESCAPES = {"a": "\a", "b": "\b", "t": "\t", "n": "\n", "v": "\v",
            "f": "\f", "r": "\r", "\\": "\\", '"': '"'}


class DiffParseError(ValueError):
    """Raised when the diff text is structurally malformed."""


class PathTraversalError(ValueError):
    """Raised when a diff names an absolute path or one escaping the repo."""


def validate_path(path: str) -> str:
    """Return ``path`` if it is a safe repository-relative POSIX path.

    Raises :class:`PathTraversalError` for empty paths, absolute paths
    (POSIX, UNC or Windows drive) and any path with a ``..`` segment.
    """
    if not path:
        raise PathTraversalError("empty path in diff")
    normalized = path.replace("\\", "/")
    if normalized.startswith("/") or _DRIVE_RE.match(normalized):
        raise PathTraversalError(f"absolute path rejected: {path!r}")
    if ".." in normalized.split("/"):
        raise PathTraversalError(f"path traversal rejected: {path!r}")
    return path


def _collapse(lines: tuple[int, ...]) -> tuple[tuple[int, int], ...]:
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
    """One ``@@`` hunk with the exact line numbers it added and removed."""

    old_start: int
    old_count: int
    new_start: int
    new_count: int
    added_lines: tuple[int, ...] = ()
    removed_lines: tuple[int, ...] = ()

    @property
    def added_ranges(self) -> tuple[tuple[int, int], ...]:
        return _collapse(self.added_lines)

    @property
    def removed_ranges(self) -> tuple[tuple[int, int], ...]:
        return _collapse(self.removed_lines)


@dataclass(frozen=True)
class FileChange:
    """A single file's change.

    ``path`` is the new-side path, or the old path for deletions.
    ``old_path`` is the pre-image path (``None`` for added files).
    """

    path: str
    status: str
    old_path: str | None = None
    is_binary: bool = False
    hunks: tuple[Hunk, ...] = ()

    @property
    def added_ranges(self) -> tuple[tuple[int, int], ...]:
        return _collapse(tuple(n for h in self.hunks for n in h.added_lines))

    @property
    def removed_ranges(self) -> tuple[tuple[int, int], ...]:
        return _collapse(tuple(n for h in self.hunks for n in h.removed_lines))

    @property
    def touched_paths(self) -> tuple[str, ...]:
        """Every path affected by the change (both sides of a rename)."""
        if self.status == RENAMED and self.old_path is not None:
            return (self.old_path, self.path)
        return (self.path,)


@dataclass
class _Section:
    header_old: str | None = None
    header_new: str | None = None
    minus: str | None = None
    plus: str | None = None
    rename_from: str | None = None
    rename_to: str | None = None
    new_mode: bool = False
    deleted_mode: bool = False
    binary: bool = False
    hunks: list[Hunk] = field(default_factory=list)


def _unquote(raw: str) -> str:
    """Decode a Git C-style quoted path; unquoted paths pass through."""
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
            out.extend(_ESCAPES[nxt].encode("utf-8"))
            i += 2
        elif re.fullmatch(r"[0-7]{3}", body[i + 1 : i + 4]):
            out.append(int(body[i + 1 : i + 4], 8))
            i += 4
        else:
            raise DiffParseError(f"invalid escape in quoted path: {raw!r}")
    return out.decode("utf-8", errors="replace")


def _strip_side(raw: str, prefix: str) -> str:
    """Normalise a header path: unquote, drop timestamps and ``a/``/``b/``."""
    raw = raw.split("\t", 1)[0].rstrip()
    path = _unquote(raw)
    if path == _DEV_NULL:
        return _DEV_NULL
    if path.startswith(prefix):
        path = path[len(prefix):]
    return path


def _parse_git_header(rest: str) -> tuple[str | None, str | None]:
    if rest.startswith('"'):
        match = re.match(r'^("(?:[^"\\]|\\.)*") (.+)$', rest)
    else:
        match = re.match(r"^(a/.+?) (b/.+|\".+)$", rest)
    if not match:
        return None, None
    return _strip_side(match.group(1), "a/"), _strip_side(match.group(2), "b/")


def _finish(section: _Section) -> FileChange:
    old = section.rename_from or section.minus or section.header_old
    new = section.rename_to or section.plus or section.header_new
    if section.deleted_mode or new == _DEV_NULL:
        status = DELETED
    elif section.new_mode or old == _DEV_NULL:
        status = ADDED
    elif section.rename_from is not None or (
        old is not None and new is not None and old != new
    ):
        status = RENAMED
    else:
        status = MODIFIED

    if status == DELETED:
        path, old_path = old, old
    elif status == ADDED:
        path, old_path = new, None
    else:
        path, old_path = new, old
    if path is None or path == _DEV_NULL:
        raise DiffParseError("file section without a usable path")
    validate_path(path)
    if old_path is not None:
        validate_path(old_path)
    return FileChange(
        path=path,
        status=status,
        old_path=old_path,
        is_binary=section.binary,
        hunks=tuple(section.hunks),
    )


def _read_hunk(lines: list[str], index: int, match: re.Match[str]) -> tuple[Hunk, int]:
    """Consume a hunk body starting after its header; return the next index."""
    old_start = int(match["old_start"])
    new_start = int(match["new_start"])
    old_count = int(match["old_count"] if match["old_count"] is not None else 1)
    new_count = int(match["new_count"] if match["new_count"] is not None else 1)
    old_line, new_line = old_start, new_start
    old_left, new_left = old_count, new_count
    added: list[int] = []
    removed: list[int] = []
    while old_left > 0 or new_left > 0:
        if index >= len(lines):
            raise DiffParseError(f"truncated hunk at line {index}")
        line = lines[index]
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
            raise DiffParseError(f"unexpected line in hunk at line {index + 1}: {line!r}")
        index += 1
    while index < len(lines) and lines[index].startswith("\\"):
        index += 1
    hunk = Hunk(old_start, old_count, new_start, new_count, tuple(added), tuple(removed))
    return hunk, index


def parse_unified_diff(text: str) -> list[FileChange]:
    """Parse unified diff ``text`` into :class:`FileChange` records in order."""
    lines = text.splitlines()
    changes: list[FileChange] = []
    section: _Section | None = None
    index = 0
    while index < len(lines):
        line = lines[index]
        if line.startswith(_DIFF_GIT_PREFIX):
            if section is not None:
                changes.append(_finish(section))
            section = _Section()
            section.header_old, section.header_new = _parse_git_header(
                line[len(_DIFF_GIT_PREFIX):]
            )
        elif line.startswith("--- ") and (
            section is None or section.hunks or section.plus is not None
        ):
            # Plain ``diff -u`` output: a new file starts at its ``---`` header.
            if section is not None:
                changes.append(_finish(section))
            section = _Section(minus=_strip_side(line[4:], "a/"))
        elif section is None:
            pass  # Preamble such as a commit message.
        elif line.startswith("--- "):
            section.minus = _strip_side(line[4:], "a/")
        elif line.startswith("+++ "):
            section.plus = _strip_side(line[4:], "b/")
        elif line.startswith("new file mode"):
            section.new_mode = True
        elif line.startswith("deleted file mode"):
            section.deleted_mode = True
        elif line.startswith("rename from "):
            section.rename_from = _unquote(line[len("rename from "):])
        elif line.startswith("rename to "):
            section.rename_to = _unquote(line[len("rename to "):])
        elif line == "GIT binary patch":
            section.binary = True
        elif match := _BINARY_RE.match(line):
            section.binary = True
            section.minus = _strip_side(match["old"], "a/")
            section.plus = _strip_side(match["new"], "b/")
        elif match := _HUNK_RE.match(line):
            hunk, index = _read_hunk(lines, index + 1, match)
            section.hunks.append(hunk)
            continue
        index += 1
    if section is not None:
        changes.append(_finish(section))
    return changes
