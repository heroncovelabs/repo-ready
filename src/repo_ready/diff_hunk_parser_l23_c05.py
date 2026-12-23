"""Unified-diff parser producing per-file change records with exact line ranges.

The parser understands the unified-diff syntax emitted by Git (``diff --git``
headers, ``new``/``deleted file mode``, ``rename``/``copy`` metadata, binary
markers and C-style quoted paths) as well as plain ``---``/``+++`` diffs.

Every file is classified as ``added``, ``modified``, ``deleted`` or
``renamed``.  Hunk bodies are walked line by line so that each hunk reports the
exact old-side line numbers it removed and the new-side line numbers it added.

Paths are validated fail-closed: any absolute path or ``..`` segment raises
:class:`PathTraversalError` instead of being silently skipped.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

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
_WINDOWS_DRIVE_RE = re.compile(r"^[A-Za-z]:")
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
    """Raised when the diff text is structurally malformed."""


class PathTraversalError(ValueError):
    """Raised when a diff names an absolute path or one with ``..`` segments."""


@dataclass(frozen=True)
class Hunk:
    """One ``@@`` hunk with its header ranges and exact touched line numbers."""

    old_start: int
    old_count: int
    new_start: int
    new_count: int
    removed_lines: tuple[int, ...] = ()
    added_lines: tuple[int, ...] = ()

    @property
    def old_range(self) -> range:
        return range(self.old_start, self.old_start + self.old_count)

    @property
    def new_range(self) -> range:
        return range(self.new_start, self.new_start + self.new_count)


@dataclass(frozen=True)
class FileChange:
    """A single file's change; ``old_path``/``new_path`` is ``None`` when absent."""

    status: str
    old_path: str | None
    new_path: str | None
    hunks: tuple[Hunk, ...] = ()
    is_binary: bool = False

    @property
    def path(self) -> str:
        """The path the file lives at after the change (old path if deleted)."""
        return self.new_path if self.new_path is not None else self.old_path  # type: ignore[return-value]

    @property
    def paths(self) -> tuple[str, ...]:
        """Every distinct repository path touched by this change."""
        return tuple(
            dict.fromkeys(p for p in (self.old_path, self.new_path) if p is not None)
        )


def validate_path(path: str) -> str:
    """Return ``path`` if it is a safe repository-relative path, else raise."""
    if not path or "\x00" in path:
        raise PathTraversalError(f"invalid diff path: {path!r}")
    if path.startswith(("/", "\\")) or _WINDOWS_DRIVE_RE.match(path):
        raise PathTraversalError(f"absolute path in diff: {path!r}")
    if ".." in re.split(r"[\\/]", path):
        raise PathTraversalError(f"path traversal segment in diff: {path!r}")
    return path


def parse_unified_diff(text: str) -> tuple[FileChange, ...]:
    """Parse ``text`` into one :class:`FileChange` per file, in diff order."""
    changes: list[FileChange] = []
    lines = text.splitlines()
    index = 0
    while index < len(lines):
        line = lines[index]
        if line.startswith(_DIFF_GIT_PREFIX) or (
            line.startswith("--- ")
            and index + 1 < len(lines)
            and lines[index + 1].startswith("+++ ")
        ):
            section = _Section()
            index = section.consume(lines, index)
            changes.append(section.build())
        else:
            index += 1
    return tuple(changes)


class _Section:
    """Mutable accumulator for one file's worth of diff lines."""

    def __init__(self) -> None:
        self.header_old: str | None = None
        self.header_new: str | None = None
        self.minus: str | None = None
        self.plus: str | None = None
        self.rename_from: str | None = None
        self.rename_to: str | None = None
        self.copy_to: str | None = None
        self.new_file = False
        self.deleted_file = False
        self.is_binary = False
        self.hunks: list[Hunk] = []

    def consume(self, lines: list[str], index: int) -> int:
        first = lines[index]
        if first.startswith(_DIFF_GIT_PREFIX):
            self.header_old, self.header_new = _split_git_header(
                first[len(_DIFF_GIT_PREFIX) :]
            )
            index += 1
        while index < len(lines):
            line = lines[index]
            if line.startswith(_DIFF_GIT_PREFIX):
                break
            if line.startswith("--- ") and self.minus is None and not self.hunks:
                self.minus = _strip_prefix(_header_path(line[4:]), "a/")
            elif line.startswith("--- ") and index + 1 < len(lines) and lines[
                index + 1
            ].startswith("+++ "):
                break
            elif line.startswith("+++ ") and self.plus is None and not self.hunks:
                self.plus = _strip_prefix(_header_path(line[4:]), "b/")
            elif line.startswith("@@"):
                index = self._consume_hunk(lines, index)
                continue
            else:
                self._consume_metadata(line)
            index += 1
        return index

    def _consume_metadata(self, line: str) -> None:
        if line.startswith("new file mode"):
            self.new_file = True
        elif line.startswith("deleted file mode"):
            self.deleted_file = True
        elif line.startswith("rename from "):
            self.rename_from = _unquote(line[len("rename from ") :])
        elif line.startswith("rename to "):
            self.rename_to = _unquote(line[len("rename to ") :])
        elif line.startswith("copy to "):
            self.copy_to = _unquote(line[len("copy to ") :])
        elif line == "GIT binary patch":
            self.is_binary = True
        else:
            match = _BINARY_RE.match(line)
            if match:
                self.is_binary = True
                if self.minus is None:
                    self.minus = _strip_prefix(_unquote(match["old"]), "a/")
                if self.plus is None:
                    self.plus = _strip_prefix(_unquote(match["new"]), "b/")

    def _consume_hunk(self, lines: list[str], index: int) -> int:
        match = _HUNK_RE.match(lines[index])
        if not match:
            raise DiffParseError(f"malformed hunk header: {lines[index]!r}")
        old_start = int(match["old_start"])
        new_start = int(match["new_start"])
        old_count = int(match["old_count"]) if match["old_count"] is not None else 1
        new_count = int(match["new_count"]) if match["new_count"] is not None else 1
        old_line, new_line = old_start, new_start
        old_left, new_left = old_count, new_count
        removed: list[int] = []
        added: list[int] = []
        index += 1
        while index < len(lines) and (old_left > 0 or new_left > 0):
            body = lines[index]
            marker = body[:1]
            if marker == "-" and old_left > 0:
                removed.append(old_line)
                old_line += 1
                old_left -= 1
            elif marker == "+" and new_left > 0:
                added.append(new_line)
                new_line += 1
                new_left -= 1
            elif marker in (" ", "") and old_left > 0 and new_left > 0:
                old_line += 1
                new_line += 1
                old_left -= 1
                new_left -= 1
            elif marker != "\\":
                raise DiffParseError(f"unexpected line in hunk: {body!r}")
            index += 1
        if old_left or new_left:
            raise DiffParseError("truncated hunk: diff ended before hunk body")
        while index < len(lines) and lines[index].startswith("\\"):
            index += 1
        self.hunks.append(
            Hunk(
                old_start=old_start,
                old_count=old_count,
                new_start=new_start,
                new_count=new_count,
                removed_lines=tuple(removed),
                added_lines=tuple(added),
            )
        )
        return index

    def build(self) -> FileChange:
        old = self.rename_from or self.minus or self.header_old
        new = self.rename_to or self.copy_to or self.plus or self.header_new
        if self.new_file or old == _DEV_NULL or self.copy_to is not None:
            status, old = ADDED, None
        elif self.deleted_file or new == _DEV_NULL:
            status, new = DELETED, None
        elif self.rename_to is not None or (
            old is not None and new is not None and old != new
        ):
            status = RENAMED
        else:
            status = MODIFIED
        if old is None and new is None:
            raise DiffParseError("diff section names no file")
        return FileChange(
            status=status,
            old_path=validate_path(old) if old is not None else None,
            new_path=validate_path(new) if new is not None else None,
            hunks=tuple(self.hunks),
            is_binary=self.is_binary,
        )


def _split_git_header(rest: str) -> tuple[str | None, str | None]:
    """Split ``a/<old> b/<new>`` from a ``diff --git`` line."""
    if rest.startswith('"'):
        old, remainder = _take_quoted(rest)
        return _strip_prefix(old, "a/"), _strip_prefix(_unquote(remainder.strip()), "b/")
    candidates = [m.start() for m in re.finditer(" b/", rest)]
    if not candidates:
        return None, None
    # Prefer the split where both sides name the same file (no rename).
    split = next(
        (pos for pos in candidates if rest[2:pos] == rest[pos + 3 :]), candidates[0]
    )
    return _strip_prefix(rest[:split], "a/"), _strip_prefix(rest[split + 1 :], "b/")


def _header_path(value: str) -> str:
    """Path from a ``---``/``+++`` line, dropping any tab-separated timestamp."""
    if value.startswith('"'):
        return _take_quoted(value)[0]
    return value.split("\t", 1)[0].rstrip()


def _strip_prefix(path: str, prefix: str) -> str:
    return path[len(prefix) :] if path.startswith(prefix) else path


def _unquote(value: str) -> str:
    return _take_quoted(value)[0] if value.startswith('"') else value


def _take_quoted(value: str) -> tuple[str, str]:
    """Decode a C-style quoted string; return it and the unconsumed remainder."""
    out = bytearray()
    index = 1
    while index < len(value):
        char = value[index]
        if char == '"':
            return out.decode("utf-8", errors="surrogateescape"), value[index + 1 :]
        if char == "\\" and index + 1 < len(value):
            nxt = value[index + 1]
            octal = value[index + 1 : index + 4]
            if len(octal) == 3 and all(c in "01234567" for c in octal):
                out.append(int(octal, 8))
                index += 4
                continue
            if nxt in _ESCAPES:
                out.append(_ESCAPES[nxt])
                index += 2
                continue
        out.extend(char.encode("utf-8"))
        index += 1
    raise DiffParseError(f"unterminated quoted path: {value!r}")
