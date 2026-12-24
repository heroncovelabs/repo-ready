"""Unified-diff parser producing per-file change records with exact line ranges.

The parser understands the unified-diff dialect emitted by Git (``diff --git``
headers, ``new file``/``deleted file`` modes, ``rename from``/``rename to``
metadata, C-style quoted paths, ``Binary files ... differ`` and
``GIT binary patch`` markers) as well as plain ``---``/``+++`` diffs.

Every path is validated fail-closed: absolute paths, Windows drive paths and
paths containing ``..`` segments raise :class:`PathTraversalError` instead of
being silently dropped.  Structurally broken input (malformed or truncated
hunks) raises :class:`DiffParseError`.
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


class PathTraversalError(DiffParseError):
    """Raised when a diff names an absolute path or one with ``..`` segments."""


@dataclass(frozen=True)
class Hunk:
    """One ``@@`` hunk with the exact line numbers it touches."""

    old_start: int
    old_count: int
    new_start: int
    new_count: int
    added_lines: tuple[int, ...] = ()
    removed_lines: tuple[int, ...] = ()

    @property
    def old_range(self) -> tuple[int, int] | None:
        """Inclusive ``(first, last)`` old-side lines, or ``None`` if empty."""
        if self.old_count == 0:
            return None
        return (self.old_start, self.old_start + self.old_count - 1)

    @property
    def new_range(self) -> tuple[int, int] | None:
        """Inclusive ``(first, last)`` new-side lines, or ``None`` if empty."""
        if self.new_count == 0:
            return None
        return (self.new_start, self.new_start + self.new_count - 1)


@dataclass(frozen=True)
class FileChange:
    """All changes the diff makes to a single file."""

    status: str
    old_path: str | None
    new_path: str | None
    hunks: tuple[Hunk, ...] = ()
    is_binary: bool = False

    @property
    def path(self) -> str:
        """The surviving path, or the removed path for deletions."""
        return self.new_path if self.new_path is not None else str(self.old_path)

    @property
    def paths(self) -> tuple[str, ...]:
        """Every distinct path this change touches (old side first)."""
        found = [p for p in (self.old_path, self.new_path) if p is not None]
        return tuple(dict.fromkeys(found))


def validate_path(path: str) -> str:
    """Return ``path`` if it is a safe repository-relative path.

    Raises :class:`PathTraversalError` for empty, absolute, drive-qualified,
    NUL-containing, or ``..``-containing paths.  Backslashes are treated as
    separators so Windows-style traversal is rejected too.
    """
    if not path or "\x00" in path:
        raise PathTraversalError(f"unsafe diff path: {path!r}")
    if path.startswith(("/", "\\")) or _DRIVE_RE.match(path):
        raise PathTraversalError(f"absolute diff path rejected: {path!r}")
    if ".." in re.split(r"[\\/]", path):
        raise PathTraversalError(f"path traversal rejected: {path!r}")
    return path


def _unquote(raw: str) -> str:
    """Decode a Git C-style quoted path (``"..."``) into text."""
    body = raw[1:-1]
    out = bytearray()
    i = 0
    while i < len(body):
        ch = body[i]
        if ch != "\\":
            out.extend(ch.encode("utf-8"))
            i += 1
            continue
        if i + 1 >= len(body):
            raise DiffParseError(f"dangling escape in quoted path: {raw!r}")
        nxt = body[i + 1]
        if nxt in _ESCAPES:
            out.append(_ESCAPES[nxt])
            i += 2
        elif body[i + 1 : i + 4].isdigit() and len(body[i + 1 : i + 4]) == 3:
            out.append(int(body[i + 1 : i + 4], 8) & 0xFF)
            i += 4
        else:
            raise DiffParseError(f"unknown escape in quoted path: {raw!r}")
    return out.decode("utf-8", errors="surrogateescape")


def _strip_prefix(path: str, prefix: str) -> str:
    return path[len(prefix) :] if path.startswith(prefix) else path


def _header_path(raw: str, prefix: str) -> str | None:
    """Decode a ``---``/``+++`` operand; ``None`` stands for ``/dev/null``."""
    raw = raw.rstrip("\r\n")
    if raw.startswith('"'):
        end = raw.rfind('"')
        if end <= 0:
            raise DiffParseError(f"unterminated quoted path: {raw!r}")
        text = _unquote(raw[: end + 1])
    else:
        # Plain diffs append "\t<timestamp>" after the file name.
        text = raw.split("\t", 1)[0]
    if text == _DEV_NULL:
        return None
    return validate_path(_strip_prefix(text, prefix))


def _git_header_paths(rest: str) -> tuple[str | None, str | None]:
    """Best-effort split of the ``diff --git a/X b/Y`` operands."""
    if rest.startswith('"'):
        end = rest.index('"', 1)
        while rest[end - 1] == "\\":
            end = rest.index('"', end + 1)
        old_raw, new_raw = rest[: end + 1], rest[end + 2 :]
    elif rest.endswith('"'):
        start = rest.rindex(' "')
        old_raw, new_raw = rest[:start], rest[start + 1 :]
    else:
        half = (len(rest) - 1) // 2
        if len(rest) % 2 == 1 and rest[half] == " " and (
            _strip_prefix(rest[:half], "a/") == _strip_prefix(rest[half + 1 :], "b/")
        ):
            old_raw, new_raw = rest[:half], rest[half + 1 :]
        elif " b/" in rest:
            old_raw, new_raw = rest.split(" b/", 1)
            new_raw = "b/" + new_raw
        else:
            return None, None
    return _header_path(old_raw, "a/"), _header_path(new_raw, "b/")


@dataclass
class _Section:
    """Mutable accumulator for one file while parsing."""

    git_old: str | None = None
    git_new: str | None = None
    minus: str | None = None
    plus: str | None = None
    saw_minus: bool = False
    saw_plus: bool = False
    rename_from: str | None = None
    rename_to: str | None = None
    new_file: bool = False
    deleted_file: bool = False
    is_binary: bool = False
    hunks: list[Hunk] = field(default_factory=list)

    def finish(self) -> FileChange:
        old = self.rename_from or (self.minus if self.saw_minus else self.git_old)
        new = self.rename_to or (self.plus if self.saw_plus else self.git_new)
        if self.saw_minus and self.minus is None:
            self.new_file = True
        if self.saw_plus and self.plus is None:
            self.deleted_file = True
        if self.new_file:
            status, old = ADDED, None
        elif self.deleted_file:
            status, new = DELETED, None
        elif old is not None and new is not None and old != new:
            status = RENAMED
        else:
            status = MODIFIED
        if old is None and new is None:
            raise DiffParseError("diff section names no file")
        return FileChange(
            status=status,
            old_path=old,
            new_path=new,
            hunks=tuple(self.hunks),
            is_binary=self.is_binary,
        )


def _parse_hunk_header(line: str) -> tuple[int, int, int, int]:
    match = _HUNK_RE.match(line)
    if match is None:
        raise DiffParseError(f"malformed hunk header: {line!r}")
    old_count = match.group("old_count")
    new_count = match.group("new_count")
    return (
        int(match.group("old_start")),
        1 if old_count is None else int(old_count),
        int(match.group("new_start")),
        1 if new_count is None else int(new_count),
    )


def parse_unified_diff(text: str) -> list[FileChange]:
    """Parse ``text`` into one :class:`FileChange` per file, in diff order."""
    changes: list[FileChange] = []
    section: _Section | None = None
    lines = text.splitlines()
    i = 0

    def close() -> None:
        if section is not None:
            changes.append(section.finish())

    while i < len(lines):
        line = lines[i]
        if line.startswith(_DIFF_GIT_PREFIX):
            close()
            section = _Section()
            section.git_old, section.git_new = _git_header_paths(
                line[len(_DIFF_GIT_PREFIX) :]
            )
        elif line.startswith("--- ") and (
            section is None or section.saw_minus or section.hunks
        ):
            # Plain (non-git) diff: every "---" outside a hunk opens a file.
            close()
            section = _Section(minus=_header_path(line[4:], "a/"), saw_minus=True)
        elif section is None:
            pass  # Preamble such as a commit message.
        elif line.startswith("--- "):
            section.minus, section.saw_minus = _header_path(line[4:], "a/"), True
        elif line.startswith("+++ "):
            section.plus, section.saw_plus = _header_path(line[4:], "b/"), True
        elif line.startswith("new file mode"):
            section.new_file = True
        elif line.startswith("deleted file mode"):
            section.deleted_file = True
        elif line.startswith("rename from "):
            section.rename_from = _header_path(line[12:], "")
        elif line.startswith("rename to "):
            section.rename_to = _header_path(line[10:], "")
        elif line.startswith("Binary files ") or line == "GIT binary patch":
            section.is_binary = True
        elif line.startswith("@@"):
            if not (section.saw_minus and section.saw_plus):
                raise DiffParseError(f"hunk before file headers: {line!r}")
            hunk, i = _read_hunk(lines, i)
            section.hunks.append(hunk)
            continue
        i += 1
    close()
    return changes


def _read_hunk(lines: list[str], start: int) -> tuple[Hunk, int]:
    """Read the hunk at ``lines[start]``; return it and the next line index."""
    old_start, old_count, new_start, new_count = _parse_hunk_header(lines[start])
    old_no, new_no = old_start, new_start
    old_left, new_left = old_count, new_count
    added: list[int] = []
    removed: list[int] = []
    i = start + 1
    while i < len(lines) and (old_left > 0 or new_left > 0):
        line = lines[i]
        tag = line[:1]
        if tag in (" ", "") and old_left > 0 and new_left > 0:
            old_no, new_no = old_no + 1, new_no + 1
            old_left, new_left = old_left - 1, new_left - 1
        elif tag == "-" and old_left > 0:
            removed.append(old_no)
            old_no, old_left = old_no + 1, old_left - 1
        elif tag == "+" and new_left > 0:
            added.append(new_no)
            new_no, new_left = new_no + 1, new_left - 1
        elif tag != "\\":
            raise DiffParseError(f"unexpected line in hunk: {line!r}")
        i += 1
    if old_left or new_left:
        raise DiffParseError(f"truncated hunk: {lines[start]!r}")
    while i < len(lines) and lines[i].startswith("\\"):
        i += 1  # "\ No newline at end of file" after the final line.
    hunk = Hunk(
        old_start=old_start,
        old_count=old_count,
        new_start=new_start,
        new_count=new_count,
        added_lines=tuple(added),
        removed_lines=tuple(removed),
    )
    return hunk, i
