"""Parse Git-style unified diffs into per-file changes with exact hunk ranges.

The parser understands ``diff --git`` sections (including ``new file``,
``deleted file``, ``rename from``/``rename to`` and ``copy`` metadata, binary
markers and C-style quoted paths) as well as plain ``---``/``+++`` unified
diffs.  Every hunk records its header ranges plus the exact line numbers that
were added (new side) and removed (old side).

All paths are validated fail-closed: absolute paths, Windows drive paths and
any ``..`` segment raise :class:`PathTraversalError` instead of being skipped.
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
    r"\+(?P<new_start>\d+)(?:,(?P<new_count>\d+))? @@(?P<section>.*)$"
)
_DRIVE_RE = re.compile(r"^[A-Za-z]:")
_ESCAPES = {"a": 7, "b": 8, "t": 9, "n": 10, "v": 11, "f": 12, "r": 13, "\\": 92, '"': 34}


class DiffParseError(ValueError):
    """Raised when the diff text is structurally malformed."""


class PathTraversalError(DiffParseError):
    """Raised for absolute paths or paths containing ``..`` segments."""


def validate_repo_path(path: str) -> str:
    """Return ``path`` if it is a safe repository-relative POSIX path."""
    if not path or "\x00" in path:
        raise PathTraversalError(f"invalid path: {path!r}")
    if path.startswith(("/", "\\")) or _DRIVE_RE.match(path):
        raise PathTraversalError(f"absolute path rejected: {path!r}")
    if ".." in re.split(r"[/\\]", path):
        raise PathTraversalError(f"path traversal rejected: {path!r}")
    return path


@dataclass(frozen=True)
class Hunk:
    """One ``@@`` hunk with header ranges and exact changed line numbers."""

    old_start: int
    old_count: int
    new_start: int
    new_count: int
    section: str = ""
    added_lines: tuple[int, ...] = ()
    removed_lines: tuple[int, ...] = ()

    @property
    def old_range(self) -> tuple[int, int] | None:
        """Inclusive old-side line range, or ``None`` for an empty side."""
        if self.old_count == 0:
            return None
        return (self.old_start, self.old_start + self.old_count - 1)

    @property
    def new_range(self) -> tuple[int, int] | None:
        """Inclusive new-side line range, or ``None`` for an empty side."""
        if self.new_count == 0:
            return None
        return (self.new_start, self.new_start + self.new_count - 1)


@dataclass(frozen=True)
class FileChange:
    """All changes to one file in a diff."""

    status: str
    old_path: str | None
    new_path: str | None
    hunks: tuple[Hunk, ...] = ()
    is_binary: bool = False
    similarity: int | None = None

    @property
    def path(self) -> str:
        """The current path of the file (old path for deletions)."""
        return self.new_path if self.new_path is not None else self.old_path  # type: ignore[return-value]

    @property
    def touched_paths(self) -> tuple[str, ...]:
        """Every path this change touches, old side first."""
        return tuple(dict.fromkeys(p for p in (self.old_path, self.new_path) if p is not None))


@dataclass
class _Section:
    header_old: str | None = None
    header_new: str | None = None
    minus: str | None = None
    plus: str | None = None
    rename_from: str | None = None
    rename_to: str | None = None
    copy_to: str | None = None
    new_file: bool = False
    deleted_file: bool = False
    is_binary: bool = False
    similarity: int | None = None
    hunks: list[Hunk] = field(default_factory=list)


def _unquote(text: str) -> tuple[str, str]:
    """Decode a leading C-style quoted string; return ``(value, rest)``."""
    out = bytearray()
    i = 1
    while i < len(text):
        ch = text[i]
        if ch == '"':
            return out.decode("utf-8", errors="surrogateescape"), text[i + 1 :]
        if ch == "\\" and i + 1 < len(text):
            nxt = text[i + 1]
            if nxt in "01234567":
                out.append(int(text[i + 1 : i + 4], 8))
                i += 4
                continue
            if nxt in _ESCAPES:
                out.append(_ESCAPES[nxt])
                i += 2
                continue
            raise DiffParseError(f"bad escape in quoted path: {text!r}")
        out.extend(ch.encode("utf-8"))
        i += 1
    raise DiffParseError(f"unterminated quoted path: {text!r}")


def _read_path(text: str) -> str:
    """Read a single path token from a ``---``/``+++``/rename line."""
    if text.startswith('"'):
        return _unquote(text)[0]
    return text.split("\t", 1)[0].rstrip()


def _strip_prefix(path: str | None, prefix: str) -> str | None:
    if path is None or path == _DEV_NULL:
        return None
    return path[len(prefix) :] if path.startswith(prefix) else path


def _parse_git_header(rest: str) -> tuple[str | None, str | None]:
    """Split ``a/<old> b/<new>`` from a ``diff --git`` line."""
    if rest.startswith('"'):
        old, tail = _unquote(rest)
        tail = tail.lstrip(" ")
        new = _unquote(tail)[0] if tail.startswith('"') else tail
        return _strip_prefix(old, "a/"), _strip_prefix(new, "b/")
    if rest.endswith('"'):
        idx = rest.rfind(' "')
        return _strip_prefix(rest[:idx], "a/"), _strip_prefix(_unquote(rest[idx + 1 :])[0], "b/")
    # Unquoted: prefer the split where both sides name the same file.
    candidates = [m.start() for m in re.finditer(" b/", rest)]
    for idx in candidates:
        old, new = rest[:idx], rest[idx + 1 :]
        if old[2:] == new[2:]:
            return _strip_prefix(old, "a/"), _strip_prefix(new, "b/")
    if candidates:
        idx = candidates[-1]
        return _strip_prefix(rest[:idx], "a/"), _strip_prefix(rest[idx + 1 :], "b/")
    return None, None


def _finish(section: _Section) -> FileChange:
    minus = _strip_prefix(section.minus, "a/")
    plus = _strip_prefix(section.plus, "b/")
    if section.minus == _DEV_NULL or section.new_file:
        old_path = None
    else:
        old_path = section.rename_from or minus or section.header_old
    if section.plus == _DEV_NULL or section.deleted_file:
        new_path = None
    else:
        new_path = section.rename_to or section.copy_to or plus or section.header_new
    if section.copy_to is not None:
        old_path = None
    if old_path is None and new_path is None:
        raise DiffParseError("diff section names no file")

    for path in (old_path, new_path):
        if path is not None:
            validate_repo_path(path)

    if old_path is None:
        status = ADDED
    elif new_path is None:
        status = DELETED
    elif old_path != new_path:
        status = RENAMED
    else:
        status = MODIFIED
    return FileChange(
        status=status,
        old_path=old_path,
        new_path=new_path,
        hunks=tuple(section.hunks),
        is_binary=section.is_binary,
        similarity=section.similarity,
    )


def _parse_hunk(lines: list[str], start: int) -> tuple[Hunk, int]:
    """Parse the hunk whose header is ``lines[start]``; return it and the next index."""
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
    removed: list[int] = []
    i = start + 1
    while i < len(lines) and (old_left > 0 or new_left > 0):
        line = lines[i]
        tag = line[:1]
        if tag == "+":
            added.append(new_line)
            new_line += 1
            new_left -= 1
        elif tag == "-":
            removed.append(old_line)
            old_line += 1
            old_left -= 1
        elif tag == " " or line == "":
            old_line += 1
            new_line += 1
            old_left -= 1
            new_left -= 1
        elif tag != "\\":
            break
        i += 1
    if old_left != 0 or new_left != 0:
        raise DiffParseError(f"hunk body does not match header: {lines[start]!r}")
    while i < len(lines) and lines[i].startswith("\\"):
        i += 1
    hunk = Hunk(
        old_start=old_start,
        old_count=old_count,
        new_start=new_start,
        new_count=new_count,
        section=match["section"].strip(),
        added_lines=tuple(added),
        removed_lines=tuple(removed),
    )
    return hunk, i


def parse_unified_diff(text: str) -> list[FileChange]:
    """Parse ``text`` into file changes in diff order.

    Raises :class:`PathTraversalError` for unsafe paths and
    :class:`DiffParseError` for malformed hunks.
    """
    lines = text.splitlines()
    changes: list[FileChange] = []
    section: _Section | None = None
    i = 0
    while i < len(lines):
        line = lines[i]
        if line.startswith(_DIFF_GIT_PREFIX):
            if section is not None:
                changes.append(_finish(section))
            section = _Section()
            section.header_old, section.header_new = _parse_git_header(line[len(_DIFF_GIT_PREFIX) :])
        elif line.startswith("--- ") and i + 1 < len(lines) and lines[i + 1].startswith("+++ "):
            if section is None or section.plus is not None or section.hunks:
                if section is not None:
                    changes.append(_finish(section))
                section = _Section()
            section.minus = _read_path(line[4:])
            section.plus = _read_path(lines[i + 1][4:])
            i += 1
        elif section is None:
            pass  # preamble such as commit messages
        elif line.startswith("@@"):
            hunk, i = _parse_hunk(lines, i)
            section.hunks.append(hunk)
            continue
        elif line.startswith("new file mode"):
            section.new_file = True
        elif line.startswith("deleted file mode"):
            section.deleted_file = True
        elif line.startswith("rename from "):
            section.rename_from = _read_path(line[len("rename from ") :])
        elif line.startswith("rename to "):
            section.rename_to = _read_path(line[len("rename to ") :])
        elif line.startswith("copy to "):
            section.copy_to = _read_path(line[len("copy to ") :])
        elif line.startswith("similarity index "):
            section.similarity = int(line[len("similarity index ") :].rstrip("%"))
        elif line.startswith("Binary files ") or line == "GIT binary patch":
            section.is_binary = True
        i += 1
    if section is not None:
        changes.append(_finish(section))
    return changes
