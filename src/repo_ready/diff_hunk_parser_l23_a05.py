"""Unified-diff parser producing per-file change records with exact line ranges.

The parser understands the Git flavour of unified diffs (``diff --git``
headers, ``new file mode``/``deleted file mode``, ``rename from``/``rename to``,
``similarity index``, ``Binary files ... differ`` and ``GIT binary patch``) as
well as plain ``---``/``+++`` diffs.  Every file is classified as ``added``,
``modified``, ``deleted`` or ``renamed`` and every hunk records the exact old
and new line numbers that were removed or added.

All paths are validated fail-closed: an absolute path or a path containing a
``..`` segment raises :class:`PathTraversalError` instead of being skipped.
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
_WINDOWS_DRIVE_RE = re.compile(r"^[A-Za-z]:")
_ESCAPES = {"a": "\a", "b": "\b", "t": "\t", "n": "\n", "v": "\v", "f": "\f", "r": "\r", "\\": "\\", '"': '"'}


class DiffParseError(ValueError):
    """Raised when the diff text is structurally malformed."""


class PathTraversalError(ValueError):
    """Raised when a diff path is absolute or escapes the repository root."""


def validate_repo_path(path: str) -> str:
    """Return ``path`` if it is a safe repository-relative POSIX path.

    Absolute paths (POSIX, UNC or Windows drive), backslash separators that
    could smuggle ``..`` segments, and any ``..`` segment are rejected.
    """
    if not path:
        raise PathTraversalError("empty path")
    if "\x00" in path:
        raise PathTraversalError(f"NUL byte in path: {path!r}")
    normalized = path.replace("\\", "/")
    if normalized.startswith("/") or _WINDOWS_DRIVE_RE.match(normalized):
        raise PathTraversalError(f"absolute path not allowed: {path!r}")
    if ".." in normalized.split("/"):
        raise PathTraversalError(f"path traversal segment in: {path!r}")
    return path


def collapse_ranges(lines: tuple[int, ...]) -> tuple[tuple[int, int], ...]:
    """Collapse sorted line numbers into inclusive ``(start, end)`` ranges."""
    ranges: list[tuple[int, int]] = []
    for line in lines:
        if ranges and line == ranges[-1][1] + 1:
            ranges[-1] = (ranges[-1][0], line)
        else:
            ranges.append((line, line))
    return tuple(ranges)


@dataclass(frozen=True)
class Hunk:
    """One ``@@`` hunk with the exact line numbers it removes and adds."""

    old_start: int
    old_count: int
    new_start: int
    new_count: int
    removed_lines: tuple[int, ...]
    added_lines: tuple[int, ...]


@dataclass(frozen=True)
class FileChange:
    """All changes to a single file in the diff."""

    status: str
    old_path: str | None
    new_path: str | None
    hunks: tuple[Hunk, ...] = ()
    is_binary: bool = False
    similarity: int | None = None

    @property
    def path(self) -> str:
        """The path the change applies to after the diff (old path if deleted)."""
        return self.new_path if self.new_path is not None else self.old_path  # type: ignore[return-value]

    @property
    def paths(self) -> tuple[str, ...]:
        """Every distinct path touched by this change (both sides of a rename)."""
        return tuple(dict.fromkeys(p for p in (self.old_path, self.new_path) if p is not None))

    @property
    def added_ranges(self) -> tuple[tuple[int, int], ...]:
        return collapse_ranges(tuple(n for h in self.hunks for n in h.added_lines))

    @property
    def removed_ranges(self) -> tuple[tuple[int, int], ...]:
        return collapse_ranges(tuple(n for h in self.hunks for n in h.removed_lines))


@dataclass
class _Section:
    header_old: str | None = None
    header_new: str | None = None
    minus: str | None = None
    plus: str | None = None
    rename_from: str | None = None
    rename_to: str | None = None
    new_file: bool = False
    deleted_file: bool = False
    is_binary: bool = False
    similarity: int | None = None
    hunks: list[Hunk] = field(default_factory=list)


def _unquote(token: str) -> str:
    """Decode a C-style quoted Git path (``"a/t\\303\\251st"``)."""
    if len(token) < 2 or not (token.startswith('"') and token.endswith('"')):
        return token
    body = token[1:-1]
    out = bytearray()
    i = 0
    while i < len(body):
        char = body[i]
        if char != "\\":
            out.extend(char.encode("utf-8"))
            i += 1
            continue
        if i + 1 >= len(body):
            raise DiffParseError(f"dangling escape in quoted path: {token!r}")
        nxt = body[i + 1]
        if nxt in "01234567":
            digits = body[i + 1 : i + 4]
            if len(digits) != 3 or any(d not in "01234567" for d in digits):
                raise DiffParseError(f"bad octal escape in quoted path: {token!r}")
            out.append(int(digits, 8))
            i += 4
        elif nxt in _ESCAPES:
            out.extend(_ESCAPES[nxt].encode("utf-8"))
            i += 2
        else:
            raise DiffParseError(f"unknown escape in quoted path: {token!r}")
    return out.decode("utf-8", errors="surrogateescape")


def _strip_prefix(path: str, prefix: str) -> str:
    return path[len(prefix) :] if path.startswith(prefix) else path


def _file_header_path(raw: str, prefix: str) -> str | None:
    """Parse the path of a ``---``/``+++`` line, dropping any timestamp."""
    if not raw.startswith('"'):
        raw = raw.split("\t", 1)[0]
    raw = _unquote(raw.rstrip())
    if raw == _DEV_NULL:
        return None
    return _strip_prefix(raw, prefix)


def _split_git_header(rest: str) -> tuple[str | None, str | None]:
    """Split ``a/<old> b/<new>`` from a ``diff --git`` line.

    Unquoted paths containing spaces are ambiguous; they are resolved only when
    both sides are identical, otherwise ``---``/``+++`` or rename metadata must
    supply the real paths.
    """
    if rest.startswith('"'):
        end = rest.find('" ', 1)
        while end != -1 and rest[end - 1] == "\\":
            end = rest.find('" ', end + 1)
        if end == -1:
            return None, None
        old, new = rest[: end + 1], rest[end + 2 :]
    elif rest.endswith('"'):
        start = rest.rfind(' "')
        old, new = rest[:start], rest[start + 1 :]
    else:
        half = (len(rest) - 1) // 2
        if len(rest) % 2 == 1 and rest[half] == " " and rest[:half][2:] == rest[half + 1 :][2:]:
            old, new = rest[:half], rest[half + 1 :]
        else:
            return None, None
    return _strip_prefix(_unquote(old), "a/"), _strip_prefix(_unquote(new), "b/")


def _finish(section: _Section) -> FileChange:
    old = section.rename_from or section.minus or section.header_old
    new = section.rename_to or section.plus or section.header_new
    if section.new_file or (section.minus is None and section.plus is not None and not section.header_old):
        status, old = ADDED, None
    elif section.deleted_file or (section.plus is None and section.minus is not None and not section.header_new):
        status, new = DELETED, None
    elif section.rename_from is not None or (old is not None and new is not None and old != new):
        status = RENAMED
    else:
        status = MODIFIED
    if old is None and new is None:
        raise DiffParseError("file section without any path")
    for path in (old, new):
        if path is not None:
            validate_repo_path(path)
    return FileChange(
        status=status,
        old_path=old,
        new_path=new,
        hunks=tuple(section.hunks),
        is_binary=section.is_binary,
        similarity=section.similarity,
    )


def _parse_hunk(lines: list[str], index: int) -> tuple[Hunk, int]:
    match = _HUNK_RE.match(lines[index])
    if match is None:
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
    while old_left > 0 or new_left > 0:
        if index >= len(lines):
            raise DiffParseError(f"truncated hunk starting at old line {old_start}")
        line = lines[index]
        marker = line[:1]
        if marker == "\\":
            index += 1
            continue
        if marker in (" ", "") and old_left > 0 and new_left > 0:
            old_line, new_line = old_line + 1, new_line + 1
            old_left, new_left = old_left - 1, new_left - 1
        elif marker == "-" and old_left > 0:
            removed.append(old_line)
            old_line, old_left = old_line + 1, old_left - 1
        elif marker == "+" and new_left > 0:
            added.append(new_line)
            new_line, new_left = new_line + 1, new_left - 1
        else:
            raise DiffParseError(f"unexpected line in hunk: {line!r}")
        index += 1
    while index < len(lines) and lines[index].startswith("\\"):
        index += 1
    hunk = Hunk(old_start, old_count, new_start, new_count, tuple(removed), tuple(added))
    return hunk, index


def parse_unified_diff(text: str) -> list[FileChange]:
    """Parse ``text`` into one :class:`FileChange` per file, in diff order."""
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
            section.header_old, section.header_new = _split_git_header(line[len(_DIFF_GIT_PREFIX) :])
        elif line.startswith("--- ") and index + 1 < len(lines) and lines[index + 1].startswith("+++ "):
            if section is None or section.hunks or section.minus is not None or section.plus is not None:
                if section is not None:
                    changes.append(_finish(section))
                section = _Section()
            section.minus = _file_header_path(line[4:], "a/")
            section.plus = _file_header_path(lines[index + 1][4:], "b/")
            index += 1
        elif line.startswith("@@"):
            if section is None:
                raise DiffParseError("hunk found before any file header")
            hunk, index = _parse_hunk(lines, index)
            section.hunks.append(hunk)
            continue
        elif section is not None:
            _apply_extended_header(section, line)
        index += 1
    if section is not None:
        changes.append(_finish(section))
    return changes


def _apply_extended_header(section: _Section, line: str) -> None:
    if line.startswith("new file mode"):
        section.new_file = True
    elif line.startswith("deleted file mode"):
        section.deleted_file = True
    elif line.startswith("rename from "):
        section.rename_from = _unquote(line[len("rename from ") :])
    elif line.startswith("rename to "):
        section.rename_to = _unquote(line[len("rename to ") :])
    elif line.startswith("similarity index "):
        section.similarity = int(line[len("similarity index ") :].rstrip("%"))
    elif line == "GIT binary patch":
        section.is_binary = True
    else:
        match = _BINARY_RE.match(line)
        if match is not None:
            section.is_binary = True
            if section.header_old is None and section.header_new is None:
                section.minus = _file_header_path(match["old"], "a/")
                section.plus = _file_header_path(match["new"], "b/")
