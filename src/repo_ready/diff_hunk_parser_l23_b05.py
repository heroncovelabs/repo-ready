"""Unified-diff parser producing per-file change records with exact line ranges.

The parser understands the subset of unified-diff syntax emitted by Git and
classic ``diff -u``: ``diff --git`` headers, ``---``/``+++`` file headers,
``new file``/``deleted file`` modes, ``rename from``/``rename to`` metadata,
``Binary files ... differ`` / ``GIT binary patch`` markers, C-style quoted
paths, and ``/dev/null`` markers.

Every path is validated fail-closed: absolute paths or paths containing ``..``
segments raise :class:`PathTraversalError` instead of being silently skipped.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

ADDED = "added"
MODIFIED = "modified"
DELETED = "deleted"
RENAMED = "renamed"

_DEV_NULL = "/dev/null"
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
    """Raised when a diff names an absolute path or one escaping the repository."""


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
    def added_ranges(self) -> tuple[tuple[int, int], ...]:
        """Inclusive ``(first, last)`` ranges of added lines on the new side."""
        return _collapse(self.added_lines)

    @property
    def deleted_ranges(self) -> tuple[tuple[int, int], ...]:
        """Inclusive ``(first, last)`` ranges of deleted lines on the old side."""
        return _collapse(self.deleted_lines)


@dataclass(frozen=True)
class FileChange:
    """All changes to a single file in a diff."""

    status: str
    old_path: str | None
    new_path: str | None
    hunks: tuple[Hunk, ...] = ()
    is_binary: bool = False

    @property
    def path(self) -> str:
        """The current path of the file (the old path for deletions)."""
        return self.new_path if self.new_path is not None else self.old_path  # type: ignore[return-value]

    @property
    def paths(self) -> tuple[str, ...]:
        """Every distinct path touched by this change, old side first."""
        return tuple(dict.fromkeys(p for p in (self.old_path, self.new_path) if p is not None))


@dataclass
class _Section:
    git_old: str | None = None
    git_new: str | None = None
    header_old: str | None = None
    header_new: str | None = None
    has_header_old: bool = False
    has_header_new: bool = False
    rename_from: str | None = None
    rename_to: str | None = None
    new_file: bool = False
    deleted_file: bool = False
    is_binary: bool = False
    hunks: list[Hunk] = field(default_factory=list)


def validate_path(path: str) -> str:
    """Return ``path`` as a normalised repository-relative POSIX path.

    Raises :class:`PathTraversalError` for empty, absolute, drive-qualified or
    ``..``-containing paths, and for paths containing NUL bytes.
    """
    if not path or "\x00" in path:
        raise PathTraversalError(f"invalid path in diff: {path!r}")
    posix = path.replace("\\", "/")
    if posix.startswith("/") or _WINDOWS_DRIVE_RE.match(posix):
        raise PathTraversalError(f"absolute path in diff: {path!r}")
    segments = [segment for segment in posix.split("/") if segment not in ("", ".")]
    if ".." in segments:
        raise PathTraversalError(f"path traversal in diff: {path!r}")
    if not segments:
        raise PathTraversalError(f"invalid path in diff: {path!r}")
    return "/".join(segments)


def parse_unified_diff(text: str) -> list[FileChange]:
    """Parse unified-diff ``text`` into one :class:`FileChange` per file."""
    changes: list[FileChange] = []
    section: _Section | None = None
    lines = text.splitlines()
    index = 0
    while index < len(lines):
        line = lines[index]
        if line.startswith("diff --git "):
            if section is not None:
                changes.append(_finish(section))
            section = _Section()
            section.git_old, section.git_new = _split_git_header(line[len("diff --git "):])
        elif line.startswith("--- ") and _starts_file_header(lines, index):
            if section is None or section.has_header_old or section.hunks:
                if section is not None:
                    changes.append(_finish(section))
                section = _Section()
            section.header_old = _header_path(line[4:], "a/")
            section.has_header_old = True
        elif section is None:
            pass  # preamble text before the first file (e.g. a commit message)
        elif line.startswith("+++ "):
            section.header_new = _header_path(line[4:], "b/")
            section.has_header_new = True
        elif line.startswith("@@"):
            hunk, index = _parse_hunk(lines, index)
            section.hunks.append(hunk)
            continue
        elif line.startswith("new file mode"):
            section.new_file = True
        elif line.startswith("deleted file mode"):
            section.deleted_file = True
        elif line.startswith("rename from "):
            section.rename_from = _unquote(line[len("rename from "):])
        elif line.startswith("rename to "):
            section.rename_to = _unquote(line[len("rename to "):])
        elif line == "GIT binary patch":
            section.is_binary = True
        else:
            binary = _BINARY_RE.match(line)
            if binary:
                section.is_binary = True
                section.header_old = _header_path(binary.group("old"), "a/")
                section.header_new = _header_path(binary.group("new"), "b/")
                section.has_header_old = section.has_header_new = True
        index += 1
    if section is not None:
        changes.append(_finish(section))
    return changes


def _starts_file_header(lines: list[str], index: int) -> bool:
    return index + 1 < len(lines) and lines[index + 1].startswith("+++ ")


def _parse_hunk(lines: list[str], index: int) -> tuple[Hunk, int]:
    match = _HUNK_RE.match(lines[index])
    if match is None:
        raise DiffParseError(f"malformed hunk header: {lines[index]!r}")
    old_start = int(match.group("old_start"))
    new_start = int(match.group("new_start"))
    old_count = int(match.group("old_count") or 1)
    new_count = int(match.group("new_count") or 1)
    old_line, new_line = old_start, new_start
    old_seen = new_seen = 0
    added: list[int] = []
    deleted: list[int] = []
    index += 1
    while old_seen < old_count or new_seen < new_count:
        if index >= len(lines):
            raise DiffParseError(f"truncated hunk starting at old line {old_start}")
        body = lines[index]
        marker = body[:1]
        if marker == "+":
            added.append(new_line)
            new_line += 1
            new_seen += 1
        elif marker == "-":
            deleted.append(old_line)
            old_line += 1
            old_seen += 1
        elif marker in (" ", ""):
            old_line += 1
            new_line += 1
            old_seen += 1
            new_seen += 1
        elif marker != "\\":
            raise DiffParseError(f"unexpected line in hunk: {body!r}")
        index += 1
        if old_seen > old_count or new_seen > new_count:
            raise DiffParseError(f"hunk at old line {old_start} exceeds its declared size")
    while index < len(lines) and lines[index].startswith("\\"):
        index += 1
    hunk = Hunk(old_start, old_count, new_start, new_count, tuple(added), tuple(deleted))
    return hunk, index


def _finish(section: _Section) -> FileChange:
    if section.has_header_old:
        old_path = section.header_old
    elif section.rename_from is not None:
        old_path = section.rename_from
    else:
        old_path = section.git_old
    if section.has_header_new:
        new_path = section.header_new
    elif section.rename_to is not None:
        new_path = section.rename_to
    else:
        new_path = section.git_new

    if section.new_file:
        old_path = None
    if section.deleted_file:
        new_path = None
    if old_path is None and new_path is None:
        raise DiffParseError("diff section names no file")
    old_path = validate_path(old_path) if old_path is not None else None
    new_path = validate_path(new_path) if new_path is not None else None

    if old_path is None:
        status = ADDED
    elif new_path is None:
        status = DELETED
    elif old_path != new_path:
        status = RENAMED
    else:
        status = MODIFIED
    return FileChange(status, old_path, new_path, tuple(section.hunks), section.is_binary)


def _header_path(raw: str, prefix: str) -> str | None:
    raw = raw.strip()
    if raw.startswith('"'):
        path = _unquote(raw)
    else:
        path = raw.split("\t", 1)[0].rstrip()
    if path == _DEV_NULL:
        return None
    return path[len(prefix):] if path.startswith(prefix) else path


def _split_git_header(rest: str) -> tuple[str | None, str | None]:
    if rest.startswith('"'):
        old_raw, remainder = _take_quoted(rest)
        new_raw = remainder.strip()
        new = _unquote(new_raw) if new_raw.startswith('"') else new_raw
        return _strip_prefix(old_raw, "a/"), _strip_prefix(new, "b/")
    if rest.endswith('"'):
        start = rest.index(' "')
        return _strip_prefix(rest[:start], "a/"), _strip_prefix(_unquote(rest[start + 1:]), "b/")
    # Unquoted paths may contain spaces; prefer the split where both sides match.
    candidates = [i for i in range(len(rest)) if rest.startswith(" b/", i)]
    for i in candidates:
        old, new = rest[:i], rest[i + 1:]
        if old[2:] == new[2:]:
            return _strip_prefix(old, "a/"), _strip_prefix(new, "b/")
    if candidates:
        i = candidates[-1]
        return _strip_prefix(rest[:i], "a/"), _strip_prefix(rest[i + 1:], "b/")
    return None, None


def _strip_prefix(path: str, prefix: str) -> str:
    return path[len(prefix):] if path.startswith(prefix) else path


def _take_quoted(text: str) -> tuple[str, str]:
    index = 1
    while index < len(text):
        if text[index] == "\\":
            index += 2
            continue
        if text[index] == '"':
            return _unquote(text[: index + 1]), text[index + 1:]
        index += 1
    raise DiffParseError(f"unterminated quoted path: {text!r}")


def _unquote(text: str) -> str:
    text = text.strip()
    if not (len(text) >= 2 and text.startswith('"') and text.endswith('"')):
        return text
    body = text[1:-1]
    out = bytearray()
    index = 0
    while index < len(body):
        char = body[index]
        if char != "\\":
            out.extend(char.encode("utf-8"))
            index += 1
            continue
        escape = body[index + 1: index + 2]
        if escape in _ESCAPES:
            out.append(_ESCAPES[escape])
            index += 2
        elif re.fullmatch(r"[0-7]{3}", body[index + 1: index + 4]):
            out.append(int(body[index + 1: index + 4], 8))
            index += 4
        else:
            raise DiffParseError(f"invalid escape in quoted path: {text!r}")
    return out.decode("utf-8", errors="surrogateescape")


def _collapse(numbers: tuple[int, ...]) -> tuple[tuple[int, int], ...]:
    ranges: list[tuple[int, int]] = []
    for number in numbers:
        if ranges and ranges[-1][1] + 1 == number:
            ranges[-1] = (ranges[-1][0], number)
        else:
            ranges.append((number, number))
    return tuple(ranges)
