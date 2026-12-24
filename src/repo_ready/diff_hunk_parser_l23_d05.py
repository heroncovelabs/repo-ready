"""Unified-diff parser that extracts per-file changes with exact line ranges.

The parser understands the Git flavour of unified diffs: ``diff --git``
headers, ``---``/``+++`` file headers, ``new file``/``deleted file`` modes,
``rename from``/``rename to`` metadata, C-style quoted paths, binary markers
(``Binary files ... differ`` and ``GIT binary patch``) and ``@@`` hunks.

Every path is validated fail-closed: absolute paths and paths containing
``..`` segments raise :class:`UnsafePathError` instead of being skipped.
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

LineRange = tuple[int, int]


class DiffParseError(ValueError):
    """Raised when a diff is structurally malformed."""


class UnsafePathError(DiffParseError):
    """Raised for absolute paths or paths containing ``..`` segments."""


@dataclass(frozen=True)
class Hunk:
    """One ``@@`` hunk with inclusive line ranges of removed and added lines."""

    old_start: int
    old_count: int
    new_start: int
    new_count: int
    removed: tuple[LineRange, ...]
    added: tuple[LineRange, ...]


@dataclass(frozen=True)
class FileChange:
    """One file's change; ``old_path``/``new_path`` are ``None`` when absent."""

    status: str
    old_path: str | None
    new_path: str | None
    binary: bool = False
    hunks: tuple[Hunk, ...] = ()

    @property
    def path(self) -> str:
        """The current path, or the removed path for deletions."""
        return self.new_path if self.new_path is not None else self.old_path  # type: ignore[return-value]

    @property
    def touched_paths(self) -> tuple[str, ...]:
        """Sorted distinct paths on either side of the change."""
        return tuple(sorted({p for p in (self.old_path, self.new_path) if p}))

    @property
    def added_lines(self) -> tuple[LineRange, ...]:
        return tuple(r for hunk in self.hunks for r in hunk.added)

    @property
    def removed_lines(self) -> tuple[LineRange, ...]:
        return tuple(r for hunk in self.hunks for r in hunk.removed)


@dataclass
class _Section:
    git_old: str | None = None
    git_new: str | None = None
    minus: str | None = None
    plus: str | None = None
    minus_seen: bool = False
    plus_seen: bool = False
    rename_from: str | None = None
    rename_to: str | None = None
    new_file: bool = False
    deleted_file: bool = False
    binary: bool = False
    hunks: list[Hunk] = field(default_factory=list)


def validate_repo_path(path: str) -> str:
    """Return ``path`` if it is a safe repo-relative POSIX path.

    Raises :class:`UnsafePathError` for empty paths, NUL bytes, absolute
    paths (POSIX, UNC or drive-letter) and any ``..`` segment.
    """
    if not isinstance(path, str) or not path:
        raise UnsafePathError(f"empty or non-string path: {path!r}")
    if "\x00" in path:
        raise UnsafePathError(f"path contains NUL byte: {path!r}")
    normalized = path.replace("\\", "/")
    if normalized.startswith("/") or _DRIVE_RE.match(normalized):
        raise UnsafePathError(f"absolute path rejected: {path!r}")
    if ".." in normalized.split("/"):
        raise UnsafePathError(f"path traversal rejected: {path!r}")
    return path


def parse_diff(diff_text: str) -> tuple[FileChange, ...]:
    """Parse ``diff_text`` into :class:`FileChange` records in diff order."""
    if not isinstance(diff_text, str):
        raise TypeError("diff_text must be a string")

    sections: list[_Section] = []
    current: _Section | None = None
    lines = diff_text.splitlines()
    index = 0
    while index < len(lines):
        line = lines[index]
        index += 1

        if line.startswith(_DIFF_GIT_PREFIX):
            current = _Section()
            current.git_old, current.git_new = _parse_diff_git(line[len(_DIFF_GIT_PREFIX) :])
            sections.append(current)
        elif line.startswith("--- ") and (current is None or current.minus_seen or current.hunks):
            # A ``---`` header without a preceding ``diff --git`` starts a plain diff section.
            current = _Section()
            sections.append(current)
            current.minus, current.minus_seen = _strip_side(line[4:], "a/"), True
        elif current is None:
            continue
        elif line.startswith("--- "):
            current.minus, current.minus_seen = _strip_side(line[4:], "a/"), True
        elif line.startswith("+++ "):
            current.plus, current.plus_seen = _strip_side(line[4:], "b/"), True
        elif line.startswith("new file mode"):
            current.new_file = True
        elif line.startswith("deleted file mode"):
            current.deleted_file = True
        elif line.startswith("rename from "):
            current.rename_from = _unquote(line[len("rename from ") :])
        elif line.startswith("rename to "):
            current.rename_to = _unquote(line[len("rename to ") :])
        elif line == "GIT binary patch" or _BINARY_RE.match(line):
            current.binary = True
        elif line.startswith("@@"):
            hunk, index = _parse_hunk(line, lines, index)
            current.hunks.append(hunk)

    return tuple(_build_change(section) for section in sections)


def _parse_hunk(header: str, lines: list[str], index: int) -> tuple[Hunk, int]:
    match = _HUNK_RE.match(header)
    if match is None:
        raise DiffParseError(f"malformed hunk header: {header!r}")
    old_start = int(match["old_start"])
    new_start = int(match["new_start"])
    old_count = 1 if match["old_count"] is None else int(match["old_count"])
    new_count = 1 if match["new_count"] is None else int(match["new_count"])

    old_line, new_line = old_start, new_start
    old_left, new_left = old_count, new_count
    removed: list[int] = []
    added: list[int] = []
    while old_left > 0 or new_left > 0:
        if index >= len(lines):
            raise DiffParseError(f"truncated hunk: {header!r}")
        body = lines[index]
        index += 1
        marker = body[:1]
        if marker == "\\":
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
            raise DiffParseError(f"unexpected line in hunk {header!r}: {body!r}")
    # Swallow a trailing "\ No newline at end of file" marker.
    while index < len(lines) and lines[index].startswith("\\"):
        index += 1
    hunk = Hunk(
        old_start=old_start,
        old_count=old_count,
        new_start=new_start,
        new_count=new_count,
        removed=_collapse(removed),
        added=_collapse(added),
    )
    return hunk, index


def _collapse(numbers: list[int]) -> tuple[LineRange, ...]:
    ranges: list[LineRange] = []
    for number in numbers:
        if ranges and ranges[-1][1] + 1 == number:
            ranges[-1] = (ranges[-1][0], number)
        else:
            ranges.append((number, number))
    return tuple(ranges)


def _build_change(section: _Section) -> FileChange:
    old_path = section.minus if section.minus_seen else section.git_old
    new_path = section.plus if section.plus_seen else section.git_new
    if section.rename_from is not None:
        old_path = section.rename_from
    if section.rename_to is not None:
        new_path = section.rename_to

    if section.new_file or (section.minus_seen and section.minus is None):
        status, old_path = ADDED, None
    elif section.deleted_file or (section.plus_seen and section.plus is None):
        status, new_path = DELETED, None
    elif old_path is not None and new_path is not None and old_path != new_path:
        status = RENAMED
    else:
        status = MODIFIED

    if old_path is None and new_path is None:
        raise DiffParseError("diff section has no file paths")
    for path in (old_path, new_path):
        if path is not None:
            validate_repo_path(path)
    return FileChange(
        status=status,
        old_path=old_path,
        new_path=new_path,
        binary=section.binary,
        hunks=tuple(section.hunks),
    )


def _parse_diff_git(rest: str) -> tuple[str | None, str | None]:
    """Split the ``a/... b/...`` operands of a ``diff --git`` line."""
    if rest.startswith('"'):
        end = _closing_quote(rest)
        old, tail = rest[: end + 1], rest[end + 1 :].lstrip(" ")
        return _strip_side(old, "a/"), _strip_side(tail, "b/")
    if rest.endswith('"'):
        start = rest.rfind(' "')
        return _strip_side(rest[:start], "a/"), _strip_side(rest[start + 1 :], "b/")
    # Unquoted paths may contain spaces; prefer the symmetric ``a/P b/P`` split.
    half, remainder = divmod(len(rest) - 1, 2)
    if not remainder and rest[half] == " " and rest[:half][2:] == rest[half + 1 :][2:]:
        return _strip_side(rest[:half], "a/"), _strip_side(rest[half + 1 :], "b/")
    split = rest.rfind(" b/")
    if split < 0:
        raise DiffParseError(f"malformed diff --git header: {rest!r}")
    return _strip_side(rest[:split], "a/"), _strip_side(rest[split + 1 :], "b/")


def _strip_side(raw: str, prefix: str) -> str | None:
    raw = raw.split("\t", 1)[0] if not raw.startswith('"') else raw
    path = _unquote(raw.rstrip("\n"))
    if path == _DEV_NULL:
        return None
    if path.startswith(prefix):
        return path[len(prefix) :]
    return path


def _closing_quote(text: str) -> int:
    position = 1
    while position < len(text):
        if text[position] == "\\":
            position += 2
            continue
        if text[position] == '"':
            return position
        position += 1
    raise DiffParseError(f"unterminated quoted path: {text!r}")


def _unquote(text: str) -> str:
    """Decode a Git C-style quoted path; unquoted text is returned unchanged."""
    if not (len(text) >= 2 and text.startswith('"') and text.endswith('"')):
        return text
    body = text[1:-1]
    out = bytearray()
    position = 0
    while position < len(body):
        char = body[position]
        if char != "\\":
            out.extend(char.encode("utf-8"))
            position += 1
            continue
        escape = body[position + 1 : position + 2]
        if escape in _ESCAPES:
            out.append(_ESCAPES[escape])
            position += 2
        elif re.fullmatch(r"[0-7]{3}", body[position + 1 : position + 4]):
            out.append(int(body[position + 1 : position + 4], 8))
            position += 4
        else:
            raise DiffParseError(f"invalid escape in quoted path: {text!r}")
    return out.decode("utf-8", errors="surrogateescape")
