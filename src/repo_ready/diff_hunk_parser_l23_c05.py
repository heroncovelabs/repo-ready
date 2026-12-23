"""Unified-diff parser producing per-file changes with exact line ranges.

The parser understands the Git flavour of unified diffs: ``diff --git``
headers, ``new file``/``deleted file`` modes, ``rename``/``copy`` metadata,
``Binary files ... differ`` and ``GIT binary patch`` markers, C-style quoted
paths, ``/dev/null`` markers and ``@@`` hunks.  Plain ``---``/``+++`` diffs
without a ``diff --git`` header are accepted too.

Every path is validated fail-closed: absolute paths, Windows drive paths and
``..`` segments raise :class:`DiffPathError`.  Malformed or truncated hunks
raise :class:`DiffParseError` rather than being silently skipped.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

ADDED = "added"
MODIFIED = "modified"
DELETED = "deleted"
RENAMED = "renamed"
COPIED = "copied"

_DEV_NULL = "/dev/null"
_DIFF_GIT_PREFIX = "diff --git "
_HUNK_RE = re.compile(
    r"^@@ -(?P<old_start>\d+)(?:,(?P<old_count>\d+))? "
    r"\+(?P<new_start>\d+)(?:,(?P<new_count>\d+))? @@(?P<section>.*)$"
)
_BINARY_RE = re.compile(r"^Binary files (?P<old>.+) and (?P<new>.+) differ$")
_DRIVE_RE = re.compile(r"^[A-Za-z]:")
_ESCAPES = {"a": "\a", "b": "\b", "t": "\t", "n": "\n", "v": "\v", "f": "\f",
            "r": "\r", "\\": "\\", '"': '"'}


class DiffParseError(ValueError):
    """Raised when the diff text is malformed or truncated."""


class DiffPathError(ValueError):
    """Raised for unsafe paths: absolute, drive-qualified or containing ``..``."""


@dataclass(frozen=True)
class LineRange:
    """An inclusive range of line numbers ``start..end``."""

    start: int
    end: int

    @property
    def count(self) -> int:
        return self.end - self.start + 1


@dataclass(frozen=True)
class Hunk:
    """One ``@@`` hunk with the exact old/new line numbers it touches."""

    old_start: int
    old_count: int
    new_start: int
    new_count: int
    added_lines: tuple[int, ...]
    removed_lines: tuple[int, ...]
    section: str = ""

    @property
    def added_ranges(self) -> tuple[LineRange, ...]:
        return collapse_ranges(self.added_lines)

    @property
    def removed_ranges(self) -> tuple[LineRange, ...]:
        return collapse_ranges(self.removed_lines)


@dataclass(frozen=True)
class FileChange:
    """All changes to one file; ``old_path``/``new_path`` are ``None`` when absent."""

    status: str
    old_path: str | None
    new_path: str | None
    hunks: tuple[Hunk, ...] = ()
    is_binary: bool = False
    similarity: int | None = None

    @property
    def path(self) -> str:
        """The current path: the new side, or the old side for deletions."""
        return self.new_path if self.new_path is not None else self.old_path  # type: ignore[return-value]

    @property
    def paths(self) -> tuple[str, ...]:
        """Distinct paths touched on either side, old side first."""
        return tuple(dict.fromkeys(p for p in (self.old_path, self.new_path) if p is not None))

    @property
    def added_ranges(self) -> tuple[LineRange, ...]:
        return collapse_ranges(line for hunk in self.hunks for line in hunk.added_lines)

    @property
    def removed_ranges(self) -> tuple[LineRange, ...]:
        return collapse_ranges(line for hunk in self.hunks for line in hunk.removed_lines)


def collapse_ranges(lines) -> tuple[LineRange, ...]:
    """Collapse line numbers into sorted, maximal contiguous ranges."""
    ranges: list[LineRange] = []
    for line in sorted(set(lines)):
        if ranges and ranges[-1].end + 1 == line:
            ranges[-1] = LineRange(ranges[-1].start, line)
        else:
            ranges.append(LineRange(line, line))
    return tuple(ranges)


def validate_path(path: str) -> str:
    """Return ``path`` as a normalised relative POSIX path or raise :class:`DiffPathError`."""
    if not path or "\x00" in path:
        raise DiffPathError(f"invalid empty or NUL-containing path: {path!r}")
    posix = path.replace("\\", "/")
    if posix.startswith("/") or _DRIVE_RE.match(posix):
        raise DiffPathError(f"absolute path rejected: {path!r}")
    segments = [segment for segment in posix.split("/") if segment not in ("", ".")]
    if ".." in segments:
        raise DiffPathError(f"path traversal rejected: {path!r}")
    if not segments:
        raise DiffPathError(f"path resolves to repository root: {path!r}")
    return "/".join(segments)


def _unquote(token: str) -> str:
    """Decode a Git C-style quoted path; unquoted tokens are returned unchanged."""
    if len(token) < 2 or not (token.startswith('"') and token.endswith('"')):
        return token
    body = token[1:-1]
    out = bytearray()
    index = 0
    while index < len(body):
        char = body[index]
        if char != "\\":
            out += char.encode("utf-8")
            index += 1
            continue
        nxt = body[index + 1:index + 2]
        if nxt in _ESCAPES:
            out += _ESCAPES[nxt].encode("utf-8")
            index += 2
        elif re.fullmatch(r"[0-7]{3}", body[index + 1:index + 4]):
            out.append(int(body[index + 1:index + 4], 8))
            index += 4
        else:
            raise DiffParseError(f"invalid escape in quoted path: {token!r}")
    return out.decode("utf-8", errors="surrogateescape")


def _strip_prefix(token: str, prefix: str) -> str | None:
    """Unquote a header path, map ``/dev/null`` to ``None`` and drop ``a/``/``b/``."""
    path = _unquote(token.split("\t", 1)[0] if not token.startswith('"') else token)
    if path == _DEV_NULL:
        return None
    if path.startswith(prefix):
        path = path[len(prefix):]
    return validate_path(path)


def _split_git_header(rest: str) -> tuple[str | None, str | None]:
    """Best-effort split of ``a/<old> b/<new>`` from a ``diff --git`` line."""
    if rest.startswith('"'):
        match = re.match(r'^("(?:[^"\\]|\\.)*")\s+(.+)$', rest)
        if match:
            return _strip_prefix(match.group(1), "a/"), _strip_prefix(match.group(2), "b/")
    elif rest.endswith('"'):
        match = re.match(r'^(\S+)\s+("(?:[^"\\]|\\.)*")$', rest)
        if match:
            return _strip_prefix(match.group(1), "a/"), _strip_prefix(match.group(2), "b/")
    if rest.startswith("a/") and rest.count(" b/") == 1:
        old, new = rest.split(" b/")
        return _strip_prefix(old, "a/"), validate_path(new)
    half = (len(rest) - 1) // 2
    if len(rest) % 2 == 1 and rest[half] == " " and rest[2:half] == rest[half + 3:]:
        return _strip_prefix(rest[:half], "a/"), _strip_prefix(rest[half + 1:], "b/")
    raise DiffParseError(f"cannot parse diff --git header: {rest!r}")


@dataclass
class _Section:
    header_old: str | None = None
    header_new: str | None = None
    minus: str | None = None
    plus: str | None = None
    saw_minus: bool = False
    saw_plus: bool = False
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
        old = self.rename_from or self.copy_from
        new = self.rename_to or self.copy_to
        if old is None:
            old = self.minus if self.saw_minus else self.header_old
        if new is None:
            new = self.plus if self.saw_plus else self.header_new
        if self.new_file or (self.saw_minus and self.minus is None):
            status, old = ADDED, None
        elif self.deleted_file or (self.saw_plus and self.plus is None):
            status, new = DELETED, None
        elif self.copy_from is not None:
            status = COPIED
        elif self.rename_from is not None or old != new:
            status = RENAMED
        else:
            status = MODIFIED
        if old is None and new is None:
            raise DiffParseError("file section has no usable path")
        return FileChange(status, old, new, tuple(self.hunks), self.is_binary, self.similarity)


def _parse_hunk(match: re.Match[str], lines: list[str], index: int) -> tuple[Hunk, int]:
    old_start = int(match.group("old_start"))
    new_start = int(match.group("new_start"))
    old_count = int(match.group("old_count") or 1)
    new_count = int(match.group("new_count") or 1)
    old_line, new_line = old_start, new_start
    old_left, new_left = old_count, new_count
    added: list[int] = []
    removed: list[int] = []
    while old_left > 0 or new_left > 0:
        if index >= len(lines):
            raise DiffParseError(f"truncated hunk starting {match.group(0)!r}")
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
            raise DiffParseError(f"unexpected line {line!r} in hunk {match.group(0)!r}")
        index += 1
    while index < len(lines) and lines[index].startswith("\\"):
        index += 1
    hunk = Hunk(old_start, old_count, new_start, new_count, tuple(added), tuple(removed),
                match.group("section").strip())
    return hunk, index


def parse_unified_diff(text: str) -> tuple[FileChange, ...]:
    """Parse ``text`` into one :class:`FileChange` per file section, in diff order."""
    lines = text.splitlines()
    changes: list[FileChange] = []
    section: _Section | None = None
    index = 0
    while index < len(lines):
        line = lines[index]
        if line.startswith(_DIFF_GIT_PREFIX):
            if section is not None:
                changes.append(section.build())
            section = _Section()
            section.header_old, section.header_new = _split_git_header(line[len(_DIFF_GIT_PREFIX):])
        elif line.startswith("--- ") and index + 1 < len(lines) and lines[index + 1].startswith("+++ "):
            if section is None or section.saw_minus or section.hunks:
                if section is not None:
                    changes.append(section.build())
                section = _Section()
            section.minus, section.saw_minus = _strip_prefix(line[4:], "a/"), True
            section.plus, section.saw_plus = _strip_prefix(lines[index + 1][4:], "b/"), True
            index += 1
        elif section is None:
            pass  # preamble such as a commit message
        elif (hunk_match := _HUNK_RE.match(line)) is not None:
            hunk, index = _parse_hunk(hunk_match, lines, index + 1)
            section.hunks.append(hunk)
            continue
        elif line.startswith("new file mode"):
            section.new_file = True
        elif line.startswith("deleted file mode"):
            section.deleted_file = True
        elif line.startswith("rename from "):
            section.rename_from = validate_path(_unquote(line[len("rename from "):]))
        elif line.startswith("rename to "):
            section.rename_to = validate_path(_unquote(line[len("rename to "):]))
        elif line.startswith("copy from "):
            section.copy_from = validate_path(_unquote(line[len("copy from "):]))
        elif line.startswith("copy to "):
            section.copy_to = validate_path(_unquote(line[len("copy to "):]))
        elif line.startswith("similarity index "):
            section.similarity = int(line[len("similarity index "):].rstrip("%"))
        elif line == "GIT binary patch":
            section.is_binary = True
        elif (binary_match := _BINARY_RE.match(line)) is not None:
            section.is_binary = True
            section.minus, section.saw_minus = _strip_prefix(binary_match.group("old"), "a/"), True
            section.plus, section.saw_plus = _strip_prefix(binary_match.group("new"), "b/"), True
        index += 1
    if section is not None:
        changes.append(section.build())
    return tuple(changes)
