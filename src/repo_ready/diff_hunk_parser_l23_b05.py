"""Unified-diff parser that extracts per-file changes with exact line ranges.

The parser understands the Git flavour of unified diffs: ``diff --git``
headers, ``new file mode`` / ``deleted file mode`` markers, ``rename from`` /
``rename to`` metadata, ``Binary files ... differ`` and ``GIT binary patch``
sections, C-style quoted paths and ``/dev/null`` markers.  Plain diffs that
start directly with ``---`` / ``+++`` headers are accepted as well.

Every file is classified as ``added``, ``modified``, ``deleted`` or
``renamed``.  Hunks record the old/new ranges from their ``@@`` header and the
exact line numbers that were removed (old side) or added (new side).

Paths are validated fail-closed: an absolute path or one containing a ``..``
segment raises :class:`PathTraversalError` instead of being skipped.  Hunks
whose bodies do not match their header counts raise :class:`DiffParseError`.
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
_ESCAPES = {
    "a": "\a",
    "b": "\b",
    "t": "\t",
    "n": "\n",
    "v": "\v",
    "f": "\f",
    "r": "\r",
    "\\": "\\",
    '"': '"',
}


class DiffParseError(ValueError):
    """Raised when the diff text is structurally malformed."""


class PathTraversalError(ValueError):
    """Raised when a diff path is absolute or escapes the repository root."""


def validate_path(path: str) -> str:
    """Return ``path`` as a normalised repository-relative POSIX path.

    Raises :class:`PathTraversalError` for empty paths, absolute paths
    (POSIX, UNC or drive-letter) and paths containing a ``..`` segment.
    """
    if not path:
        raise PathTraversalError("empty path in diff")
    if path.startswith(("/", "\\")) or _WINDOWS_DRIVE_RE.match(path):
        raise PathTraversalError(f"absolute path in diff: {path!r}")
    segments = re.split(r"[/\\]", path)
    if ".." in segments:
        raise PathTraversalError(f"path traversal in diff: {path!r}")
    normalised = [segment for segment in segments if segment not in ("", ".")]
    if not normalised:
        raise PathTraversalError(f"path does not name a file: {path!r}")
    return "/".join(normalised)


@dataclass(frozen=True)
class Hunk:
    """One ``@@`` hunk with its header ranges and exact changed lines."""

    old_start: int
    old_count: int
    new_start: int
    new_count: int
    removed_lines: tuple[int, ...]
    added_lines: tuple[int, ...]

    @property
    def old_range(self) -> tuple[int, int] | None:
        """Inclusive old-side ``(first, last)`` line range, or None if empty."""
        if self.old_count == 0:
            return None
        return (self.old_start, self.old_start + self.old_count - 1)

    @property
    def new_range(self) -> tuple[int, int] | None:
        """Inclusive new-side ``(first, last)`` line range, or None if empty."""
        if self.new_count == 0:
            return None
        return (self.new_start, self.new_start + self.new_count - 1)


@dataclass(frozen=True)
class FileChange:
    """All changes for one file in the diff.

    ``path`` is the new-side path, except for deleted files where it is the
    removed path.  ``old_path`` is the old-side path (None for added files).
    """

    status: str
    path: str
    old_path: str | None
    is_binary: bool = False
    similarity: int | None = None
    hunks: tuple[Hunk, ...] = ()

    @property
    def paths(self) -> tuple[str, ...]:
        """Every distinct path touched by this change (old side first)."""
        if self.old_path is None or self.old_path == self.path:
            return (self.path,)
        return (self.old_path, self.path)

    @property
    def added_ranges(self) -> tuple[tuple[int, int], ...]:
        """Inclusive new-side ranges of added lines, merged when contiguous."""
        return _merge_ranges(line for hunk in self.hunks for line in hunk.added_lines)

    @property
    def removed_ranges(self) -> tuple[tuple[int, int], ...]:
        """Inclusive old-side ranges of removed lines, merged when contiguous."""
        return _merge_ranges(line for hunk in self.hunks for line in hunk.removed_lines)


@dataclass
class _Section:
    git_header: str | None = None
    old: str | None = None
    new: str | None = None
    saw_old_header: bool = False
    saw_new_header: bool = False
    rename_from: str | None = None
    rename_to: str | None = None
    new_file: bool = False
    deleted_file: bool = False
    is_binary: bool = False
    similarity: int | None = None
    hunks: list[Hunk] = field(default_factory=list)


def parse_unified_diff(text: str) -> list[FileChange]:
    """Parse ``text`` and return one :class:`FileChange` per file, in order."""
    changes: list[FileChange] = []
    section: _Section | None = None
    lines = text.splitlines()
    index = 0
    while index < len(lines):
        line = lines[index]
        index += 1
        if line.startswith(_DIFF_GIT_PREFIX):
            if section is not None:
                changes.append(_finish(section))
            section = _Section(git_header=line[len(_DIFF_GIT_PREFIX):])
        elif line.startswith("--- ") and (
            section is None or section.saw_new_header or section.hunks
        ):
            if section is not None:
                changes.append(_finish(section))
            section = _Section()
            index -= 1
        elif section is None:
            continue
        elif line.startswith("@@"):
            hunk, index = _parse_hunk(line, lines, index)
            section.hunks.append(hunk)
        else:
            _apply_header(section, line)
    if section is not None:
        changes.append(_finish(section))
    return changes


def _apply_header(section: _Section, line: str) -> None:
    if line.startswith("--- "):
        section.old = _header_path(line[4:])
        section.saw_old_header = True
    elif line.startswith("+++ "):
        section.new = _header_path(line[4:])
        section.saw_new_header = True
    elif line.startswith("new file mode"):
        section.new_file = True
    elif line.startswith("deleted file mode"):
        section.deleted_file = True
    elif line.startswith("rename from "):
        section.rename_from = _unquote(line[len("rename from "):])
    elif line.startswith("rename to "):
        section.rename_to = _unquote(line[len("rename to "):])
    elif line.startswith("similarity index "):
        section.similarity = int(line[len("similarity index "):].rstrip("%"))
    elif line == "GIT binary patch":
        section.is_binary = True
    else:
        match = _BINARY_RE.match(line)
        if match:
            section.is_binary = True
            section.old = _header_path(match.group("old"))
            section.new = _header_path(match.group("new"))


def _parse_hunk(header: str, lines: list[str], index: int) -> tuple[Hunk, int]:
    match = _HUNK_RE.match(header)
    if match is None:
        raise DiffParseError(f"malformed hunk header: {header!r}")
    old_start = int(match.group("old_start"))
    new_start = int(match.group("new_start"))
    old_count = int(match.group("old_count") or 1)
    new_count = int(match.group("new_count") or 1)
    old_line, new_line = old_start, new_start
    old_left, new_left = old_count, new_count
    removed: list[int] = []
    added: list[int] = []
    while old_left > 0 or new_left > 0:
        if index >= len(lines):
            raise DiffParseError(f"truncated hunk: {header!r}")
        line = lines[index]
        index += 1
        marker = line[:1]
        if marker == "\\":
            continue
        if marker in (" ", "") and old_left > 0 and new_left > 0:
            old_line += 1
            new_line += 1
            old_left -= 1
            new_left -= 1
        elif marker == "-" and old_left > 0:
            removed.append(old_line)
            old_line += 1
            old_left -= 1
        elif marker == "+" and new_left > 0:
            added.append(new_line)
            new_line += 1
            new_left -= 1
        else:
            raise DiffParseError(f"hunk body does not match header {header!r}: {line!r}")
    if index < len(lines) and lines[index].startswith("\\"):
        index += 1
    hunk = Hunk(
        old_start=old_start,
        old_count=old_count,
        new_start=new_start,
        new_count=new_count,
        removed_lines=tuple(removed),
        added_lines=tuple(added),
    )
    return hunk, index


def _finish(section: _Section) -> FileChange:
    git_old, git_new = _split_git_header(section.git_header)
    old = section.rename_from or section.old
    new = section.rename_to or section.new
    if old is None and not section.saw_old_header:
        old = git_old
    if new is None and not section.saw_new_header:
        new = git_new

    if section.deleted_file or (new is None and old is not None):
        status = DELETED
    elif section.new_file or (old is None and new is not None):
        status = ADDED
    elif old is not None and new is not None and old != new:
        status = RENAMED
    else:
        status = MODIFIED

    if old is None and new is None:
        raise DiffParseError("diff section names no file")
    old_path = None if old is None else validate_path(old)
    new_path = None if new is None else validate_path(new)
    if status == DELETED:
        path, old_path = old_path or new_path, old_path or new_path
    elif status == ADDED:
        path, old_path = new_path or old_path, None
    else:
        path = new_path
    assert path is not None
    return FileChange(
        status=status,
        path=path,
        old_path=old_path,
        is_binary=section.is_binary,
        similarity=section.similarity,
        hunks=tuple(section.hunks),
    )


def _header_path(raw: str) -> str | None:
    """Decode a ``---``/``+++`` path, dropping timestamps and ``a/``/``b/``."""
    raw = raw.split("\t", 1)[0]
    path = _unquote(raw)
    if path == _DEV_NULL:
        return None
    return _strip_prefix(path)


def _strip_prefix(path: str) -> str:
    if path.startswith(("a/", "b/")):
        return path[2:]
    return path


def _split_git_header(header: str | None) -> tuple[str | None, str | None]:
    """Split ``a/old b/new`` from a ``diff --git`` line into two paths."""
    if header is None:
        return None, None
    if header.startswith('"'):
        end = _closing_quote(header)
        old_raw, new_raw = header[: end + 1], header[end + 1:].lstrip(" ")
        return _strip_prefix(_unquote(old_raw)), _strip_prefix(_unquote(new_raw))
    if header.endswith('"'):
        start = header.index(' "')
        return _strip_prefix(header[:start]), _strip_prefix(_unquote(header[start + 1:]))
    candidates = [m.start() for m in re.finditer(" b/", header)]
    if not candidates:
        return None, None
    for split in candidates:
        old, new = _strip_prefix(header[:split]), header[split + 3:]
        if old == new:
            return old, new
    split = candidates[0]
    return _strip_prefix(header[:split]), header[split + 3:]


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


def _unquote(raw: str) -> str:
    """Decode a Git C-style quoted path; unquoted input is returned as-is."""
    if len(raw) < 2 or not (raw.startswith('"') and raw.endswith('"')):
        return raw
    body = raw[1:-1]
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
            out.extend(_ESCAPES[escape].encode("utf-8"))
            position += 2
        elif re.fullmatch(r"[0-7]{3}", body[position + 1 : position + 4]):
            out.append(int(body[position + 1 : position + 4], 8))
            position += 4
        else:
            raise DiffParseError(f"invalid escape in quoted path: {raw!r}")
    return out.decode("utf-8", errors="surrogateescape")


def _merge_ranges(lines) -> tuple[tuple[int, int], ...]:
    ranges: list[list[int]] = []
    for line in sorted(set(lines)):
        if ranges and line == ranges[-1][1] + 1:
            ranges[-1][1] = line
        else:
            ranges.append([line, line])
    return tuple((start, end) for start, end in ranges)
