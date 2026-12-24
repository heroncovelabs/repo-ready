"""Unified-diff parser producing per-file change records with exact hunk ranges.

The parser understands the subset of unified-diff syntax emitted by Git:
``diff --git`` headers, ``---``/``+++`` file headers, ``new file mode`` /
``deleted file mode`` markers, ``rename from``/``rename to`` metadata,
``Binary files ... differ`` and ``GIT binary patch`` sections, C-style quoted
paths and ``/dev/null`` markers.  Plain ``---``/``+++`` diffs without a
``diff --git`` header are accepted too.

Every path is validated fail-closed: absolute paths and paths containing a
``..`` segment raise :class:`UnsafePathError` instead of being skipped.
"""

from __future__ import annotations

import codecs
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
_QUOTED_RE = re.compile(r'"((?:[^"\\]|\\.)*)"')
_DRIVE_RE = re.compile(r"^[A-Za-z]:")


class DiffParseError(ValueError):
    """Raised when the diff text is structurally malformed."""


class UnsafePathError(ValueError):
    """Raised when a diff path is absolute or escapes the repository."""


@dataclass(frozen=True)
class Hunk:
    """One ``@@`` hunk; ranges are 1-based and inclusive, ``None`` if empty."""

    old_start: int
    old_count: int
    new_start: int
    new_count: int

    @property
    def old_range(self) -> tuple[int, int] | None:
        return _line_range(self.old_start, self.old_count)

    @property
    def new_range(self) -> tuple[int, int] | None:
        return _line_range(self.new_start, self.new_count)


@dataclass(frozen=True)
class FileChange:
    """The change applied to a single file."""

    status: str
    old_path: str | None
    new_path: str | None
    hunks: tuple[Hunk, ...] = ()
    binary: bool = False

    @property
    def path(self) -> str:
        """The current path, or the removed path for deletions."""
        return self.new_path if self.new_path is not None else self.old_path

    @property
    def paths(self) -> tuple[str, ...]:
        """Every distinct path touched by the change (both sides of a rename)."""
        return tuple(dict.fromkeys(p for p in (self.old_path, self.new_path) if p))


@dataclass
class _Section:
    header_old: str | None = None
    header_new: str | None = None
    old: str | None = None
    new: str | None = None
    rename_from: str | None = None
    rename_to: str | None = None
    file_header: bool = False
    new_file: bool = False
    deleted_file: bool = False
    binary: bool = False
    hunks: list[Hunk] = field(default_factory=list)


def _line_range(start: int, count: int) -> tuple[int, int] | None:
    return (start, start + count - 1) if count else None


def validate_path(path: str) -> str:
    """Return ``path`` if it is a safe repository-relative path, else raise."""
    if not path or "\x00" in path:
        raise UnsafePathError(f"empty or NUL-containing path: {path!r}")
    if path.startswith(("/", "\\")) or _DRIVE_RE.match(path):
        raise UnsafePathError(f"absolute path rejected: {path!r}")
    if ".." in re.split(r"[/\\]", path):
        raise UnsafePathError(f"path traversal rejected: {path!r}")
    return path


def _unquote(token: str) -> str:
    match = _QUOTED_RE.fullmatch(token)
    if match is None:
        return token
    raw = codecs.escape_decode(match.group(1).encode("utf-8"))[0]
    return raw.decode("utf-8", errors="replace")


def _strip_prefix(token: str) -> str | None:
    """Unquote a header path, drop ``a/``/``b/`` and map ``/dev/null`` to None."""
    token = _unquote(token.split("\t", 1)[0].strip())
    if token == _DEV_NULL:
        return None
    if token.startswith(("a/", "b/")):
        token = token[2:]
    return validate_path(token)


def _split_git_header(rest: str) -> tuple[str | None, str | None]:
    """Split ``a/x b/y`` from a ``diff --git`` line into its two paths."""
    if '"' in rest:
        tokens = re.findall(r'"(?:[^"\\]|\\.)*"|\S+', rest)
        if len(tokens) == 2:
            return _strip_prefix(tokens[0]), _strip_prefix(tokens[1])
    else:
        # Ambiguous with spaces in names; prefer the symmetric split.
        half = (len(rest) - 1) // 2
        if rest[half] == " " and rest[:half][2:] == rest[half + 1 :][2:]:
            return _strip_prefix(rest[:half]), _strip_prefix(rest[half + 1 :])
        if " b/" in rest:
            old, new = rest.split(" b/", 1)
            return _strip_prefix(old), _strip_prefix("b/" + new)
    raise DiffParseError(f"cannot parse diff --git header: {rest!r}")


def _finish(section: _Section) -> FileChange:
    old = section.old if section.old is not None else section.header_old
    new = section.new if section.new is not None else section.header_new
    if section.rename_from is not None or section.rename_to is not None:
        old = section.rename_from or old
        new = section.rename_to or new
        if old != new:
            return FileChange(RENAMED, old, new, tuple(section.hunks), section.binary)
    if section.new_file or (old is None and new is not None):
        return FileChange(ADDED, None, new, tuple(section.hunks), section.binary)
    if section.deleted_file or (new is None and old is not None):
        return FileChange(DELETED, old, None, tuple(section.hunks), section.binary)
    if old is None and new is None:
        raise DiffParseError("file section without any path")
    return FileChange(MODIFIED, old, new, tuple(section.hunks), section.binary)


def parse_unified_diff(text: str) -> tuple[FileChange, ...]:
    """Parse ``text`` into one :class:`FileChange` per file, in diff order."""
    changes: list[FileChange] = []
    section: _Section | None = None
    old_left = new_left = 0
    lines = text.splitlines()

    for index, line in enumerate(lines):
        if old_left or new_left:
            # Hunk bodies are consumed by count so "--- x" content is not a header.
            if line.startswith("\\"):
                continue
            marker = line[:1]
            if marker in (" ", ""):
                old_left -= 1
                new_left -= 1
            elif marker == "-":
                old_left -= 1
            elif marker == "+":
                new_left -= 1
            else:
                raise DiffParseError(f"unexpected line inside hunk: {line!r}")
            if old_left < 0 or new_left < 0:
                raise DiffParseError(f"hunk body exceeds its header counts: {line!r}")
            continue

        if line.startswith(_DIFF_GIT_PREFIX):
            if section is not None:
                changes.append(_finish(section))
            section = _Section()
            section.header_old, section.header_new = _split_git_header(
                line[len(_DIFF_GIT_PREFIX) :]
            )
        elif line.startswith("--- ") and index + 1 < len(lines) and lines[
            index + 1
        ].startswith("+++ "):
            if section is None or section.file_header:
                if section is not None:
                    changes.append(_finish(section))
                section = _Section()
            section.file_header = True
            section.old = _strip_prefix(line[4:])
            if section.old is None:
                section.new_file = True
        elif line.startswith("+++ ") and section is not None:
            section.new = _strip_prefix(line[4:])
            if section.new is None:
                section.deleted_file = True
        elif section is None:
            continue  # preamble such as commit messages
        elif line.startswith("new file mode"):
            section.new_file = True
        elif line.startswith("deleted file mode"):
            section.deleted_file = True
        elif line.startswith("rename from "):
            section.rename_from = validate_path(_unquote(line[len("rename from ") :]))
        elif line.startswith("rename to "):
            section.rename_to = validate_path(_unquote(line[len("rename to ") :]))
        elif line.startswith("GIT binary patch"):
            section.binary = True
        elif match := _BINARY_RE.match(line):
            section.binary = True
            if section.header_old is None and section.header_new is None:
                section.header_old = _strip_prefix(match.group("old"))
                section.header_new = _strip_prefix(match.group("new"))
        elif match := _HUNK_RE.match(line):
            old_count = int(match.group("old_count") or 1)
            new_count = int(match.group("new_count") or 1)
            section.hunks.append(
                Hunk(int(match.group("old_start")), old_count,
                     int(match.group("new_start")), new_count)
            )
            old_left, new_left = old_count, new_count

    if old_left or new_left:
        raise DiffParseError("diff ended inside a hunk")
    if section is not None:
        changes.append(_finish(section))
    return tuple(changes)
