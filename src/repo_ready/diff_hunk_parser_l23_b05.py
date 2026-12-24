"""Parse unified diffs (as printed by ``git diff``) into per-file changes.

:func:`parse_diff` returns one :class:`FileChange` per file, sorted by path.
Each file has a status (``added``, ``modified``, ``deleted`` or ``renamed``),
its hunks with exact line ranges (new side; old side for deletions), and a
``binary`` flag for files git reports without text hunks.

Malformed structure raises :class:`DiffParseError`.  Paths that are absolute,
contain a ``..`` segment or are otherwise unsafe raise
:class:`UnsafePathError`; the whole diff is rejected (fail-closed) rather than
silently dropping the file.  C-style quoted paths are not decoded.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

__all__ = [
    "STATUSES",
    "DiffParseError",
    "FileChange",
    "Hunk",
    "UnsafePathError",
    "parse_diff",
    "validate_repo_path",
]

STATUSES = ("added", "modified", "deleted", "renamed")

_HUNK_RE = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")
_DRIVE_RE = re.compile(r"^[A-Za-z]:[/\\]")
_DEV_NULL = "/dev/null"


class DiffParseError(ValueError):
    """Raised when diff text is structurally malformed."""


class UnsafePathError(ValueError):
    """Raised when a path is empty, absolute or escapes the repository root."""


@dataclass(frozen=True)
class Hunk:
    """One hunk header: start line and line count on each side of the diff."""

    old_start: int
    old_count: int
    new_start: int
    new_count: int

    def old_range(self) -> tuple[int, int] | None:
        """Inclusive ``(first, last)`` old-side lines, or ``None`` when empty."""
        if self.old_count == 0:
            return None
        return (self.old_start, self.old_start + self.old_count - 1)

    def new_range(self) -> tuple[int, int] | None:
        """Inclusive ``(first, last)`` new-side lines, or ``None`` when empty."""
        if self.new_count == 0:
            return None
        return (self.new_start, self.new_start + self.new_count - 1)


@dataclass(frozen=True)
class FileChange:
    """One file touched by a diff.

    ``path`` is the current repo-relative path (the destination for renames,
    the removed path for deletions).  ``old_path`` is set only for renames.
    """

    path: str
    status: str
    old_path: str | None = None
    binary: bool = False
    hunks: tuple[Hunk, ...] = ()


def validate_repo_path(raw: str) -> str:
    """Return ``raw`` as a normalised repo-relative POSIX path or raise.

    Rejects empty paths, absolute paths (leading ``/`` or ``\\``, Windows drive
    letters) and any ``..`` segment.  ``.`` segments and duplicate slashes are
    dropped.
    """
    if not isinstance(raw, str):
        raise TypeError("path must be a string")
    if raw == "":
        raise UnsafePathError("empty path rejected")
    if raw.startswith(("/", "\\")) or _DRIVE_RE.match(raw):
        raise UnsafePathError(f"absolute path rejected: {raw!r}")
    parts = raw.replace("\\", "/").split("/")
    if ".." in parts:
        raise UnsafePathError(f"path traversal rejected: {raw!r}")
    kept = [part for part in parts if part not in ("", ".")]
    if not kept:
        raise UnsafePathError(f"path without components rejected: {raw!r}")
    return "/".join(kept)


@dataclass
class _Record:
    """Mutable state for one file section while scanning the diff."""

    old: str | None = None
    new: str | None = None
    new_file: bool = False
    deleted_file: bool = False
    rename_from: str | None = None
    rename_to: str | None = None
    minus: str | None = None
    plus: str | None = None
    has_minus: bool = False
    has_plus: bool = False
    binary: bool = False
    hunks: list[Hunk] = field(default_factory=list)


def _split_git_header(rest: str) -> tuple[str, str]:
    """Split the text after ``diff --git`` into its raw a/ and b/ tokens."""
    if rest.startswith("a/") and " b/" in rest:
        split_at = rest.index(" b/")
        return rest[:split_at], rest[split_at + 1 :]
    raise DiffParseError(f"malformed diff --git header: {rest!r}")


def _strip_side(raw: str, prefix: str) -> str | None:
    """Return the repo path of a ``---``/``+++`` value, or ``None`` for /dev/null."""
    token = raw.split("\t", 1)[0].rstrip()
    if token == _DEV_NULL:
        return None
    if token.startswith(prefix):
        token = token[len(prefix) :]
    return validate_repo_path(token)


def parse_diff(diff_text: str) -> tuple[FileChange, ...]:
    """Parse unified diff text into :class:`FileChange` records sorted by path.

    Raises ``TypeError`` for non-string input, :class:`DiffParseError` for a
    malformed structure (bad ``diff --git`` header, bad hunk header, truncated
    hunk body, duplicate file path) and :class:`UnsafePathError` for unsafe
    paths.  An empty diff yields an empty tuple.
    """
    if not isinstance(diff_text, str):
        raise TypeError("diff_text must be a string")

    records: list[_Record] = []
    headers: list[tuple[str | None, str | None]] = []
    current: _Record | None = None
    lines = diff_text.splitlines()
    index = 0
    while index < len(lines):
        line = lines[index]

        if line.startswith("diff --git "):
            a_raw, b_raw = _split_git_header(line[len("diff --git ") :])
            current = _Record()
            records.append(current)
            headers.append(
                (
                    validate_repo_path(a_raw[2:]),
                    validate_repo_path(b_raw[2:]),
                )
            )
            index += 1
            continue

        if line.startswith("--- "):
            if current is None or current.has_minus or current.hunks:
                current = _Record()
                records.append(current)
                headers.append((None, None))
            current.minus = _strip_side(line[4:], "a/")
            current.has_minus = True
            index += 1
            continue

        if line.startswith("+++ "):
            if current is None or current.has_plus:
                current = _Record()
                records.append(current)
                headers.append((None, None))
            current.plus = _strip_side(line[4:], "b/")
            current.has_plus = True
            index += 1
            continue

        if current is not None:
            if line.startswith("new file mode"):
                current.new_file = True
            elif line.startswith("deleted file mode"):
                current.deleted_file = True
            elif line.startswith("rename from "):
                current.rename_from = validate_repo_path(line[len("rename from ") :].rstrip())
            elif line.startswith("rename to "):
                current.rename_to = validate_repo_path(line[len("rename to ") :].rstrip())
            elif line.startswith("Binary files ") or line.startswith("GIT binary patch"):
                current.binary = True

        match = _HUNK_RE.match(line)
        if match:
            if current is None:
                raise DiffParseError("hunk header without a file header")
            hunk, index = _read_hunk(lines, index, match)
            current.hunks.append(hunk)
            continue

        if line.startswith("@@"):
            raise DiffParseError(f"malformed hunk header: {line!r}")

        index += 1

    changes: dict[str, FileChange] = {}
    for record, (header_a, header_b) in zip(records, headers):
        change = _finalize(record, header_a, header_b)
        if change.path in changes:
            raise DiffParseError(f"duplicate file entry: {change.path!r}")
        changes[change.path] = change
    return tuple(changes[path] for path in sorted(changes))


def _read_hunk(lines: list[str], index: int, match: re.Match[str]) -> tuple[Hunk, int]:
    """Consume one hunk body starting after its ``@@`` header line.

    Returns the :class:`Hunk` and the index of the first line after the body.
    Raises :class:`DiffParseError` when the body is shorter than the header
    promises or contains a line that is not valid hunk content.
    """
    old_start = int(match.group(1))
    old_count = int(match.group(2)) if match.group(2) is not None else 1
    new_start = int(match.group(3))
    new_count = int(match.group(4)) if match.group(4) is not None else 1
    old_left, new_left = old_count, new_count
    index += 1
    while (old_left > 0 or new_left > 0) and index < len(lines):
        line = lines[index]
        if line.startswith("\\"):
            index += 1
            continue
        if line.startswith("+"):
            new_left -= 1
        elif line.startswith("-"):
            old_left -= 1
        elif line.startswith(" ") or line == "":
            old_left -= 1
            new_left -= 1
        else:
            break
        if old_left < 0 or new_left < 0:
            raise DiffParseError("hunk body longer than its header")
        index += 1
    if old_left != 0 or new_left != 0:
        raise DiffParseError("truncated hunk body")
    while index < len(lines) and lines[index].startswith("\\"):
        index += 1
    return Hunk(old_start, old_count, new_start, new_count), index


def _finalize(
    record: _Record, header_a: str | None, header_b: str | None
) -> FileChange:
    """Turn a scanned record into a :class:`FileChange`."""
    hunks = tuple(record.hunks)
    if record.rename_from is not None:
        new_path = record.rename_to or record.plus or header_b
        if new_path is None:
            raise DiffParseError("rename without destination path")
        return FileChange(
            path=new_path,
            status="renamed",
            old_path=record.rename_from,
            binary=record.binary,
            hunks=hunks,
        )

    if record.deleted_file or (record.has_plus and record.plus is None):
        path = record.minus or header_a
        if path is None:
            raise DiffParseError("deleted file without a path")
        return FileChange(path=path, status="deleted", binary=record.binary, hunks=hunks)

    path = record.plus or header_b
    if path is None:
        raise DiffParseError("file change without a path")
    if record.new_file or (record.has_minus and record.minus is None):
        status = "added"
    else:
        status = "modified"
    return FileChange(path=path, status=status, binary=record.binary, hunks=hunks)
