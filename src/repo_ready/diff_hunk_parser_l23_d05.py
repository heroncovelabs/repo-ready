"""Unified git diff parser with exact line ranges and path-safety checks.

``parse_unified_diff`` turns the text of ``git diff`` output into one
``FileDiff`` per file block. For every file it reports:

* ``status``: one of ``added``, ``modified``, ``deleted``, ``renamed``.
* ``path``: the post-image path (the pre-image path for deletions).
* ``old_path``: the pre-image path for renames, ``None`` otherwise.
* ``hunks``: the ``@@`` hunks with their old/new start and count.
* ``added_ranges``: inclusive line ranges (new-file numbering) of ``+`` lines.
* ``removed_ranges``: inclusive line ranges (old-file numbering) of ``-`` lines.
* ``is_binary``: True for ``Binary files ... differ`` or ``GIT binary patch``.

Every path is checked by ``validate_repo_path``; absolute paths and paths
containing a ``..`` segment raise ``PathTraversalError`` (fail-closed).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

STATUSES = ("added", "modified", "deleted", "renamed")

_HUNK_RE = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")
_WINDOWS_DRIVE_RE = re.compile(r"^[A-Za-z]:")
_DEV_NULL = "/dev/null"


class DiffParseError(ValueError):
    """Raised for malformed unified diff input."""


class PathTraversalError(DiffParseError):
    """Raised for absolute paths, '..' segments or NUL bytes in a path."""


def validate_repo_path(path: str) -> str:
    """Return ``path`` if it is a safe repo-relative path, else raise.

    Rejects non-strings, empty strings, NUL bytes, absolute paths (leading
    '/' or '\\', or a Windows drive letter) and any '..' segment.
    """
    if not isinstance(path, str):
        raise DiffParseError(f"path must be a string, got {type(path).__name__}")
    if path == "":
        raise DiffParseError("path must not be empty")
    if "\x00" in path:
        raise PathTraversalError("path contains a NUL byte")
    if path.startswith(("/", "\\")) or _WINDOWS_DRIVE_RE.match(path):
        raise PathTraversalError(f"absolute path rejected: {path!r}")
    if ".." in re.split(r"[\\/]", path):
        raise PathTraversalError(f"path traversal rejected: {path!r}")
    return path


@dataclass(frozen=True)
class Hunk:
    """One ``@@ -old_start,old_count +new_start,new_count @@`` hunk."""

    old_start: int
    old_count: int
    new_start: int
    new_count: int


@dataclass
class FileDiff:
    """The parsed change for a single file."""

    path: str
    status: str
    old_path: str | None = None
    is_binary: bool = False
    hunks: list[Hunk] = field(default_factory=list)
    added_ranges: list[tuple[int, int]] = field(default_factory=list)
    removed_ranges: list[tuple[int, int]] = field(default_factory=list)

    def touched_paths(self) -> tuple[str, ...]:
        """All repo paths this change touches (both sides of a rename)."""
        paths = [validate_repo_path(self.path)]
        if self.old_path is not None:
            old = validate_repo_path(self.old_path)
            if old != self.path:
                paths.insert(0, old)
        return tuple(paths)


def _merge_lines(numbers: list[int]) -> list[tuple[int, int]]:
    """Collapse sorted line numbers into inclusive (start, end) ranges."""
    ranges: list[tuple[int, int]] = []
    for number in sorted(set(numbers)):
        if ranges and number == ranges[-1][1] + 1:
            ranges[-1] = (ranges[-1][0], number)
        else:
            ranges.append((number, number))
    return ranges


def _strip_side(raw: str, prefix: str) -> str | None:
    """Strip an 'a/' or 'b/' prefix; '/dev/null' maps to None."""
    value = raw.split("\t", 1)[0].strip()
    if value == _DEV_NULL:
        return None
    if value.startswith(prefix):
        value = value[len(prefix):]
    return value


def _split_header(line: str) -> tuple[str, str]:
    """Split 'diff --git a/X b/Y' into ('X', 'Y')."""
    rest = line[len("diff --git "):]
    if not rest.startswith("a/") or " b/" not in rest:
        raise DiffParseError(f"malformed diff header: {line!r}")
    old, new = rest.split(" b/", 1)
    return old[2:], new


def _parse_hunk_body(
    lines: list[str], start: int, header: str
) -> tuple[Hunk, list[int], list[int], int]:
    """Consume one hunk body starting at index ``start``.

    Returns the hunk, added new-side line numbers, removed old-side line
    numbers and the index of the first line after the hunk.
    """
    match = _HUNK_RE.match(header)
    if not match:
        raise DiffParseError(f"malformed hunk header: {header!r}")
    old_start, old_count, new_start, new_count = (
        int(match.group(1)),
        1 if match.group(2) is None else int(match.group(2)),
        int(match.group(3)),
        1 if match.group(4) is None else int(match.group(4)),
    )
    old_left, new_left = old_count, new_count
    old_no, new_no = old_start, new_start
    added: list[int] = []
    removed: list[int] = []
    i = start
    while old_left > 0 or new_left > 0:
        if i >= len(lines):
            raise DiffParseError(f"truncated hunk: {header!r}")
        line = lines[i]
        i += 1
        if line.startswith("\\"):
            continue  # "\ No newline at end of file"
        tag = line[:1]
        if tag in (" ", ""):
            old_left -= 1
            new_left -= 1
            old_no += 1
            new_no += 1
        elif tag == "-":
            old_left -= 1
            removed.append(old_no)
            old_no += 1
        elif tag == "+":
            new_left -= 1
            added.append(new_no)
            new_no += 1
        else:
            raise DiffParseError(f"unexpected line in hunk {header!r}: {line!r}")
        if old_left < 0 or new_left < 0:
            raise DiffParseError(f"hunk line counts do not match header: {header!r}")
    hunk = Hunk(old_start, old_count, new_start, new_count)
    return hunk, added, removed, i


def _parse_file_block(lines: list[str], start: int) -> tuple[FileDiff, int]:
    """Parse one ``diff --git`` block beginning at index ``start``."""
    header_old, header_new = _split_header(lines[start])
    i = start + 1
    old_side: str | None = header_old
    new_side: str | None = header_new
    rename_from: str | None = None
    rename_to: str | None = None
    is_binary = False
    is_new = False
    is_deleted = False
    hunks: list[Hunk] = []
    added: list[int] = []
    removed: list[int] = []

    while i < len(lines) and not lines[i].startswith("diff --git "):
        line = lines[i]
        if line.startswith("new file mode"):
            is_new = True
            old_side = None
        elif line.startswith("deleted file mode"):
            is_deleted = True
            new_side = None
        elif line.startswith("rename from "):
            rename_from = line[len("rename from "):].strip()
        elif line.startswith("rename to "):
            rename_to = line[len("rename to "):].strip()
        elif line.startswith("--- "):
            value = _strip_side(line[4:], "a/")
            old_side = None if value is None else value
        elif line.startswith("+++ "):
            value = _strip_side(line[4:], "b/")
            new_side = None if value is None else value
        elif line.startswith("Binary files ") or line.startswith("GIT binary patch"):
            is_binary = True
        elif line.startswith("@@ "):
            hunk, h_added, h_removed, i = _parse_hunk_body(lines, i + 1, line)
            hunks.append(hunk)
            added.extend(h_added)
            removed.extend(h_removed)
            continue
        i += 1

    if rename_from is not None or rename_to is not None:
        if rename_from is None or rename_to is None:
            raise DiffParseError(f"incomplete rename header for {header_new!r}")
        status = "renamed"
        old_path = validate_repo_path(rename_from)
        path = validate_repo_path(rename_to)
    elif is_new:
        status = "added"
        old_path = None
        path = validate_repo_path(new_side or header_new)
    elif is_deleted:
        status = "deleted"
        old_path = None
        path = validate_repo_path(old_side or header_old)
    else:
        status = "modified"
        old_path = None
        path = validate_repo_path(new_side or header_new)

    file_diff = FileDiff(
        path=path,
        status=status,
        old_path=old_path,
        is_binary=is_binary,
        hunks=hunks,
        added_ranges=_merge_lines(added),
        removed_ranges=_merge_lines(removed),
    )
    return file_diff, i


def parse_unified_diff(text: str) -> list[FileDiff]:
    """Parse unified ``git diff`` text into per-file changes.

    Empty or whitespace-only input yields an empty list. Text that does not
    start with a ``diff --git`` header (after leading blank lines) raises
    ``DiffParseError``. Unsafe paths raise ``PathTraversalError``.
    """
    if not isinstance(text, str):
        raise DiffParseError(f"diff text must be a string, got {type(text).__name__}")
    if text.strip() == "":
        return []
    lines = text.replace("\r\n", "\n").split("\n")
    while lines and lines[-1] == "":
        lines.pop()
    start = 0
    while start < len(lines) and lines[start].strip() == "":
        start += 1
    if start >= len(lines):
        return []
    if not lines[start].startswith("diff --git "):
        raise DiffParseError("diff must begin with a 'diff --git' header")
    files: list[FileDiff] = []
    i = start
    while i < len(lines):
        if not lines[i].startswith("diff --git "):
            i += 1
            continue
        file_diff, i = _parse_file_block(lines, i)
        files.append(file_diff)
    return files
