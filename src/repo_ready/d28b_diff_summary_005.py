"""Summarize unified diffs as added/removed line counts per path and extension.

The parser accepts the unified-diff subset produced by ``git diff`` and
``diff -u``: ``---``/``+++`` file headers (optionally carrying ``a/``/``b/``
prefixes and tab-separated timestamps), ``/dev/null`` markers for created or
deleted files, and ``@@ -start,count +start,count @@`` hunks.  Any other line
outside a hunk (``diff --git``, ``index``, mode and rename metadata, binary
notices) is treated as metadata and ignored.

Hunk bodies are consumed strictly by their declared line counts, so removed
lines that happen to look like ``--- `` headers are counted correctly.  A
truncated hunk, an unexpected line inside a hunk, a hunk without a file header
or a path that appears twice raises :class:`DiffParseError`.

Results are deterministic: files are sorted by path and extensions by
extension, independent of the order in the input diff.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import PurePosixPath

__all__ = [
    "DiffParseError",
    "DiffSummary",
    "ExtensionStat",
    "FileDiffStat",
    "parse_unified_diff",
    "path_extension",
    "summarize_diff",
]

DEV_NULL = "/dev/null"
STATUSES = ("added", "deleted", "modified", "renamed")

_HUNK_RE = re.compile(
    r"^@@ -(?P<old_start>\d+)(?:,(?P<old_count>\d+))? "
    r"\+(?P<new_start>\d+)(?:,(?P<new_count>\d+))? @@"
)


class DiffParseError(ValueError):
    """Raised when diff text is not a well-formed unified diff."""


@dataclass(frozen=True)
class FileDiffStat:
    """Line counts for one file in a diff.

    ``path`` is the new-side path, or the old-side path for deleted files.
    ``old_path`` is the old-side path, or ``None`` for created files.
    """

    path: str
    old_path: str | None
    status: str
    added: int
    removed: int

    def __post_init__(self) -> None:
        _check_path(self.path, "path")
        if self.old_path is not None:
            _check_path(self.old_path, "old_path")
        if self.status not in STATUSES:
            raise ValueError(f"status must be one of {STATUSES}, got {self.status!r}")
        _check_count(self.added, "added")
        _check_count(self.removed, "removed")

    @property
    def extension(self) -> str:
        return path_extension(self.path)


@dataclass(frozen=True)
class ExtensionStat:
    """Aggregated line counts for all files sharing one extension."""

    extension: str
    files: int
    added: int
    removed: int

    def __post_init__(self) -> None:
        if not isinstance(self.extension, str):
            raise TypeError("extension must be a str")
        _check_count(self.files, "files")
        _check_count(self.added, "added")
        _check_count(self.removed, "removed")


@dataclass(frozen=True)
class DiffSummary:
    """Per-file and per-extension line counts for a whole diff."""

    files: tuple[FileDiffStat, ...]
    extensions: tuple[ExtensionStat, ...]

    @property
    def total_added(self) -> int:
        return sum(stat.added for stat in self.files)

    @property
    def total_removed(self) -> int:
        return sum(stat.removed for stat in self.files)


def path_extension(path: str) -> str:
    """Return the lower-cased extension of ``path`` (``""`` if it has none).

    Dotfiles such as ``.gitignore`` have no extension; only the last suffix
    counts, so ``archive.tar.gz`` yields ``".gz"``.
    """
    _check_path(path, "path")
    return PurePosixPath(path).suffix.lower()


def parse_unified_diff(text: str) -> tuple[FileDiffStat, ...]:
    """Parse ``text`` and return per-file line counts sorted by path."""
    if not isinstance(text, str):
        raise TypeError(f"diff text must be a str, got {type(text).__name__}")

    lines = text.splitlines()
    stats: dict[str, FileDiffStat] = {}
    index = 0
    while index < len(lines):
        line = lines[index]
        if line.startswith("@@"):
            raise DiffParseError(f"line {index + 1}: hunk before file header")
        if line.startswith("+++ "):
            raise DiffParseError(f"line {index + 1}: '+++' header without '---'")
        if not line.startswith("--- "):
            index += 1
            continue

        if index + 1 >= len(lines) or not lines[index + 1].startswith("+++ "):
            raise DiffParseError(f"line {index + 1}: '---' header without '+++'")
        header_line = index + 1
        old = _header_path(lines[index], "a/", header_line)
        new = _header_path(lines[index + 1], "b/", header_line + 1)
        index += 2

        added = removed = 0
        while index < len(lines) and lines[index].startswith("@@"):
            index, hunk_added, hunk_removed = _consume_hunk(lines, index)
            added += hunk_added
            removed += hunk_removed

        stat = _file_stat(old, new, added, removed, header_line)
        if stat.path in stats:
            raise DiffParseError(f"duplicate path in diff: {stat.path!r}")
        stats[stat.path] = stat

    return tuple(stats[path] for path in sorted(stats))


def summarize_diff(text: str) -> DiffSummary:
    """Parse ``text`` and aggregate its line counts per file and extension."""
    files = parse_unified_diff(text)
    totals: dict[str, list[int]] = {}
    for stat in files:
        bucket = totals.setdefault(stat.extension, [0, 0, 0])
        bucket[0] += 1
        bucket[1] += stat.added
        bucket[2] += stat.removed
    extensions = tuple(
        ExtensionStat(extension, *totals[extension]) for extension in sorted(totals)
    )
    return DiffSummary(files=files, extensions=extensions)


def _consume_hunk(lines: list[str], index: int) -> tuple[int, int, int]:
    """Consume the hunk starting at ``lines[index]``.

    Returns the index after the hunk and its added and removed line counts.
    """
    match = _HUNK_RE.match(lines[index])
    if match is None:
        raise DiffParseError(f"line {index + 1}: malformed hunk header")
    old_left = int(match["old_count"] or "1")
    new_left = int(match["new_count"] or "1")
    if old_left == 0 and new_left == 0:
        raise DiffParseError(f"line {index + 1}: empty hunk")

    added = removed = 0
    index += 1
    while old_left or new_left:
        if index >= len(lines):
            raise DiffParseError("unexpected end of diff inside hunk")
        line = lines[index]
        marker = line[:1]
        if marker == " " and old_left and new_left:
            old_left -= 1
            new_left -= 1
        elif marker == "-" and old_left:
            old_left -= 1
            removed += 1
        elif marker == "+" and new_left:
            new_left -= 1
            added += 1
        elif marker != "\\":
            raise DiffParseError(
                f"line {index + 1}: unexpected line in hunk: {line!r}"
            )
        index += 1
    # A trailing "\ No newline at end of file" marker belongs to this hunk.
    while index < len(lines) and lines[index].startswith("\\"):
        index += 1
    return index, added, removed


def _header_path(line: str, prefix: str, line_number: int) -> str:
    """Extract the path from a ``---``/``+++`` header line."""
    path = line[4:].split("\t", 1)[0]
    if path.startswith('"'):
        raise DiffParseError(f"line {line_number}: quoted paths are not supported")
    if path != DEV_NULL and path.startswith(prefix):
        path = path[len(prefix):]
    if not path or path.isspace():
        raise DiffParseError(f"line {line_number}: missing path in file header")
    return path


def _file_stat(
    old: str, new: str, added: int, removed: int, line_number: int
) -> FileDiffStat:
    if old == DEV_NULL and new == DEV_NULL:
        raise DiffParseError(
            f"line {line_number}: both sides of file header are {DEV_NULL}"
        )
    if old == DEV_NULL:
        return FileDiffStat(new, None, "added", added, removed)
    if new == DEV_NULL:
        return FileDiffStat(old, old, "deleted", added, removed)
    status = "modified" if old == new else "renamed"
    return FileDiffStat(new, old, status, added, removed)


def _check_path(value: object, name: str) -> None:
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a str, got {type(value).__name__}")
    if not value or value.isspace():
        raise ValueError(f"{name} must be a non-empty path")
    if "\x00" in value:
        raise ValueError(f"{name} must not contain NUL characters")


def _check_count(value: object, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}")
    if value < 0:
        raise ValueError(f"{name} must be non-negative, got {value}")
