"""Summarize added/removed line counts from a unified diff (variant d28b-065).

The parser reads ``---``/``+++`` file headers and ``@@`` hunks, counting
``+`` and ``-`` body lines per file.  Each file is reported under its new
path, or its old path when the file was deleted.  Git metadata lines such as
``diff --git`` or ``index`` are accepted and ignored.  Structural problems
(hunks without a file header, unbalanced headers, hunks whose bodies do not
match their declared line counts, unsafe paths) raise :class:`ValueError`.

Results are sorted by path and by extension so output is deterministic.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import PurePosixPath

__all__ = [
    "DiffSummary",
    "ExtensionStat",
    "FileStat",
    "parse_unified_diff",
    "summarize_by_extension",
    "summarize_diff",
]

_DEV_NULL = "/dev/null"
_HUNK_RE = re.compile(
    r"^@@ -(?P<old_start>\d+)(?:,(?P<old_count>\d+))? "
    r"\+(?P<new_start>\d+)(?:,(?P<new_count>\d+))? @@"
)


@dataclass(frozen=True)
class FileStat:
    """Added/removed line counts for one file."""

    path: str
    added: int
    removed: int

    @property
    def extension(self) -> str:
        """Lower-cased suffix such as ``".py"``, or ``""`` when absent."""
        return PurePosixPath(self.path).suffix.lower()


@dataclass(frozen=True)
class ExtensionStat:
    """Aggregated counts for all files sharing one extension."""

    extension: str
    files: int
    added: int
    removed: int


@dataclass(frozen=True)
class DiffSummary:
    """Per-path and per-extension counts plus overall totals."""

    files: tuple[FileStat, ...]
    extensions: tuple[ExtensionStat, ...]
    added: int
    removed: int


def parse_unified_diff(diff_text: str) -> tuple[FileStat, ...]:
    """Return per-file line counts for ``diff_text`` sorted by path.

    Repeated sections for the same path are merged.  Raises :class:`TypeError`
    for non-string input and :class:`ValueError` for malformed diffs.
    """
    if not isinstance(diff_text, str):
        raise TypeError("diff_text must be a string")

    counts: dict[str, list[int]] = {}
    current: str | None = None
    lines = diff_text.splitlines()
    index = 0
    while index < len(lines):
        line = lines[index]
        lineno = index + 1

        if line.startswith("--- "):
            if index + 1 >= len(lines) or not lines[index + 1].startswith("+++ "):
                raise ValueError(f"line {lineno}: '---' header not followed by '+++'")
            current = _section_path(line[4:], lines[index + 1][4:], lineno)
            counts.setdefault(current, [0, 0])
            index += 2
            continue

        if line.startswith("+++ "):
            raise ValueError(f"line {lineno}: '+++' header without preceding '---'")

        if line.startswith("@@"):
            if current is None:
                raise ValueError(f"line {lineno}: hunk before any file header")
            index, added, removed = _read_hunk(lines, index)
            counts[current][0] += added
            counts[current][1] += removed
            continue

        index += 1

    return tuple(
        FileStat(path=path, added=added, removed=removed)
        for path, (added, removed) in sorted(counts.items())
    )


def summarize_by_extension(stats: Iterable[FileStat]) -> tuple[ExtensionStat, ...]:
    """Aggregate ``stats`` by file extension, sorted by extension."""
    totals: dict[str, list[int]] = {}
    for stat in stats:
        if not isinstance(stat, FileStat):
            raise TypeError("stats must contain only FileStat instances")
        entry = totals.setdefault(stat.extension, [0, 0, 0])
        entry[0] += 1
        entry[1] += stat.added
        entry[2] += stat.removed
    return tuple(
        ExtensionStat(extension=ext, files=files, added=added, removed=removed)
        for ext, (files, added, removed) in sorted(totals.items())
    )


def summarize_diff(diff_text: str) -> DiffSummary:
    """Parse ``diff_text`` and return per-path, per-extension and total counts."""
    files = parse_unified_diff(diff_text)
    return DiffSummary(
        files=files,
        extensions=summarize_by_extension(files),
        added=sum(stat.added for stat in files),
        removed=sum(stat.removed for stat in files),
    )


def _section_path(old_raw: str, new_raw: str, lineno: int) -> str:
    old = _header_path(old_raw, lineno)
    new = _header_path(new_raw, lineno + 1)
    if new is not None:
        return new
    if old is not None:
        return old
    raise ValueError(f"line {lineno}: both file headers are {_DEV_NULL}")


def _header_path(raw: str, lineno: int) -> str | None:
    """Return the normalized path from a header, or ``None`` for /dev/null."""
    # A literal tab separates an optional timestamp from the path.
    token = raw.split("\t", 1)[0].strip()
    if token == _DEV_NULL:
        return None
    if token.startswith(("a/", "b/")):
        token = token[2:]
    if not token:
        raise ValueError(f"line {lineno}: empty path in file header")
    if '"' in token:
        raise ValueError(f"line {lineno}: quoted paths are not supported: {token!r}")
    if "\x00" in token:
        raise ValueError(f"line {lineno}: path contains a NUL character")
    if token.startswith("/"):
        raise ValueError(f"line {lineno}: absolute path not allowed: {token!r}")
    parts = [part for part in token.split("/") if part not in ("", ".")]
    if ".." in parts:
        raise ValueError(f"line {lineno}: path escapes repository: {token!r}")
    if not parts:
        raise ValueError(f"line {lineno}: empty path in file header")
    return "/".join(parts)


def _read_hunk(lines: list[str], index: int) -> tuple[int, int, int]:
    """Consume the hunk at ``index``; return (next_index, added, removed)."""
    header = lines[index]
    match = _HUNK_RE.match(header)
    if match is None:
        raise ValueError(f"line {index + 1}: malformed hunk header: {header!r}")
    old_remaining = int(match.group("old_count") or 1)
    new_remaining = int(match.group("new_count") or 1)
    added = removed = 0
    index += 1
    while old_remaining > 0 or new_remaining > 0:
        if index >= len(lines):
            raise ValueError("unexpected end of diff inside hunk")
        line = lines[index]
        if line.startswith("\\"):
            # "\ No newline at end of file" marker.
            index += 1
            continue
        if line.startswith("+"):
            added += 1
            new_remaining -= 1
        elif line.startswith("-"):
            removed += 1
            old_remaining -= 1
        elif line.startswith(" ") or line == "":
            old_remaining -= 1
            new_remaining -= 1
        else:
            raise ValueError(f"line {index + 1}: unexpected line inside hunk: {line!r}")
        if old_remaining < 0 or new_remaining < 0:
            raise ValueError(f"line {index + 1}: hunk body exceeds declared line counts")
        index += 1
    while index < len(lines) and lines[index].startswith("\\"):
        index += 1
    return index, added, removed
