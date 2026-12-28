"""Summarise unified diffs into added/removed line counts per path and extension.

Pure standard library.  :func:`summarize_diff` parses the text of a unified
diff (as produced by ``git diff`` or ``diff -u``):

- a file section starts with a ``--- <old>`` header immediately followed by a
  ``+++ <new>`` header; ``a/`` and ``b/`` prefixes and tab-separated
  timestamps are stripped, and ``/dev/null`` marks a created or deleted file;
- each ``@@ -start[,count] +start[,count] @@`` hunk header must be followed by
  exactly the announced number of old and new lines;
- any other line outside a hunk (``diff --git``, ``index``, mode lines,
  ``Binary files ... differ``) is metadata and ignored.

Malformed input raises :class:`ValueError`.  Sections touching the same path
are merged.  Files are ordered by path and extensions by extension name, so
the output is independent of section order.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import PurePosixPath

__all__ = [
    "DiffSummary",
    "ExtensionDiffStat",
    "FileDiffStat",
    "summarize_diff",
]

DEV_NULL = "/dev/null"

_HUNK_HEADER = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")


@dataclass(frozen=True)
class FileDiffStat:
    """Line counts for a single path."""

    path: str
    extension: str
    added: int
    removed: int


@dataclass(frozen=True)
class ExtensionDiffStat:
    """Line counts aggregated over every path sharing an extension."""

    extension: str
    files: int
    added: int
    removed: int


@dataclass(frozen=True)
class DiffSummary:
    """Per-path and per-extension totals of a unified diff."""

    files: tuple[FileDiffStat, ...]
    extensions: tuple[ExtensionDiffStat, ...]
    added: int
    removed: int


def summarize_diff(diff_text: str) -> DiffSummary:
    """Parse ``diff_text`` and return its :class:`DiffSummary`."""
    if not isinstance(diff_text, str):
        raise TypeError(f"diff_text must be a str, not {type(diff_text).__name__}")

    counts: dict[str, list[int]] = {}
    lines = diff_text.splitlines()
    path: str | None = None
    index = 0
    while index < len(lines):
        line = lines[index]
        line_no = index + 1
        if line.startswith("--- "):
            if index + 1 >= len(lines) or not lines[index + 1].startswith("+++ "):
                raise ValueError(f"line {line_no}: '---' header not followed by '+++' header")
            path = _section_path(line[4:], lines[index + 1][4:], line_no)
            counts.setdefault(path, [0, 0])
            index += 2
        elif line.startswith("+++ "):
            raise ValueError(f"line {line_no}: '+++' header without preceding '---' header")
        elif line.startswith("@@"):
            if path is None:
                raise ValueError(f"line {line_no}: hunk before any file header")
            added, removed, index = _read_hunk(lines, index)
            counts[path][0] += added
            counts[path][1] += removed
        else:
            index += 1

    files = tuple(
        FileDiffStat(path=p, extension=_extension(p), added=a, removed=r)
        for p, (a, r) in sorted(counts.items())
    )
    by_extension: dict[str, list[int]] = {}
    for stat in files:
        totals = by_extension.setdefault(stat.extension, [0, 0, 0])
        totals[0] += 1
        totals[1] += stat.added
        totals[2] += stat.removed
    extensions = tuple(
        ExtensionDiffStat(extension=ext, files=n, added=a, removed=r)
        for ext, (n, a, r) in sorted(by_extension.items())
    )
    return DiffSummary(
        files=files,
        extensions=extensions,
        added=sum(stat.added for stat in files),
        removed=sum(stat.removed for stat in files),
    )


def _section_path(old_header: str, new_header: str, line_no: int) -> str:
    old = _header_path(old_header, "a/", line_no)
    new = _header_path(new_header, "b/", line_no + 1)
    if new != DEV_NULL:
        return new
    if old != DEV_NULL:
        return old
    raise ValueError(f"line {line_no}: both file headers are {DEV_NULL}")


def _header_path(header: str, prefix: str, line_no: int) -> str:
    path = header.split("\t", 1)[0].strip()
    if path != DEV_NULL and path.startswith(prefix):
        path = path[len(prefix):]
    if not path:
        raise ValueError(f"line {line_no}: empty path in file header")
    return path


def _read_hunk(lines: list[str], index: int) -> tuple[int, int, int]:
    """Consume the hunk at ``lines[index]``; return added, removed, next index."""
    header_no = index + 1
    match = _HUNK_HEADER.match(lines[index])
    if match is None:
        raise ValueError(f"line {header_no}: malformed hunk header {lines[index]!r}")
    old_left = int(match.group(2) or "1")
    new_left = int(match.group(4) or "1")
    added = removed = 0
    index += 1
    while old_left or new_left:
        if index >= len(lines):
            raise ValueError(f"line {header_no}: hunk ends before its announced line counts")
        line = lines[index]
        marker = line[:1]
        if marker == "+":
            new_left -= 1
            added += 1
        elif marker == "-":
            old_left -= 1
            removed += 1
        elif marker in (" ", ""):
            old_left -= 1
            new_left -= 1
        elif marker != "\\":
            raise ValueError(f"line {index + 1}: unexpected line in hunk {line!r}")
        if old_left < 0 or new_left < 0:
            raise ValueError(f"line {header_no}: hunk has more lines than announced")
        index += 1
    while index < len(lines) and lines[index].startswith("\\"):
        index += 1
    return added, removed, index


def _extension(path: str) -> str:
    return PurePosixPath(path).suffix.lower()
