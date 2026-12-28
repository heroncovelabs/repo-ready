"""Summarise unified diffs into added/removed line counts (variant d28b-175).

Pure standard library.  :func:`summarize_unified_diff` parses the text of a
unified diff, as produced by ``diff -u`` or ``git diff``, and returns a
:class:`DiffSummary` with per-path and per-extension line counts.

Parsing rules:

- a file starts with a ``--- <old>`` line immediately followed by a
  ``+++ <new>`` line; anything after a tab (a timestamp) is dropped and the
  ``a/`` / ``b/`` prefixes used by git are removed;
- the reported path is the new path, or the old path when the file was
  deleted (new path ``/dev/null``);
- each ``@@ -l[,n] +l[,n] @@`` hunk header announces how many old and new
  lines follow, and the hunk body must match those counts exactly;
- inside a hunk, ``+`` lines are added, ``-`` lines are removed, and `` ``
  (or empty) lines are context; ``\\ No newline at end of file`` markers
  are ignored;
- other lines outside hunks (``diff --git``, ``index``, ``Binary files
  ...``) are ignored, but a stray ``+`` or ``-`` line is an error.

Malformed input raises :class:`ValueError`; a non-string input raises
:class:`TypeError`.  Files are ordered by path and extensions by extension,
and a path that appears several times is merged, so the output is
deterministic.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import PurePosixPath

__all__ = [
    "DEV_NULL",
    "DiffSummary",
    "ExtensionDiffStat",
    "FileDiffStat",
    "extension_of",
    "summarize_unified_diff",
]

DEV_NULL = "/dev/null"

_HUNK_RE = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")


@dataclass(frozen=True)
class FileDiffStat:
    """Line counts for one path; ``extension`` is lower-case, ``""`` if none."""

    path: str
    extension: str
    added: int
    removed: int


@dataclass(frozen=True)
class ExtensionDiffStat:
    """Line counts summed over every path sharing one extension."""

    extension: str
    files: int
    added: int
    removed: int


@dataclass(frozen=True)
class DiffSummary:
    """Per-path and per-extension counts plus overall totals."""

    files: tuple[FileDiffStat, ...]
    extensions: tuple[ExtensionDiffStat, ...]
    total_added: int
    total_removed: int


def extension_of(path: str) -> str:
    """Return the lower-case extension of ``path`` including the dot, or ``""``."""
    if not isinstance(path, str):
        raise TypeError(f"path must be a string, got {type(path).__name__}")
    return PurePosixPath(path).suffix.lower()


def _header_path(line: str, marker: str, line_no: int) -> str:
    raw = line[len(marker) :].split("\t", 1)[0].strip()
    if not raw:
        raise ValueError(f"line {line_no}: missing path after {marker.strip()!r}")
    if raw == DEV_NULL:
        return raw
    prefix = "a/" if marker == "--- " else "b/"
    if raw.startswith(prefix) and len(raw) > len(prefix):
        raw = raw[len(prefix) :]
    return raw


def _parse_hunk_header(line: str, line_no: int) -> tuple[int, int]:
    match = _HUNK_RE.match(line)
    if match is None:
        raise ValueError(f"line {line_no}: malformed hunk header {line!r}")
    old_count = 1 if match.group(2) is None else int(match.group(2))
    new_count = 1 if match.group(4) is None else int(match.group(4))
    return old_count, new_count


def summarize_unified_diff(diff_text: str) -> DiffSummary:
    """Parse ``diff_text`` and count added/removed lines per path and extension."""
    if not isinstance(diff_text, str):
        raise TypeError(f"diff_text must be a string, got {type(diff_text).__name__}")

    counts: dict[str, list[int]] = {}
    current: list[int] | None = None
    old_left = new_left = 0
    lines = diff_text.splitlines()
    index = 0
    while index < len(lines):
        line = lines[index]
        line_no = index + 1
        index += 1

        if old_left or new_left:
            if line.startswith("\\"):
                continue
            kind = line[:1] or " "
            if kind == "+" and new_left:
                new_left -= 1
                current[0] += 1
            elif kind == "-" and old_left:
                old_left -= 1
                current[1] += 1
            elif kind == " " and old_left and new_left:
                old_left -= 1
                new_left -= 1
            else:
                raise ValueError(f"line {line_no}: unexpected hunk line {line!r}")
            continue

        if line.startswith("--- "):
            if index >= len(lines) or not lines[index].startswith("+++ "):
                raise ValueError(f"line {line_no}: '---' header not followed by '+++'")
            old_path = _header_path(line, "--- ", line_no)
            new_path = _header_path(lines[index], "+++ ", line_no + 1)
            index += 1
            if old_path == DEV_NULL and new_path == DEV_NULL:
                raise ValueError(f"line {line_no}: both paths are {DEV_NULL}")
            path = old_path if new_path == DEV_NULL else new_path
            current = counts.setdefault(path, [0, 0])
        elif line.startswith("@@"):
            if current is None:
                raise ValueError(f"line {line_no}: hunk before any file header")
            old_left, new_left = _parse_hunk_header(line, line_no)
        elif line.startswith(("+", "-")):
            raise ValueError(f"line {line_no}: change line outside a hunk {line!r}")

    if old_left or new_left:
        raise ValueError(
            f"truncated hunk: {old_left} old and {new_left} new lines missing"
        )

    files = tuple(
        FileDiffStat(path, extension_of(path), added, removed)
        for path, (added, removed) in sorted(counts.items())
    )
    by_extension: dict[str, list[int]] = {}
    for stat in files:
        totals = by_extension.setdefault(stat.extension, [0, 0, 0])
        totals[0] += 1
        totals[1] += stat.added
        totals[2] += stat.removed
    extensions = tuple(
        ExtensionDiffStat(ext, n_files, added, removed)
        for ext, (n_files, added, removed) in sorted(by_extension.items())
    )
    return DiffSummary(
        files=files,
        extensions=extensions,
        total_added=sum(stat.added for stat in files),
        total_removed=sum(stat.removed for stat in files),
    )
