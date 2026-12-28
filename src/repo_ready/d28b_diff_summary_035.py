"""Summarise a unified diff as added/removed line counts per path and extension.

Pure standard library.  :func:`parse_diff_stats` reads unified diff text, such
as the output of ``git diff`` or ``diff -u``, and returns one
:class:`FileDiffStat` per changed path.  :func:`summarize_diff` additionally
groups those counts by file extension into a :class:`DiffSummary`.

Parsing rules:

- a file starts with a ``--- <old>`` line immediately followed by a
  ``+++ <new>`` line; ``a/`` and ``b/`` prefixes and trailing tab-separated
  timestamps are stripped, and ``/dev/null`` marks an added or deleted file;
- each ``@@ -start[,count] +start[,count] @@`` hunk is read until its declared
  old and new line counts are used up; a blank line inside a hunk counts as
  an empty context line and ``\\ No newline at end of file`` is ignored;
- any other line outside a hunk (``diff --git``, ``index``, mode lines,
  ``Binary files ...``, commit messages) is ignored.

Malformed input raises :class:`ValueError`.  Repeated paths are merged, files
are ordered by path and extensions by extension name, so the output is
deterministic.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import PurePosixPath

__all__ = [
    "DiffSummary",
    "ExtensionStat",
    "FileDiffStat",
    "parse_diff_stats",
    "summarize_diff",
]

DEV_NULL = "/dev/null"

_HUNK_RE = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@(?: .*)?$")


@dataclass(frozen=True)
class FileDiffStat:
    """Line counts for one changed path."""

    path: str
    added: int
    removed: int


@dataclass(frozen=True)
class ExtensionStat:
    """Line counts for all changed paths sharing one extension.

    ``extension`` is the lower-cased suffix including the dot, such as
    ``".py"``, or ``""`` for paths without one.
    """

    extension: str
    files: int
    added: int
    removed: int


@dataclass(frozen=True)
class DiffSummary:
    """Per-path and per-extension counts plus overall totals."""

    files: tuple[FileDiffStat, ...]
    extensions: tuple[ExtensionStat, ...]
    total_added: int
    total_removed: int


def _header_path(line: str, marker: str, line_no: int) -> str:
    raw = line[len(marker) :].split("\t", 1)[0].strip()
    if not raw:
        raise ValueError(f"line {line_no}: missing path in {marker.strip()!r} header")
    if raw == DEV_NULL:
        return raw
    for prefix in ("a/", "b/"):
        if raw.startswith(prefix) and len(raw) > len(prefix):
            return raw[len(prefix) :]
    return raw


def _parse_hunk_header(line: str, line_no: int) -> tuple[int, int]:
    match = _HUNK_RE.match(line)
    if match is None:
        raise ValueError(f"line {line_no}: malformed hunk header {line!r}")
    old_start, old_count, new_start, new_count = (
        int(group) if group is not None else 1 for group in match.groups()
    )
    if old_count == 0 and new_count == 0:
        raise ValueError(f"line {line_no}: hunk changes no lines")
    for start, count in ((old_start, old_count), (new_start, new_count)):
        if count > 0 and start == 0:
            raise ValueError(f"line {line_no}: hunk range starts at line 0")
    return old_count, new_count


def parse_diff_stats(diff_text: str) -> tuple[FileDiffStat, ...]:
    """Return added/removed line counts per path, ordered by path."""
    if not isinstance(diff_text, str):
        raise TypeError(f"diff_text must be a str, not {type(diff_text).__name__}")

    totals: dict[str, list[int]] = {}
    current: list[int] | None = None
    old_left = new_left = 0
    lines = diff_text.splitlines()
    index = 0
    while index < len(lines):
        line = lines[index]
        line_no = index + 1
        index += 1

        if old_left or new_left:
            tag = line[:1]
            if tag in ("", " "):
                old_left -= 1
                new_left -= 1
            elif tag == "-":
                old_left -= 1
                current[1] += 1  # type: ignore[index]
            elif tag == "+":
                new_left -= 1
                current[0] += 1  # type: ignore[index]
            elif tag == "\\":
                continue
            else:
                raise ValueError(f"line {line_no}: hunk ended before its declared line counts")
            if old_left < 0 or new_left < 0:
                raise ValueError(f"line {line_no}: hunk has more lines than its header declares")
            continue

        if line.startswith("--- "):
            if index >= len(lines) or not lines[index].startswith("+++ "):
                raise ValueError(f"line {line_no}: '---' header is not followed by '+++'")
            old_path = _header_path(line, "--- ", line_no)
            new_path = _header_path(lines[index], "+++ ", line_no + 1)
            index += 1
            path = old_path if new_path == DEV_NULL else new_path
            if path == DEV_NULL:
                raise ValueError(f"line {line_no}: both sides of the file header are {DEV_NULL}")
            current = totals.setdefault(path, [0, 0])
        elif line.startswith("+++ "):
            raise ValueError(f"line {line_no}: '+++' header without a preceding '---'")
        elif line.startswith("@@"):
            if current is None:
                raise ValueError(f"line {line_no}: hunk before any file header")
            old_left, new_left = _parse_hunk_header(line, line_no)

    if old_left or new_left:
        raise ValueError("diff ended before the last hunk's declared line counts")

    return tuple(
        FileDiffStat(path=path, added=added, removed=removed)
        for path, (added, removed) in sorted(totals.items())
    )


def _extension(path: str) -> str:
    return PurePosixPath(path).suffix.lower()


def summarize_diff(diff_text: str) -> DiffSummary:
    """Return per-path and per-extension line counts for ``diff_text``."""
    files = parse_diff_stats(diff_text)
    by_extension: dict[str, list[int]] = {}
    for stat in files:
        bucket = by_extension.setdefault(_extension(stat.path), [0, 0, 0])
        bucket[0] += 1
        bucket[1] += stat.added
        bucket[2] += stat.removed
    extensions = tuple(
        ExtensionStat(extension=ext, files=count, added=added, removed=removed)
        for ext, (count, added, removed) in sorted(by_extension.items())
    )
    return DiffSummary(
        files=files,
        extensions=extensions,
        total_added=sum(stat.added for stat in files),
        total_removed=sum(stat.removed for stat in files),
    )
