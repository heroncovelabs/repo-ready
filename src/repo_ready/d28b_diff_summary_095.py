"""Summarize a unified diff as added/removed line counts per path and extension.

Pure standard library.  :func:`parse_unified_diff` reads the text of a
unified diff (as produced by ``git diff`` or ``diff -u``) and returns one
:class:`FileDiffStats` per changed path:

- the path comes from the ``+++`` header, or from the ``---`` header when the
  file was deleted (``+++ /dev/null``); ``a/`` and ``b/`` prefixes and
  tab-separated timestamps are stripped;
- hunk bodies are consumed using the line counts of their ``@@`` header, so a
  removed line that reads ``-- x`` is never mistaken for a file header;
- other lines outside hunks (``diff --git``, ``index``, mode lines, ...) are
  ignored, and a path that appears more than once is merged.

:func:`summarize_by_extension` groups those stats by lower-cased file
extension (``""`` when there is none) and :func:`summarize_diff` does both.

Malformed input raises :class:`ValueError`: a ``---`` header without its
``+++``, a hunk before any file header, a bad ``@@`` header, an unexpected
line inside a hunk, or a hunk cut short.  Results are sorted by path or
extension, so the output is deterministic.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import PurePosixPath

__all__ = [
    "DiffSummary",
    "ExtensionStats",
    "FileDiffStats",
    "parse_unified_diff",
    "summarize_by_extension",
    "summarize_diff",
]

_DEV_NULL = "/dev/null"
_HUNK_RE = re.compile(r"^@@ -\d+(?:,(\d+))? \+\d+(?:,(\d+))? @@")


def _check_count(name: str, value: object) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}")
    if value < 0:
        raise ValueError(f"{name} must be non-negative, got {value}")


@dataclass(frozen=True)
class FileDiffStats:
    """Added and removed line counts for one path."""

    path: str
    added: int
    removed: int

    def __post_init__(self) -> None:
        if not isinstance(self.path, str) or not self.path:
            raise ValueError("path must be a non-empty string")
        _check_count("added", self.added)
        _check_count("removed", self.removed)

    @property
    def extension(self) -> str:
        """Lower-cased suffix of the file name, such as ``".py"``, or ``""``."""
        return PurePosixPath(self.path).suffix.lower()


@dataclass(frozen=True)
class ExtensionStats:
    """Line counts summed over every changed file sharing an extension."""

    extension: str
    files: int
    added: int
    removed: int


@dataclass(frozen=True)
class DiffSummary:
    """Per-path and per-extension stats plus overall totals."""

    files: tuple[FileDiffStats, ...]
    extensions: tuple[ExtensionStats, ...]
    total_added: int
    total_removed: int


def _header_path(line: str, prefix: str) -> str:
    path = line[len(prefix):].split("\t", 1)[0].strip()
    if not path:
        raise ValueError(f"missing path in header: {line!r}")
    if path != _DEV_NULL and path[:2] in ("a/", "b/"):
        path = path[2:]
    if not path:
        raise ValueError(f"missing path in header: {line!r}")
    return path


def parse_unified_diff(text: str) -> tuple[FileDiffStats, ...]:
    """Return per-path line counts of a unified diff, sorted by path."""
    if not isinstance(text, str):
        raise TypeError(f"text must be a str, got {type(text).__name__}")

    counts: dict[str, list[int]] = {}
    old_path: str | None = None
    current: list[int] | None = None
    old_left = new_left = 0

    for number, line in enumerate(text.splitlines(), start=1):
        if old_left or new_left:
            if line.startswith("\\"):
                continue
            tag = line[:1]
            if tag == "+":
                new_left -= 1
                current[0] += 1
            elif tag == "-":
                old_left -= 1
                current[1] += 1
            elif tag in (" ", ""):
                old_left -= 1
                new_left -= 1
            else:
                raise ValueError(f"line {number}: unexpected line in hunk: {line!r}")
            if old_left < 0 or new_left < 0:
                raise ValueError(f"line {number}: hunk has more lines than its header")
            continue

        if old_path is not None:
            if not line.startswith("+++ "):
                raise ValueError(f"line {number}: expected '+++' after '---' header")
            new_path = _header_path(line, "+++ ")
            path = old_path if new_path == _DEV_NULL else new_path
            if path == _DEV_NULL:
                raise ValueError(f"line {number}: both sides of the diff are /dev/null")
            current = counts.setdefault(path, [0, 0])
            old_path = None
        elif line.startswith("--- "):
            old_path = _header_path(line, "--- ")
        elif line.startswith("@@"):
            match = _HUNK_RE.match(line)
            if match is None:
                raise ValueError(f"line {number}: malformed hunk header: {line!r}")
            if current is None:
                raise ValueError(f"line {number}: hunk before any file header")
            old_count, new_count = match.groups()
            old_left = 1 if old_count is None else int(old_count)
            new_left = 1 if new_count is None else int(new_count)

    if old_path is not None:
        raise ValueError("diff ends after a '---' header without '+++'")
    if old_left or new_left:
        raise ValueError("diff ends inside a hunk")

    return tuple(
        FileDiffStats(path, added, removed)
        for path, (added, removed) in sorted(counts.items())
    )


def summarize_by_extension(
    files: Iterable[FileDiffStats],
) -> tuple[ExtensionStats, ...]:
    """Group file stats by extension, sorted by extension."""
    totals: dict[str, list[int]] = {}
    for item in files:
        if not isinstance(item, FileDiffStats):
            raise TypeError(f"expected FileDiffStats, got {type(item).__name__}")
        entry = totals.setdefault(item.extension, [0, 0, 0])
        entry[0] += 1
        entry[1] += item.added
        entry[2] += item.removed
    return tuple(
        ExtensionStats(extension, count, added, removed)
        for extension, (count, added, removed) in sorted(totals.items())
    )


def summarize_diff(text: str) -> DiffSummary:
    """Parse ``text`` and return per-path, per-extension and total counts."""
    files = parse_unified_diff(text)
    return DiffSummary(
        files=files,
        extensions=summarize_by_extension(files),
        total_added=sum(item.added for item in files),
        total_removed=sum(item.removed for item in files),
    )
