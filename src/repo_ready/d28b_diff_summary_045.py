"""Stdlib-only summary of added and removed lines in a unified diff.

``parse_unified_diff`` reads the unified diff syntax emitted by Git and by
``diff -u``.  Hunk bodies are counted using the line counts declared in each
``@@`` header, so content lines that look like headers (for example a removed
line ``-- comment``) are never mistaken for file metadata.

Paths are the *new* side of each file section (or the old side for deletions),
with Git's ``a/`` and ``b/`` prefixes removed.  Repeated paths are merged.  The
result is sorted by path, and extension totals are sorted by extension, so the
output is deterministic.  Quoted (C-style escaped) paths are rejected.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import PurePosixPath

__all__ = [
    "DiffFileStats",
    "ExtensionStats",
    "DiffSummary",
    "parse_unified_diff",
    "summarize_by_extension",
]

_DEV_NULL = "/dev/null"
_HUNK_RE = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")


def _check_count(name: str, value: object) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}")
    if value < 0:
        raise ValueError(f"{name} must be non-negative, got {value}")


@dataclass(frozen=True)
class DiffFileStats:
    """Added and removed line counts for one repository path."""

    path: str
    added: int = 0
    removed: int = 0

    def __post_init__(self) -> None:
        if not isinstance(self.path, str):
            raise TypeError(f"path must be a str, got {type(self.path).__name__}")
        if not self.path:
            raise ValueError("path must be non-empty")
        _check_count("added", self.added)
        _check_count("removed", self.removed)

    @property
    def extension(self) -> str:
        """Final suffix of the path such as ``.py``, or ``""`` if none."""
        return PurePosixPath(self.path).suffix


@dataclass(frozen=True)
class ExtensionStats:
    """Added and removed line counts summed over one file extension."""

    extension: str
    added: int = 0
    removed: int = 0
    files: int = 0

    def __post_init__(self) -> None:
        if not isinstance(self.extension, str):
            raise TypeError(
                f"extension must be a str, got {type(self.extension).__name__}"
            )
        _check_count("added", self.added)
        _check_count("removed", self.removed)
        _check_count("files", self.files)


@dataclass(frozen=True)
class DiffSummary:
    """Parsed diff: per-path stats sorted by path, plus per-extension totals."""

    files: tuple[DiffFileStats, ...] = ()
    by_extension: tuple[ExtensionStats, ...] = ()

    @property
    def total_added(self) -> int:
        return sum(item.added for item in self.files)

    @property
    def total_removed(self) -> int:
        return sum(item.removed for item in self.files)


@dataclass
class _Section:
    """Mutable state for one file section while the diff is being read."""

    header_path: str | None = None
    old: str | None = None
    new: str | None = None
    saw_old: bool = False
    added: int = 0
    removed: int = 0
    old_left: int = 0
    new_left: int = 0

    def consume(self, line: str) -> None:
        """Count one line of a hunk body using the remaining header counts."""
        if line.startswith("\\"):
            return
        if line.startswith("+"):
            self.new_left -= 1
            self.added += 1
        elif line.startswith("-"):
            self.old_left -= 1
            self.removed += 1
        elif line == "" or line.startswith(" "):
            self.old_left -= 1
            self.new_left -= 1
        else:
            raise ValueError(f"unexpected line inside hunk: {line!r}")
        if self.old_left < 0 or self.new_left < 0:
            raise ValueError("hunk contains more lines than its header declares")


def _header_path(raw: str) -> str:
    path = raw.split("\t", 1)[0]
    if path == _DEV_NULL:
        return path
    if path.startswith('"'):
        raise ValueError(f"quoted diff paths are not supported: {raw!r}")
    if path.startswith(("a/", "b/")):
        path = path[2:]
    if not path:
        raise ValueError("diff header has an empty path")
    return path


def _section_path(section: _Section) -> str:
    if section.new is not None and section.new != _DEV_NULL:
        return section.new
    if section.old is not None and section.old != _DEV_NULL:
        return section.old
    if section.header_path is not None:
        return section.header_path
    raise ValueError("diff section has no path")


def parse_unified_diff(text: str) -> DiffSummary:
    """Parse unified diff text and count added and removed lines per path.

    Raises ``TypeError`` if ``text`` is not a ``str`` and ``ValueError`` for
    malformed diffs, such as hunks without a file header, truncated or
    overlong hunks, or quoted paths.
    """
    if not isinstance(text, str):
        raise TypeError(f"text must be a str, got {type(text).__name__}")

    sections: list[_Section] = []
    current: _Section | None = None
    for raw in text.split("\n"):
        line = raw[:-1] if raw.endswith("\r") else raw
        if current is not None and (current.old_left or current.new_left):
            current.consume(line)
            continue
        if line.startswith("diff --git "):
            marker = line.rfind(" b/")
            if marker == -1:
                raise ValueError(f"malformed diff --git header: {line!r}")
            current = _Section(header_path=line[marker + 3 :])
            sections.append(current)
        elif line.startswith("--- "):
            if current is None or current.saw_old:
                current = _Section()
                sections.append(current)
            current.saw_old = True
            current.old = _header_path(line[4:])
        elif line.startswith("+++ "):
            if current is None or not current.saw_old:
                raise ValueError("'+++' header without preceding '---'")
            current.new = _header_path(line[4:])
        elif line.startswith("@@"):
            match = _HUNK_RE.match(line)
            if match is None:
                raise ValueError(f"malformed hunk header: {line!r}")
            if current is None or (current.old is None and current.header_path is None):
                raise ValueError("hunk appears before a file header")
            old_count, new_count = match.group(2), match.group(4)
            current.old_left = int(old_count) if old_count is not None else 1
            current.new_left = int(new_count) if new_count is not None else 1
        # Other lines (index, mode, rename, Binary files, blank) carry no counts.

    if current is not None and (current.old_left or current.new_left):
        raise ValueError("diff ends inside a truncated hunk")

    merged: dict[str, list[int]] = {}
    for section in sections:
        path = _section_path(section)
        totals = merged.setdefault(path, [0, 0])
        totals[0] += section.added
        totals[1] += section.removed

    files = tuple(
        DiffFileStats(path=path, added=added, removed=removed)
        for path, (added, removed) in sorted(merged.items())
    )
    return DiffSummary(files=files, by_extension=summarize_by_extension(files))


def summarize_by_extension(files: Iterable[DiffFileStats]) -> tuple[ExtensionStats, ...]:
    """Sum added, removed and file counts per extension, sorted by extension."""
    totals: dict[str, list[int]] = {}
    for item in files:
        if not isinstance(item, DiffFileStats):
            raise TypeError(
                f"files must contain DiffFileStats, got {type(item).__name__}"
            )
        entry = totals.setdefault(item.extension, [0, 0, 0])
        entry[0] += item.added
        entry[1] += item.removed
        entry[2] += 1
    return tuple(
        ExtensionStats(extension=ext, added=a, removed=r, files=n)
        for ext, (a, r, n) in sorted(totals.items())
    )
