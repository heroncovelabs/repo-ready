"""Summarise unified diffs into added/removed line counts (variant d28b-165).

The parser reads ``---``/``+++`` file headers and ``@@`` hunk headers, then
counts ``+`` and ``-`` lines inside each hunk using the hunk's declared line
counts.  Lines outside hunks (``diff --git``, ``index``, mode lines, commit
messages, ``Binary files ... differ``) are ignored.

Paths are taken from the new side of the diff, falling back to the old side
for deletions.  Git's ``a/`` and ``b/`` prefixes and trailing tab-separated
timestamps are stripped.  Results are merged per path and sorted, so the
output is deterministic regardless of the order files appear in the diff.

Malformed input (orphan hunks, truncated hunks, bad hunk headers, unexpected
lines inside a hunk) raises :class:`DiffParseError` with a 1-based line number.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import PurePosixPath

__all__ = [
    "DiffParseError",
    "DiffSummary",
    "ExtensionStat",
    "FileStat",
    "extension_of",
    "parse_diff_stats",
    "summarize_diff",
]

_DEV_NULL = "/dev/null"
_HUNK_RE = re.compile(
    r"^@@ -\d+(?:,(?P<old_count>\d+))? \+\d+(?:,(?P<new_count>\d+))? @@"
)


class DiffParseError(ValueError):
    """Raised when diff text does not follow unified-diff structure."""

    def __init__(self, line_number: int, message: str) -> None:
        super().__init__(f"line {line_number}: {message}")
        self.line_number = line_number


@dataclass(frozen=True)
class FileStat:
    """Added and removed line counts for one path."""

    path: str
    added: int
    removed: int

    @property
    def extension(self) -> str:
        return extension_of(self.path)


@dataclass(frozen=True)
class ExtensionStat:
    """Aggregated counts for every path sharing one extension."""

    extension: str
    files: int
    added: int
    removed: int


@dataclass(frozen=True)
class DiffSummary:
    """Per-path and per-extension counts, both sorted by key."""

    files: tuple[FileStat, ...]
    extensions: tuple[ExtensionStat, ...]

    @property
    def total_added(self) -> int:
        return sum(stat.added for stat in self.files)

    @property
    def total_removed(self) -> int:
        return sum(stat.removed for stat in self.files)


def extension_of(path: str) -> str:
    """Return the lower-cased extension of *path* (``".py"``), or ``""``.

    Dotfiles such as ``.gitignore`` have no extension.
    """
    if not isinstance(path, str):
        raise TypeError(f"path must be str, got {type(path).__name__}")
    if not path:
        raise ValueError("path must be non-empty")
    return PurePosixPath(path).suffix.lower()


def _header_path(line_number: int, raw: str, prefix: str) -> str | None:
    """Return the path in a ``---``/``+++`` header, or ``None`` for /dev/null."""
    path = raw.split("\t", 1)[0].strip()
    if path == _DEV_NULL:
        return None
    if path.startswith(prefix):
        path = path[len(prefix):]
    if not path:
        raise DiffParseError(line_number, "empty path in file header")
    return path


def _split_lines(text: str) -> list[str]:
    lines = text.split("\n")
    if lines and lines[-1] == "":
        lines.pop()
    return [line[:-1] if line.endswith("\r") else line for line in lines]


def parse_diff_stats(text: str) -> tuple[FileStat, ...]:
    """Parse unified diff *text* into per-path counts sorted by path."""
    if not isinstance(text, str):
        raise TypeError(f"diff text must be str, got {type(text).__name__}")

    counts: dict[str, list[int]] = {}
    lines = _split_lines(text)
    current: list[int] | None = None
    old_left = new_left = 0
    index = 0

    while index < len(lines):
        line = lines[index]
        line_number = index + 1
        index += 1

        if old_left or new_left:
            assert current is not None
            marker = line[:1]
            if marker == "+" and new_left:
                current[0] += 1
                new_left -= 1
            elif marker == "-" and old_left:
                current[1] += 1
                old_left -= 1
            elif marker == " " and old_left and new_left:
                old_left -= 1
                new_left -= 1
            elif marker == "\\":
                continue
            else:
                raise DiffParseError(line_number, "line does not fit hunk counts")
            continue

        if line.startswith("\\"):
            continue

        if line.startswith("--- "):
            if index >= len(lines) or not lines[index].startswith("+++ "):
                raise DiffParseError(line_number, "'---' header without '+++'")
            old_path = _header_path(line_number, line[4:], "a/")
            new_path = _header_path(line_number + 1, lines[index][4:], "b/")
            index += 1
            path = new_path if new_path is not None else old_path
            if path is None:
                raise DiffParseError(line_number, "both sides are /dev/null")
            current = counts.setdefault(path, [0, 0])
            continue

        if line.startswith("+++ "):
            raise DiffParseError(line_number, "'+++' header without '---'")

        if line.startswith("@@"):
            match = _HUNK_RE.match(line)
            if match is None:
                raise DiffParseError(line_number, "malformed hunk header")
            if current is None:
                raise DiffParseError(line_number, "hunk before any file header")
            old_count = match.group("old_count")
            new_count = match.group("new_count")
            old_left = 1 if old_count is None else int(old_count)
            new_left = 1 if new_count is None else int(new_count)
            continue

    if old_left or new_left:
        raise DiffParseError(len(lines), "diff ends inside a hunk")

    return tuple(
        FileStat(path=path, added=added, removed=removed)
        for path, (added, removed) in sorted(counts.items())
    )


def summarize_diff(text: str) -> DiffSummary:
    """Parse *text* and aggregate counts per path and per extension."""
    files = parse_diff_stats(text)
    by_extension: dict[str, list[int]] = {}
    for stat in files:
        totals = by_extension.setdefault(stat.extension, [0, 0, 0])
        totals[0] += 1
        totals[1] += stat.added
        totals[2] += stat.removed
    extensions = tuple(
        ExtensionStat(extension=ext, files=n, added=added, removed=removed)
        for ext, (n, added, removed) in sorted(by_extension.items())
    )
    return DiffSummary(files=files, extensions=extensions)
