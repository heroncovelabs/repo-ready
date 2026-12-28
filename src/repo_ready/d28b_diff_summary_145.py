"""Summarise unified diffs into added/removed line counts (variant d28b-145).

The parser accepts plain unified diffs (``---``/``+++`` file headers followed by
``@@`` hunks) and Git diffs (``diff --git`` sections, including sections without
hunks such as binary changes, mode changes and pure renames).  Hunk bodies are
consumed using the line counts from their ``@@`` header, so content lines that
happen to start with ``---`` or ``diff --git`` are counted correctly.

Each changed file is reported under its new path, or its old path when the file
was deleted.  Counts for a path that appears more than once are merged.  Files
are ordered by path and extensions by extension, so results are deterministic.
Malformed input raises :class:`DiffParseError` with the offending line number.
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
    "parse_diff",
    "path_extension",
    "summarize_diff",
]

_HUNK_RE = re.compile(
    r"^@@ -\d+(?:,(?P<old>\d+))? \+\d+(?:,(?P<new>\d+))? @@(?: .*)?$"
)
_DIFF_GIT_PREFIX = "diff --git "
_RENAME_TO_PREFIX = "rename to "
_DEV_NULL = "/dev/null"


class DiffParseError(ValueError):
    """Raised when diff text does not follow unified-diff syntax."""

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
        return path_extension(self.path)


@dataclass(frozen=True)
class ExtensionStat:
    """Added and removed line counts aggregated over one file extension."""

    extension: str
    files: int
    added: int
    removed: int


@dataclass(frozen=True)
class DiffSummary:
    """Per-path and per-extension totals for a diff."""

    files: tuple[FileStat, ...]
    extensions: tuple[ExtensionStat, ...]

    @property
    def total_added(self) -> int:
        return sum(stat.added for stat in self.files)

    @property
    def total_removed(self) -> int:
        return sum(stat.removed for stat in self.files)


@dataclass
class _Section:
    """Paths and counts collected for one file section of the diff."""

    header_path: str | None = None
    rename_to: str | None = None
    old_path: str | None = None
    new_path: str | None = None
    has_file_headers: bool = False
    added: int = 0
    removed: int = 0

    def path(self) -> str | None:
        if self.has_file_headers:
            return self.new_path if self.new_path is not None else self.old_path
        return self.rename_to if self.rename_to is not None else self.header_path


def path_extension(path: str) -> str:
    """Return the lower-cased extension of ``path`` (``""`` if it has none)."""
    if not isinstance(path, str):
        raise TypeError(f"path must be a str, got {type(path).__name__}")
    return PurePosixPath(path).suffix.lower()


def _split_lines(text: str) -> list[str]:
    lines = text.split("\n")
    if lines and lines[-1] == "":
        lines.pop()
    return [line[:-1] if line.endswith("\r") else line for line in lines]


def _header_path(line_number: int, raw: str, prefix: str) -> str | None:
    """Parse a ``---``/``+++`` path; ``None`` means ``/dev/null``."""
    path = raw.split("\t", 1)[0]
    if path == _DEV_NULL:
        return None
    if path.startswith(prefix):
        path = path[len(prefix):]
    if not path:
        raise DiffParseError(line_number, "empty path in file header")
    return path


def _git_header_path(line_number: int, line: str) -> str:
    """Return the ``b/`` path from a ``diff --git a/X b/Y`` header."""
    rest = line[len(_DIFF_GIT_PREFIX):]
    if not rest.startswith("a/"):
        raise DiffParseError(line_number, "malformed diff --git header")
    candidates = []
    start = 0
    while (index := rest.find(" b/", start)) != -1:
        candidates.append((rest[2:index], rest[index + 3:]))
        start = index + 1
    if len(candidates) > 1:
        # Ambiguous split: Git paths are identical unless the file was renamed.
        candidates = [pair for pair in candidates if pair[0] == pair[1]]
    if len(candidates) != 1 or not candidates[0][1]:
        raise DiffParseError(line_number, "malformed diff --git header")
    return candidates[0][1]


def parse_diff(text: str) -> tuple[FileStat, ...]:
    """Parse unified diff ``text`` into per-path counts sorted by path."""
    if not isinstance(text, str):
        raise TypeError(f"diff text must be a str, got {type(text).__name__}")
    lines = _split_lines(text)
    sections: list[_Section] = []
    current: _Section | None = None
    old_left = new_left = 0
    index = 0
    while index < len(lines):
        line = lines[index]
        line_number = index + 1
        index += 1
        if old_left or new_left:
            marker = line[:1]
            if marker == " " and old_left and new_left:
                old_left -= 1
                new_left -= 1
            elif marker == "-" and old_left:
                old_left -= 1
                current.removed += 1
            elif marker == "+" and new_left:
                new_left -= 1
                current.added += 1
            elif marker != "\\":
                raise DiffParseError(line_number, "unexpected line in hunk body")
            continue
        if line.startswith(_DIFF_GIT_PREFIX):
            current = _Section(header_path=_git_header_path(line_number, line))
            sections.append(current)
        elif line.startswith("--- "):
            if index >= len(lines) or not lines[index].startswith("+++ "):
                raise DiffParseError(line_number, "'---' header without '+++'")
            if current is None or current.has_file_headers:
                current = _Section()
                sections.append(current)
            current.has_file_headers = True
            current.old_path = _header_path(line_number, line[4:], "a/")
            current.new_path = _header_path(line_number + 1, lines[index][4:], "b/")
            if current.old_path is None and current.new_path is None:
                raise DiffParseError(line_number, "both sides are /dev/null")
            index += 1
        elif line.startswith("+++ "):
            raise DiffParseError(line_number, "'+++' header without '---'")
        elif line.startswith("@@"):
            match = _HUNK_RE.match(line)
            if match is None:
                raise DiffParseError(line_number, "malformed hunk header")
            if current is None or not current.has_file_headers:
                raise DiffParseError(line_number, "hunk before file headers")
            old_left = int(match["old"] or 1)
            new_left = int(match["new"] or 1)
        elif line.startswith(_RENAME_TO_PREFIX) and current is not None:
            current.rename_to = line[len(_RENAME_TO_PREFIX):]
        # Any other line is section metadata or preamble and is ignored.
    if old_left or new_left:
        raise DiffParseError(len(lines), "diff ends inside a hunk")

    totals: dict[str, list[int]] = {}
    for section in sections:
        path = section.path()
        counts = totals.setdefault(path, [0, 0])
        counts[0] += section.added
        counts[1] += section.removed
    return tuple(
        FileStat(path=path, added=added, removed=removed)
        for path, (added, removed) in sorted(totals.items())
    )


def summarize_diff(text: str) -> DiffSummary:
    """Parse ``text`` and aggregate its counts per path and per extension."""
    files = parse_diff(text)
    by_extension: dict[str, list[int]] = {}
    for stat in files:
        counts = by_extension.setdefault(stat.extension, [0, 0, 0])
        counts[0] += 1
        counts[1] += stat.added
        counts[2] += stat.removed
    extensions = tuple(
        ExtensionStat(extension=ext, files=count, added=added, removed=removed)
        for ext, (count, added, removed) in sorted(by_extension.items())
    )
    return DiffSummary(files=files, extensions=extensions)
