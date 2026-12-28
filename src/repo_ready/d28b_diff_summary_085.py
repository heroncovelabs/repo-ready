"""Summarise unified diffs into added/removed line counts (variant d28b-085).

The parser reads ``---``/``+++`` file headers and ``@@`` hunk headers, then
counts ``+`` and ``-`` lines inside each hunk using the hunk's declared line
counts, so content lines that happen to start with ``---`` or ``+++`` are
never mistaken for headers.  Any other text outside hunks (``diff --git``,
``index``, mode lines, commit messages) is ignored.

Results are deterministic: files are sorted by path and extensions by name.
A path that appears in several sections has its counts merged.  Malformed
input raises :class:`DiffParseError` with the offending 1-based line number.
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
    "extension_of",
    "parse_unified_diff",
    "summarize_diff",
]

_DEV_NULL = "/dev/null"
_HUNK_RE = re.compile(
    r"^@@ -(?P<old_start>\d+)(?:,(?P<old_count>\d+))? "
    r"\+(?P<new_start>\d+)(?:,(?P<new_count>\d+))? @@(?: .*)?$"
)


class DiffParseError(ValueError):
    """Raised when diff text does not follow unified-diff syntax."""

    def __init__(self, line_number: int, message: str) -> None:
        super().__init__(f"line {line_number}: {message}")
        self.line_number = line_number


@dataclass(frozen=True)
class FileDiffStat:
    """Added and removed line counts for one file."""

    path: str
    added: int
    removed: int

    @property
    def extension(self) -> str:
        return extension_of(self.path)

    @property
    def changed(self) -> int:
        return self.added + self.removed


@dataclass(frozen=True)
class ExtensionStat:
    """Aggregated counts for all files sharing one extension."""

    extension: str
    files: int
    added: int
    removed: int


@dataclass(frozen=True)
class DiffSummary:
    """Per-path and per-extension totals for a whole diff."""

    files: tuple[FileDiffStat, ...]
    extensions: tuple[ExtensionStat, ...]

    @property
    def total_added(self) -> int:
        return sum(stat.added for stat in self.files)

    @property
    def total_removed(self) -> int:
        return sum(stat.removed for stat in self.files)


def extension_of(path: str) -> str:
    """Return the lower-cased extension of ``path`` (``""`` if it has none).

    Dotfiles such as ``.gitignore`` have no extension.
    """
    if not isinstance(path, str):
        raise TypeError(f"path must be str, not {type(path).__name__}")
    return PurePosixPath(path).suffix.lower()


def _header_path(raw: str, line_number: int) -> str | None:
    """Parse the path of a ``---``/``+++`` header; ``None`` for /dev/null."""
    path = raw.split("\t", 1)[0].strip()
    if path == _DEV_NULL:
        return None
    if path.startswith(("a/", "b/")):
        path = path[2:]
    if not path:
        raise DiffParseError(line_number, "empty path in file header")
    return path


def parse_unified_diff(text: str) -> tuple[FileDiffStat, ...]:
    """Return per-file line counts for ``text``, sorted by path."""
    if not isinstance(text, str):
        raise TypeError(f"diff text must be str, not {type(text).__name__}")

    lines = text.split("\n")
    if lines[-1] == "":
        lines.pop()

    totals: dict[str, list[int]] = {}
    old_path: str | None = None
    pending_old = False
    current: list[int] | None = None
    old_left = new_left = 0

    for number, line in enumerate(lines, start=1):
        line = line.removesuffix("\r")

        if old_left or new_left:
            marker = line[:1]
            if marker == " " and old_left and new_left:
                old_left -= 1
                new_left -= 1
            elif marker == "-" and old_left:
                old_left -= 1
                current[1] += 1
            elif marker == "+" and new_left:
                new_left -= 1
                current[0] += 1
            elif marker != "\\":
                raise DiffParseError(number, "hunk body does not match header counts")
            continue

        if line.startswith("\\"):
            continue  # "\ No newline at end of file" after a hunk's last line
        if pending_old:
            if not line.startswith("+++ "):
                raise DiffParseError(number, "expected '+++' header after '---'")
            new_path = _header_path(line[4:], number)
            path = new_path if new_path is not None else old_path
            if path is None:
                raise DiffParseError(number, "both file headers are /dev/null")
            current = totals.setdefault(path, [0, 0])
            pending_old = False
        elif line.startswith("--- "):
            old_path = _header_path(line[4:], number)
            pending_old = True
        elif line.startswith("+++ "):
            raise DiffParseError(number, "'+++' header without preceding '---'")
        elif line.startswith("@@"):
            match = _HUNK_RE.match(line)
            if match is None:
                raise DiffParseError(number, f"malformed hunk header: {line!r}")
            if current is None:
                raise DiffParseError(number, "hunk before any file header")
            old_left = int(match["old_count"] or 1)
            new_left = int(match["new_count"] or 1)

    if pending_old:
        raise DiffParseError(len(lines) + 1, "missing '+++' header at end of input")
    if old_left or new_left:
        raise DiffParseError(len(lines) + 1, "truncated hunk at end of input")

    return tuple(
        FileDiffStat(path=path, added=added, removed=removed)
        for path, (added, removed) in sorted(totals.items())
    )


def summarize_diff(text: str) -> DiffSummary:
    """Parse ``text`` and aggregate counts per path and per extension."""
    files = parse_unified_diff(text)
    by_extension: dict[str, list[int]] = {}
    for stat in files:
        bucket = by_extension.setdefault(stat.extension, [0, 0, 0])
        bucket[0] += 1
        bucket[1] += stat.added
        bucket[2] += stat.removed
    extensions = tuple(
        ExtensionStat(extension=ext, files=count, added=added, removed=removed)
        for ext, (count, added, removed) in sorted(by_extension.items())
    )
    return DiffSummary(files=files, extensions=extensions)
