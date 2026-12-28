"""Summarise unified diffs into added/removed line counts (variant d28b-185).

``summarize_diff`` parses ``---``/``+++`` file headers and ``@@`` hunks and
returns per-path and per-extension totals.  Parsing is strict: hunk bodies must
match the line counts declared in their headers, and stray content raises
:class:`DiffParseError`.  Git metadata lines (``diff --git``, ``index``, mode
and rename lines) between files are ignored.

Paths are taken from the new side of the diff, or from the old side when the
file was deleted (``+++ /dev/null``).  Leading ``a/``/``b/`` prefixes and
tab-separated timestamps are stripped.  Results are sorted by path and by
extension so output is deterministic regardless of the input order.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import PurePosixPath

DEV_NULL = "/dev/null"
NO_EXTENSION = ""

_HUNK_RE = re.compile(r"^@@ -\d+(?:,(?P<old>\d+))? \+\d+(?:,(?P<new>\d+))? @@")
_OLD_PREFIX = "--- "
_NEW_PREFIX = "+++ "
_NO_NEWLINE_MARKER = "\\"


class DiffParseError(ValueError):
    """Raised when diff text is not well-formed unified diff output."""

    def __init__(self, line_number: int, message: str) -> None:
        super().__init__(f"line {line_number}: {message}")
        self.line_number = line_number


@dataclass(frozen=True)
class FileDiffStat:
    """Added and removed line counts for one path."""

    path: str
    added: int
    removed: int

    @property
    def extension(self) -> str:
        return extension_of(self.path)


@dataclass(frozen=True)
class ExtensionDiffStat:
    """Aggregated counts for every path sharing one extension."""

    extension: str
    files: int
    added: int
    removed: int


@dataclass(frozen=True)
class DiffSummary:
    """Sorted per-path and per-extension statistics for a diff."""

    files: tuple[FileDiffStat, ...]
    extensions: tuple[ExtensionDiffStat, ...]

    @property
    def total_added(self) -> int:
        return sum(stat.added for stat in self.files)

    @property
    def total_removed(self) -> int:
        return sum(stat.removed for stat in self.files)


def extension_of(path: str) -> str:
    """Return the lower-cased extension of ``path`` (``""`` if it has none)."""
    if not isinstance(path, str):
        raise TypeError(f"path must be a str, got {type(path).__name__}")
    if not path:
        raise ValueError("path must not be empty")
    return PurePosixPath(path).suffix.lower()


def summarize_diff(text: str) -> DiffSummary:
    """Parse unified diff ``text`` and count added/removed lines per path."""
    if not isinstance(text, str):
        raise TypeError(f"diff text must be a str, got {type(text).__name__}")

    counts: dict[str, list[int]] = {}
    lines = text.split("\n")
    if lines and lines[-1] == "":
        lines.pop()

    # [added, removed] for the active file; empty until a file header is seen.
    current: list[int] = []
    old_left = new_left = 0
    pending_old: str | None = None
    for number, raw in enumerate(lines, start=1):
        line = raw.removesuffix("\r")

        if old_left or new_left:
            if line.startswith(_NO_NEWLINE_MARKER):
                continue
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
            else:
                raise DiffParseError(number, f"unexpected line in hunk: {line!r}")
            continue

        if pending_old is not None:
            if not line.startswith(_NEW_PREFIX):
                raise DiffParseError(number, "expected '+++' header after '---'")
            path = _resolve_path(number, pending_old, _header_path(line))
            current = counts.setdefault(path, [0, 0])
            pending_old = None
        elif line.startswith(_OLD_PREFIX):
            pending_old = _header_path(line)
        elif line.startswith("@@"):
            match = _HUNK_RE.match(line)
            if match is None:
                raise DiffParseError(number, f"malformed hunk header: {line!r}")
            if not current:
                raise DiffParseError(number, "hunk before any file header")
            old_left = int(match.group("old") or 1)
            new_left = int(match.group("new") or 1)
        elif line.startswith(_NEW_PREFIX):
            raise DiffParseError(number, "'+++' header without preceding '---'")
        elif line[:1] in ("+", "-", " ") and current:
            raise DiffParseError(number, "diff line outside of a hunk")
        elif line.startswith("diff "):
            current = []

    if pending_old is not None:
        raise DiffParseError(len(lines), "missing '+++' header after '---'")
    if old_left or new_left:
        raise DiffParseError(
            len(lines),
            f"truncated hunk: {old_left} old and {new_left} new lines missing",
        )

    files = tuple(
        FileDiffStat(path=path, added=added, removed=removed)
        for path, (added, removed) in sorted(counts.items())
    )
    return DiffSummary(files=files, extensions=_group_by_extension(files))


def _header_path(line: str) -> str:
    return line[4:].split("\t", 1)[0].rstrip()


def _strip_prefix(path: str) -> str:
    if path.startswith(("a/", "b/")):
        return path[2:]
    return path


def _resolve_path(number: int, old: str, new: str) -> str:
    if old == DEV_NULL and new == DEV_NULL:
        raise DiffParseError(number, "both sides of the diff are /dev/null")
    path = _strip_prefix(old if new == DEV_NULL else new)
    if not path:
        raise DiffParseError(number, "file header has an empty path")
    return path


def _group_by_extension(
    files: tuple[FileDiffStat, ...],
) -> tuple[ExtensionDiffStat, ...]:
    totals: dict[str, list[int]] = {}
    for stat in files:
        bucket = totals.setdefault(stat.extension, [0, 0, 0])
        bucket[0] += 1
        bucket[1] += stat.added
        bucket[2] += stat.removed
    return tuple(
        ExtensionDiffStat(extension=ext, files=n, added=added, removed=removed)
        for ext, (n, added, removed) in sorted(totals.items())
    )
