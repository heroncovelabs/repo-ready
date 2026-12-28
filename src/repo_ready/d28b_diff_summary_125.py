"""Summarise added/removed line counts from a unified diff (variant d28b-125).

Pure standard library.  :func:`parse_unified_diff` reads ``---``/``+++`` file
headers and ``@@`` hunks and returns one :class:`FileDiffStats` per path;
:func:`summarize_diff` additionally groups the counts by file extension.

Parsing is strict: hunk bodies are checked against the line counts declared
in their ``@@`` header, so a truncated or malformed diff raises
:class:`DiffParseError` instead of producing silently wrong numbers.  Lines
outside hunks that are not file headers (``diff --git``, ``index``, mode and
rename metadata, ``Binary files ...``) are ignored.

Results are deterministic: files are sorted by path and extensions by
extension.  A path that appears in several sections has its counts merged.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import PurePosixPath

__all__ = [
    "DiffParseError",
    "DiffSummary",
    "ExtensionStats",
    "FileDiffStats",
    "extension_of",
    "parse_unified_diff",
    "summarize_diff",
]

_DEV_NULL = "/dev/null"
_HUNK_RE = re.compile(
    r"^@@ -(?P<old_start>\d+)(?:,(?P<old_count>\d+))? "
    r"\+(?P<new_start>\d+)(?:,(?P<new_count>\d+))? @@"
)


class DiffParseError(ValueError):
    """Raised when the diff text is not a well-formed unified diff."""

    def __init__(self, line_number: int, message: str) -> None:
        super().__init__(f"line {line_number}: {message}")
        self.line_number = line_number


@dataclass(frozen=True)
class FileDiffStats:
    """Added and removed line counts for one path."""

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
class ExtensionStats:
    """Line counts aggregated over every file sharing an extension."""

    extension: str
    files: int
    added: int
    removed: int

    @property
    def changed(self) -> int:
        return self.added + self.removed


@dataclass(frozen=True)
class DiffSummary:
    """Per-path and per-extension totals for a whole diff."""

    files: tuple[FileDiffStats, ...]
    extensions: tuple[ExtensionStats, ...]

    @property
    def total_added(self) -> int:
        return sum(item.added for item in self.files)

    @property
    def total_removed(self) -> int:
        return sum(item.removed for item in self.files)


def extension_of(path: str) -> str:
    """Return the lower-cased extension of ``path`` (``".py"``), or ``""``.

    Dotfiles such as ``.gitignore`` have no extension.
    """
    if not isinstance(path, str):
        raise TypeError(f"path must be a str, got {type(path).__name__}")
    if not path:
        raise ValueError("path must not be empty")
    return PurePosixPath(path).suffix.lower()


def _header_path(line: str, marker: str, prefix: str, line_number: int) -> str:
    """Extract the path from a ``---``/``+++`` header line."""
    raw = line[len(marker):].split("\t", 1)[0].strip()
    if not raw:
        raise DiffParseError(line_number, f"missing path after {marker.strip()!r}")
    if raw == _DEV_NULL:
        return raw
    if raw.startswith(prefix):
        raw = raw[len(prefix):]
    if not raw:
        raise DiffParseError(line_number, f"empty path after {marker.strip()!r}")
    return raw


def parse_unified_diff(text: str) -> tuple[FileDiffStats, ...]:
    """Parse ``text`` and return per-path line counts sorted by path.

    Raises :class:`TypeError` if ``text`` is not a string and
    :class:`DiffParseError` if the diff is malformed.
    """
    if not isinstance(text, str):
        raise TypeError(f"diff text must be a str, got {type(text).__name__}")

    totals: dict[str, list[int]] = {}
    current: list[int] | None = None
    pending_old: str | None = None
    old_left = new_left = 0

    # Split on "\n" only: str.splitlines() would also break on form feeds
    # and other separators that may legitimately appear inside diff lines.
    lines = text.split("\n")
    if lines[-1] == "":
        lines.pop()
    for number, raw_line in enumerate(lines, start=1):
        line = raw_line.removesuffix("\r")
        if old_left or new_left:
            tag = line[:1]
            if tag == "\\":
                continue
            if tag == " ":
                if not (old_left and new_left):
                    raise DiffParseError(number, "context line exceeds hunk size")
                old_left -= 1
                new_left -= 1
            elif tag == "-":
                if not old_left:
                    raise DiffParseError(number, "removed line exceeds hunk size")
                old_left -= 1
                current[1] += 1
            elif tag == "+":
                if not new_left:
                    raise DiffParseError(number, "added line exceeds hunk size")
                new_left -= 1
                current[0] += 1
            else:
                raise DiffParseError(number, f"unexpected line in hunk: {line!r}")
            continue

        if pending_old is not None:
            if not line.startswith("+++ "):
                raise DiffParseError(number, "expected '+++' header after '---'")
            new_path = _header_path(line, "+++ ", "b/", number)
            path = pending_old if new_path == _DEV_NULL else new_path
            if path == _DEV_NULL:
                raise DiffParseError(number, "both sides of the diff are /dev/null")
            current = totals.setdefault(path, [0, 0])
            pending_old = None
        elif line.startswith("--- "):
            pending_old = _header_path(line, "--- ", "a/", number)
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
            if not (old_left or new_left):
                raise DiffParseError(number, "hunk declares zero lines")

    if pending_old is not None:
        raise DiffParseError(len(lines), "diff ends after '---' header")
    if old_left or new_left:
        raise DiffParseError(len(lines), "diff ends inside a hunk")

    return tuple(
        FileDiffStats(path=path, added=added, removed=removed)
        for path, (added, removed) in sorted(totals.items())
    )


def summarize_diff(text: str) -> DiffSummary:
    """Parse ``text`` and aggregate its line counts per path and extension."""
    files = parse_unified_diff(text)
    grouped: dict[str, list[int]] = {}
    for item in files:
        bucket = grouped.setdefault(item.extension, [0, 0, 0])
        bucket[0] += 1
        bucket[1] += item.added
        bucket[2] += item.removed
    extensions = tuple(
        ExtensionStats(extension=ext, files=count, added=added, removed=removed)
        for ext, (count, added, removed) in sorted(grouped.items())
    )
    return DiffSummary(files=files, extensions=extensions)
