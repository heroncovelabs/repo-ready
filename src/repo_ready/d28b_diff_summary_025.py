"""Summarise added/removed line counts from a unified diff (variant d28b-025).

Files are identified by their ``---``/``+++`` header pair; Git-style ``a/`` and
``b/`` prefixes and trailing tab-separated timestamps are stripped, and
``/dev/null`` marks an added or deleted file.  Hunk bodies are consumed using
the line counts in each ``@@`` header, so content lines that look like headers
are counted correctly.  Any other text between files (``diff --git``,
``index``, mode lines, preambles) is ignored.

Results are deterministic: files are sorted by path and extensions by name.
Malformed input raises :class:`DiffParseError`; non-string input raises
:class:`TypeError`.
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
    "parse_unified_diff",
    "summarize_diff",
]

DEV_NULL = "/dev/null"

_HUNK_RE = re.compile(
    r"^@@ -(?P<old_start>\d+)(?:,(?P<old_count>\d+))? "
    r"\+(?P<new_start>\d+)(?:,(?P<new_count>\d+))? @@"
)


class DiffParseError(ValueError):
    """Raised when diff text is structurally invalid."""

    def __init__(self, line_number: int, message: str) -> None:
        super().__init__(f"line {line_number}: {message}")
        self.line_number = line_number


@dataclass(frozen=True)
class FileStat:
    """Line counts for one file in the diff."""

    path: str
    old_path: str | None
    new_path: str | None
    added: int
    removed: int

    @property
    def status(self) -> str:
        if self.old_path is None:
            return "added"
        if self.new_path is None:
            return "deleted"
        if self.old_path != self.new_path:
            return "renamed"
        return "modified"

    @property
    def extension(self) -> str:
        return extension_of(self.path)


@dataclass(frozen=True)
class ExtensionStat:
    """Aggregated line counts for every file sharing an extension."""

    extension: str
    files: int
    added: int
    removed: int


@dataclass(frozen=True)
class DiffSummary:
    """Per-file and per-extension totals for a whole diff."""

    files: tuple[FileStat, ...]
    extensions: tuple[ExtensionStat, ...]
    total_added: int
    total_removed: int


def extension_of(path: str) -> str:
    """Return the lower-cased extension of ``path`` (``""`` if none).

    Dotfiles such as ``.gitignore`` have no extension.
    """
    if not isinstance(path, str):
        raise TypeError("path must be a string")
    if not path:
        raise ValueError("path must not be empty")
    return PurePosixPath(path).suffix.lower()


def _header_path(raw: str, prefix: str, line_number: int) -> str | None:
    value = raw.split("\t", 1)[0].strip()
    if not value:
        raise DiffParseError(line_number, "missing path in file header")
    if value == DEV_NULL:
        return None
    if value.startswith(prefix):
        value = value[len(prefix):]
    if not value or value.startswith("/") or value.endswith("/"):
        raise DiffParseError(line_number, f"invalid path {raw.strip()!r}")
    if ".." in PurePosixPath(value).parts:
        raise DiffParseError(line_number, f"path escapes repository: {value!r}")
    return value


def parse_unified_diff(text: str) -> tuple[FileStat, ...]:
    """Parse ``text`` and return per-file line counts sorted by path."""
    if not isinstance(text, str):
        raise TypeError("diff text must be a string")

    stats: dict[str, FileStat] = {}
    lines = text.splitlines()
    index = 0
    while index < len(lines):
        line = lines[index]
        if line.startswith("@@"):
            raise DiffParseError(index + 1, "hunk header without file header")
        if line.startswith("+++ "):
            raise DiffParseError(index + 1, "'+++' header without '---' header")
        if not line.startswith("--- "):
            index += 1
            continue

        header_line = index + 1
        old = _header_path(line[4:], "a/", header_line)
        index += 1
        if index >= len(lines) or not lines[index].startswith("+++ "):
            raise DiffParseError(header_line, "'---' header without '+++' header")
        new = _header_path(lines[index][4:], "b/", index + 1)
        if old is None and new is None:
            raise DiffParseError(index + 1, "both sides are /dev/null")
        index += 1

        added = removed = 0
        hunks = 0
        while index < len(lines) and lines[index].startswith("@@"):
            match = _HUNK_RE.match(lines[index])
            if match is None:
                raise DiffParseError(index + 1, "malformed hunk header")
            old_left = int(match["old_count"] or "1")
            new_left = int(match["new_count"] or "1")
            if old_left == 0 and new_left == 0:
                raise DiffParseError(index + 1, "empty hunk")
            if old is None and old_left:
                raise DiffParseError(index + 1, "added file hunk removes lines")
            if new is None and new_left:
                raise DiffParseError(index + 1, "deleted file hunk adds lines")
            hunks += 1
            index += 1
            while old_left or new_left:
                if index >= len(lines):
                    raise DiffParseError(index, "truncated hunk")
                body = lines[index]
                marker = body[:1]
                if marker == "\\":
                    pass
                elif marker == "+" and new_left:
                    new_left -= 1
                    added += 1
                elif marker == "-" and old_left:
                    old_left -= 1
                    removed += 1
                elif marker in (" ", "") and old_left and new_left:
                    old_left -= 1
                    new_left -= 1
                else:
                    raise DiffParseError(
                        index + 1, "hunk body does not match header counts"
                    )
                index += 1
            while index < len(lines) and lines[index].startswith("\\"):
                index += 1
        if hunks == 0:
            raise DiffParseError(header_line, "file header without hunks")
        path = new or old
        if path in stats:
            raise DiffParseError(header_line, f"duplicate file entry for {path!r}")
        stats[path] = FileStat(path, old, new, added, removed)

    return tuple(stats[path] for path in sorted(stats))


def summarize_diff(text: str) -> DiffSummary:
    """Parse ``text`` and aggregate counts per file and per extension."""
    files = parse_unified_diff(text)
    totals: dict[str, list[int]] = {}
    for stat in files:
        bucket = totals.setdefault(stat.extension, [0, 0, 0])
        bucket[0] += 1
        bucket[1] += stat.added
        bucket[2] += stat.removed
    extensions = tuple(
        ExtensionStat(ext, *totals[ext]) for ext in sorted(totals)
    )
    return DiffSummary(
        files=files,
        extensions=extensions,
        total_added=sum(stat.added for stat in files),
        total_removed=sum(stat.removed for stat in files),
    )
