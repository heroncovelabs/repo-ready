"""Summarize added/removed line counts from a unified diff (variant d28b-055).

``summarize_diff`` parses ``---``/``+++`` file headers and ``@@`` hunk headers,
counts ``+`` and ``-`` lines per path, and aggregates the counts per file
extension.  Hunk bodies are validated against the line counts declared in
their headers, so truncated or inconsistent diffs raise :class:`DiffParseError`
instead of producing silently wrong totals.  Lines outside of file sections
(``diff --git``, ``index``, mode metadata, free text) are ignored.

Results are deterministic: files are sorted by path and extensions by
extension string.  Paths drop Git's ``a/`` and ``b/`` prefixes and any
tab-separated timestamp; deleted files are reported under their old path.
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
    "parse_unified_diff",
    "summarize_diff",
]

_DEV_NULL = "/dev/null"
_HUNK_RE = re.compile(
    r"^@@ -(?P<old_start>\d+)(?:,(?P<old_count>\d+))? "
    r"\+(?P<new_start>\d+)(?:,(?P<new_count>\d+))? @@"
)


class DiffParseError(ValueError):
    """Raised when the diff text is malformed."""

    def __init__(self, line_number: int, message: str) -> None:
        super().__init__(f"line {line_number}: {message}")
        self.line_number = line_number


@dataclass(frozen=True)
class FileDiffStat:
    """Line counts for one file in the diff."""

    path: str
    added: int
    removed: int

    @property
    def extension(self) -> str:
        """Lower-cased suffix of the file name, or ``""`` when it has none."""
        return PurePosixPath(self.path).suffix.lower()


@dataclass(frozen=True)
class ExtensionStat:
    """Line counts aggregated over every file sharing an extension."""

    extension: str
    files: int
    added: int
    removed: int


@dataclass(frozen=True)
class DiffSummary:
    """Per-path and per-extension totals for a unified diff."""

    files: tuple[FileDiffStat, ...]
    extensions: tuple[ExtensionStat, ...]

    @property
    def total_added(self) -> int:
        return sum(stat.added for stat in self.files)

    @property
    def total_removed(self) -> int:
        return sum(stat.removed for stat in self.files)


def _header_path(line: str, marker: str, line_number: int) -> str | None:
    """Return the path named by a ``---``/``+++`` header, ``None`` for /dev/null."""
    raw = line[len(marker):].split("\t", 1)[0].strip()
    if raw == _DEV_NULL:
        return None
    if raw.startswith(("a/", "b/")):
        raw = raw[2:]
    if not raw:
        raise DiffParseError(line_number, f"empty path in {marker.strip()!r} header")
    return raw


def parse_unified_diff(text: str) -> tuple[FileDiffStat, ...]:
    """Parse ``text`` and return per-file line counts sorted by path."""
    if not isinstance(text, str):
        raise TypeError(f"diff text must be str, not {type(text).__name__}")

    lines = text.split("\n")
    if lines and lines[-1] == "":
        lines.pop()

    counts: dict[str, list[int]] = {}
    current: list[int] | None = None
    old_left = new_left = 0
    hunk_start = 0
    index = 0
    while index < len(lines):
        line_number = index + 1
        line = lines[index].removesuffix("\r")
        index += 1

        if old_left or new_left:
            tag = line[:1]
            if tag in ("", " "):
                old_left -= 1
                new_left -= 1
            elif tag == "-":
                old_left -= 1
                current[1] += 1
            elif tag == "+":
                new_left -= 1
                current[0] += 1
            elif tag == "\\":
                continue
            else:
                raise DiffParseError(line_number, f"unexpected line in hunk: {line!r}")
            if old_left < 0 or new_left < 0:
                raise DiffParseError(
                    line_number, "hunk body exceeds the counts in its header"
                )
            continue

        if line.startswith("--- "):
            if index >= len(lines) or not lines[index].startswith("+++ "):
                raise DiffParseError(line_number, "'---' header not followed by '+++'")
            old_path = _header_path(line, "--- ", line_number)
            new_path = _header_path(
                lines[index].removesuffix("\r"), "+++ ", line_number + 1
            )
            index += 1
            path = new_path if new_path is not None else old_path
            if path is None:
                raise DiffParseError(line_number, "both sides of the header are /dev/null")
            if path in counts:
                raise DiffParseError(line_number, f"duplicate file section for {path!r}")
            current = counts[path] = [0, 0]
        elif line.startswith("@@"):
            match = _HUNK_RE.match(line)
            if match is None:
                raise DiffParseError(line_number, f"malformed hunk header: {line!r}")
            if current is None:
                raise DiffParseError(line_number, "hunk header before any file header")
            old_left = int(match["old_count"] or 1)
            new_left = int(match["new_count"] or 1)
            if old_left == 0 and new_left == 0:
                raise DiffParseError(line_number, "hunk header declares no lines")
            hunk_start = line_number
        elif line.startswith("diff "):
            current = None

    if old_left or new_left:
        raise DiffParseError(hunk_start, "hunk is truncated")

    return tuple(
        FileDiffStat(path=path, added=added, removed=removed)
        for path, (added, removed) in sorted(counts.items())
    )


def summarize_diff(text: str) -> DiffSummary:
    """Parse ``text`` and aggregate its line counts per path and extension."""
    files = parse_unified_diff(text)
    by_extension: dict[str, list[int]] = {}
    for stat in files:
        totals = by_extension.setdefault(stat.extension, [0, 0, 0])
        totals[0] += 1
        totals[1] += stat.added
        totals[2] += stat.removed
    extensions = tuple(
        ExtensionStat(extension=ext, files=count, added=added, removed=removed)
        for ext, (count, added, removed) in sorted(by_extension.items())
    )
    return DiffSummary(files=files, extensions=extensions)
