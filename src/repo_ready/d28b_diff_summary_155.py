"""Summarize unified diffs into added/removed line counts (variant d28b-155).

``summarize_diff`` parses the text of a unified diff (as produced by
``git diff`` or ``diff -u``) and reports, per changed path and per file
extension, how many lines were added and removed.

Parsing rules:

- a file section starts with a ``--- `` header that must be immediately
  followed by a ``+++ `` header; the ``a/`` and ``b/`` prefixes and any
  tab-separated timestamp are stripped.  The new path is reported, or the
  old path when the file was deleted (new path ``/dev/null``);
- hunk bodies are consumed using the line counts declared in their
  ``@@ -start,count +start,count @@`` header, so removed or added lines that
  themselves look like headers (``--- x``) are counted correctly;
- ``\\ No newline at end of file`` markers are ignored;
- any other line outside a hunk (``diff --git``, ``index``, commit
  messages, ...) is treated as metadata and ends the current file section.

Malformed input (a hunk with more or fewer lines than declared, a hunk
before any file header, a ``--- `` header without its ``+++`` partner, ...)
raises :class:`DiffParseError` with the 1-based line number.  Lines are
split on ``\\n`` and a single trailing ``\\r`` is dropped, so CRLF diffs are
accepted.  Results are sorted by path and by extension, making the output
independent of the order in which files appear in the diff; a path that
appears in several sections has its counts merged.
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
    "summarize_diff",
]

_DEV_NULL = "/dev/null"
_HUNK_RE = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@(?: .*)?$")


class DiffParseError(ValueError):
    """Raised when the diff text is not a well-formed unified diff."""

    def __init__(self, line_number: int, reason: str) -> None:
        super().__init__(f"line {line_number}: {reason}")
        self.line_number = line_number
        self.reason = reason


@dataclass(frozen=True)
class FileStat:
    """Added and removed line counts for one path."""

    path: str
    added: int
    removed: int

    @property
    def extension(self) -> str:
        """Lower-cased final suffix of the path (``""`` when there is none)."""
        return PurePosixPath(self.path).suffix.lower()


@dataclass(frozen=True)
class ExtensionStat:
    """Aggregated counts for every path sharing one extension."""

    extension: str
    files: int
    added: int
    removed: int


@dataclass(frozen=True)
class DiffSummary:
    """Per-path and per-extension counts, each sorted by its key."""

    files: tuple[FileStat, ...]
    extensions: tuple[ExtensionStat, ...]

    @property
    def added(self) -> int:
        return sum(stat.added for stat in self.files)

    @property
    def removed(self) -> int:
        return sum(stat.removed for stat in self.files)


def summarize_diff(text: str) -> DiffSummary:
    """Parse unified diff ``text`` and count added/removed lines.

    Raises :class:`TypeError` if ``text`` is not a ``str`` and
    :class:`DiffParseError` if the diff is malformed.  Empty input yields an
    empty summary.
    """
    if not isinstance(text, str):
        raise TypeError(f"diff text must be a str, got {type(text).__name__}")

    lines = text.split("\n")
    if lines[-1] == "":
        lines.pop()

    counts: dict[str, list[int]] = {}
    path: str | None = None
    pending_old: str | None = None
    old_left = new_left = 0

    for number, raw_line in enumerate(lines, start=1):
        line = raw_line[:-1] if raw_line.endswith("\r") else raw_line

        if pending_old is not None:
            if not line.startswith("+++ "):
                raise DiffParseError(number, "expected '+++ ' header after '--- ' header")
            new = _header_path(line[4:], "b/", number)
            path = _resolve_path(pending_old, new, number)
            counts.setdefault(path, [0, 0])
            pending_old = None
            continue

        if old_left or new_left:
            tag = line[:1]
            if tag == "\\":
                continue
            if tag not in (" ", "-", "+"):
                raise DiffParseError(number, f"unexpected line inside hunk: {line!r}")
            if tag in (" ", "-"):
                if old_left == 0:
                    raise DiffParseError(number, "hunk has more old lines than declared")
                old_left -= 1
            if tag in (" ", "+"):
                if new_left == 0:
                    raise DiffParseError(number, "hunk has more new lines than declared")
                new_left -= 1
            assert path is not None
            if tag == "+":
                counts[path][0] += 1
            elif tag == "-":
                counts[path][1] += 1
            continue

        if line.startswith("--- "):
            pending_old = _header_path(line[4:], "a/", number)
        elif line.startswith("+++ "):
            raise DiffParseError(number, "'+++ ' header without preceding '--- ' header")
        elif line.startswith("@@"):
            if path is None:
                raise DiffParseError(number, "hunk header before any file header")
            old_left, new_left = _parse_hunk_header(line, number)
        elif path is not None and line[:1] in (" ", "-", "+"):
            raise DiffParseError(number, f"line outside of any hunk: {line!r}")
        elif not line.startswith("\\"):
            path = None

    if pending_old is not None:
        raise DiffParseError(len(lines), "missing '+++ ' header after '--- ' header")
    if old_left or new_left:
        raise DiffParseError(
            len(lines),
            f"hunk truncated: {old_left} old and {new_left} new lines missing",
        )

    files = tuple(
        FileStat(path=name, added=added, removed=removed)
        for name, (added, removed) in sorted(counts.items())
    )
    return DiffSummary(files=files, extensions=_group_by_extension(files))


def _header_path(raw: str, prefix: str, number: int) -> str:
    name = raw.split("\t", 1)[0]
    if name == _DEV_NULL:
        return name
    if name.startswith(prefix):
        name = name[len(prefix):]
    if not name:
        raise DiffParseError(number, "file header has an empty path")
    return name


def _resolve_path(old: str, new: str, number: int) -> str:
    if new != _DEV_NULL:
        return new
    if old != _DEV_NULL:
        return old
    raise DiffParseError(number, "both file headers are /dev/null")


def _parse_hunk_header(line: str, number: int) -> tuple[int, int]:
    match = _HUNK_RE.match(line)
    if match is None:
        raise DiffParseError(number, f"malformed hunk header: {line!r}")
    old_start, old_count, new_start, new_count = (
        int(group) if group is not None else 1 for group in match.groups()
    )
    if old_count == 0 and new_count == 0:
        raise DiffParseError(number, "hunk declares no lines")
    if (old_count and not old_start) or (new_count and not new_start):
        raise DiffParseError(number, "non-empty hunk range must start at line 1 or later")
    return old_count, new_count


def _group_by_extension(files: tuple[FileStat, ...]) -> tuple[ExtensionStat, ...]:
    totals: dict[str, list[int]] = {}
    for stat in files:
        entry = totals.setdefault(stat.extension, [0, 0, 0])
        entry[0] += 1
        entry[1] += stat.added
        entry[2] += stat.removed
    return tuple(
        ExtensionStat(extension=ext, files=count, added=added, removed=removed)
        for ext, (count, added, removed) in sorted(totals.items())
    )
