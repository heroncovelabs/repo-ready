"""Summarise added/removed line counts per path and extension in a unified diff.

Stdlib-only. ``summarize_diff`` takes the text of a unified diff (as emitted by
``git diff`` or ``diff -u``) and returns frozen dataclasses with deterministic
ordering: files sorted by path, extensions sorted by name.

Hunk bodies are counted using the line counts declared in each ``@@`` header,
so content such as a removed line ``-- foo`` inside a hunk is not mistaken for
a file header. Malformed hunks, unsafe paths and non-string input are rejected
with ``ValueError`` / ``TypeError``.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import PurePosixPath

__all__ = ["DiffSummary", "ExtensionStat", "FileStat", "summarize_diff"]

_HUNK_RE = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")
_DIFF_GIT_PREFIX = "diff --git "
_DEV_NULL = "/dev/null"


@dataclass(frozen=True)
class FileStat:
    """Added/removed line counts for one repository path."""

    path: str
    extension: str
    added: int
    removed: int


@dataclass(frozen=True)
class ExtensionStat:
    """Aggregated counts for all files sharing one extension."""

    extension: str
    files: int
    added: int
    removed: int


@dataclass(frozen=True)
class DiffSummary:
    """Result of :func:`summarize_diff`."""

    files: tuple[FileStat, ...]
    extensions: tuple[ExtensionStat, ...]

    @property
    def total_added(self) -> int:
        return sum(item.added for item in self.files)

    @property
    def total_removed(self) -> int:
        return sum(item.removed for item in self.files)


class _Section:
    """Mutable state for one file's worth of diff output."""

    def __init__(self) -> None:
        self.header_path: str | None = None
        self.old: str | None = None
        self.new: str | None = None
        self.added = 0
        self.removed = 0
        self.old_left = 0
        self.new_left = 0


def _clean_path(raw: str) -> str:
    """Normalise a path from a diff header, rejecting unsafe values."""
    path = raw.split("\t", 1)[0]
    if len(path) >= 2 and path[0] == path[-1] == '"':
        path = path[1:-1]
    if path == _DEV_NULL:
        return path
    if path.startswith(("a/", "b/")):
        path = path[2:]
    if not path or path.startswith("/") or ".." in PurePosixPath(path).parts:
        raise ValueError(f"unsafe or empty path in diff header: {raw!r}")
    return path


def _section_path(section: _Section) -> str:
    """Return the new-side path, falling back to the old side for deletions."""
    for candidate in (section.new, section.old):
        if candidate is not None and candidate != _DEV_NULL:
            return candidate
    if section.header_path is not None:
        return section.header_path
    raise ValueError("diff section has no determinable file path")


def _consume_hunk_line(section: _Section, line: str, lineno: int) -> None:
    """Count one line of a hunk body using the declared remaining counts."""
    if line.startswith("\\"):
        return
    if line.startswith("+"):
        section.added += 1
        section.new_left -= 1
    elif line.startswith("-"):
        section.removed += 1
        section.old_left -= 1
    elif line == "" or line.startswith(" "):
        section.old_left -= 1
        section.new_left -= 1
    else:
        raise ValueError(f"line {lineno}: unexpected line inside hunk: {line!r}")
    if section.old_left < 0 or section.new_left < 0:
        raise ValueError(f"line {lineno}: hunk has more lines than its header declares")


def _count(group: str | None) -> int:
    """Hunk counts default to 1 when omitted from the header."""
    return 1 if group is None else int(group)


def summarize_diff(text: str) -> DiffSummary:
    """Count added and removed lines per path and per extension.

    Empty input yields an empty summary. Paths are taken from the new side of
    each file (``+++``), falling back to the old side for deletions and to the
    ``diff --git`` header when no ``---``/``+++`` lines exist (e.g. renames or
    binary files). Raises ``TypeError`` for non-str input and ``ValueError``
    for malformed hunks, unsafe paths or undeterminable file paths.
    """
    if not isinstance(text, str):
        raise TypeError(f"diff text must be str, not {type(text).__name__}")

    if text.endswith("\n"):
        text = text[:-1]

    sections: list[_Section] = []
    current: _Section | None = None

    def new_section() -> _Section:
        section = _Section()
        sections.append(section)
        return section

    for lineno, line in enumerate(text.split("\n"), start=1):
        if line.endswith("\r"):
            line = line[:-1]

        if current is not None and (current.old_left or current.new_left):
            _consume_hunk_line(current, line, lineno)
        elif line.startswith(_DIFF_GIT_PREFIX):
            current = new_section()
            rest = line[len(_DIFF_GIT_PREFIX):]
            if " b/" in rest:
                current.header_path = _clean_path("b/" + rest.rsplit(" b/", 1)[1])
        elif line.startswith("--- "):
            if current is None or current.old is not None:
                current = new_section()
            current.old = _clean_path(line[4:])
        elif line.startswith("+++ "):
            if current is None or current.new is not None:
                current = new_section()
            current.new = _clean_path(line[4:])
        elif line.startswith("@@"):
            if current is None:
                raise ValueError(f"line {lineno}: hunk appears before any file header")
            match = _HUNK_RE.match(line)
            if match is None:
                raise ValueError(f"line {lineno}: malformed hunk header: {line!r}")
            current.old_left = _count(match.group(2))
            current.new_left = _count(match.group(4))
        # Any other line (index, mode, rename, "\ No newline", blank) is ignored.

    if current is not None and (current.old_left or current.new_left):
        raise ValueError("diff ends inside a hunk; hunk is truncated")

    totals: dict[str, list[int]] = {}
    for section in sections:
        entry = totals.setdefault(_section_path(section), [0, 0])
        entry[0] += section.added
        entry[1] += section.removed

    files = tuple(
        FileStat(
            path=path,
            extension=PurePosixPath(path).suffix,
            added=added,
            removed=removed,
        )
        for path, (added, removed) in sorted(totals.items())
    )

    by_extension: dict[str, list[int]] = {}
    for item in files:
        entry = by_extension.setdefault(item.extension, [0, 0, 0])
        entry[0] += 1
        entry[1] += item.added
        entry[2] += item.removed

    extensions = tuple(
        ExtensionStat(extension=ext, files=count, added=added, removed=removed)
        for ext, (count, added, removed) in sorted(by_extension.items())
    )
    return DiffSummary(files=files, extensions=extensions)
