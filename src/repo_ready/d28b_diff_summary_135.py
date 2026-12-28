"""Summarise added and removed line counts of a unified diff.

The parser is stdlib-only and deterministic.  It understands ``diff --git``
section headers, ``---``/``+++`` file headers (``/dev/null`` marks an added or
deleted file), ``@@`` hunk headers and the hunk body.  Hunk bodies are counted
using the line totals declared in their ``@@`` header, so content lines that
happen to start with ``+++``/``---`` are still counted as changes.

Counts are reported per repository path and per file extension.  Paths are
sorted, extensions are sorted, and an empty diff yields an empty summary.
Malformed input raises :class:`ValueError`; wrong argument types raise
:class:`TypeError`.  C-style quoted paths (``"a/with\\tTab"``) are not decoded
and are rejected with :class:`ValueError`.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import PurePosixPath

__all__ = [
    "FileDiffSummary",
    "ExtensionSummary",
    "DiffSummary",
    "diff_summary",
    "extension_of",
]

_HUNK_RE = re.compile(
    r"^@@ -(?P<old_start>\d+)(?:,(?P<old_count>\d+))? "
    r"\+(?P<new_start>\d+)(?:,(?P<new_count>\d+))? @@(?:[ \t].*)?$"
)
_DIFF_GIT_PREFIX = "diff --git "
_OLD_HEADER = "--- "
_NEW_HEADER = "+++ "
_DEV_NULL = "/dev/null"


def _check_count(name: str, value: object) -> None:
    if type(value) is not int:
        raise TypeError(f"{name} must be an int, not {type(value).__name__}")
    if value < 0:
        raise ValueError(f"{name} must be non-negative, got {value}")


def _check_str(name: str, value: object) -> None:
    if type(value) is not str:
        raise TypeError(f"{name} must be a str, not {type(value).__name__}")


@dataclass(frozen=True)
class FileDiffSummary:
    """Added and removed line counts for one repository path."""

    path: str
    extension: str
    added: int
    removed: int

    def __post_init__(self) -> None:
        _check_str("path", self.path)
        _check_str("extension", self.extension)
        _check_count("added", self.added)
        _check_count("removed", self.removed)
        if not self.path:
            raise ValueError("path must not be empty")


@dataclass(frozen=True)
class ExtensionSummary:
    """Added and removed line counts aggregated for one file extension."""

    extension: str
    files: int
    added: int
    removed: int

    def __post_init__(self) -> None:
        _check_str("extension", self.extension)
        _check_count("files", self.files)
        _check_count("added", self.added)
        _check_count("removed", self.removed)


@dataclass(frozen=True)
class DiffSummary:
    """Result of :func:`diff_summary`.

    ``files`` is sorted by path, ``extensions`` is sorted by extension.
    ``added`` and ``removed`` are the totals over all files.
    """

    files: tuple[FileDiffSummary, ...] = field(default_factory=tuple)
    extensions: tuple[ExtensionSummary, ...] = field(default_factory=tuple)
    added: int = 0
    removed: int = 0

    def __post_init__(self) -> None:
        if type(self.files) is not tuple:
            raise TypeError("files must be a tuple")
        if type(self.extensions) is not tuple:
            raise TypeError("extensions must be a tuple")
        for item in self.files:
            if type(item) is not FileDiffSummary:
                raise TypeError("files must contain FileDiffSummary items")
        for item in self.extensions:
            if type(item) is not ExtensionSummary:
                raise TypeError("extensions must contain ExtensionSummary items")
        _check_count("added", self.added)
        _check_count("removed", self.removed)


def extension_of(path: str) -> str:
    """Return the extension of the final path component, or ``""``.

    ``"src/a.tar.gz"`` gives ``".gz"``; ``"Makefile"`` and dotfiles such as
    ``".gitignore"`` give ``""``.
    """
    _check_str("path", path)
    return PurePosixPath(path).suffix


@dataclass
class _Section:
    diff_path: str | None = None
    old_path: str | None = None
    new_path: str | None = None
    seen_old: bool = False
    seen_new: bool = False
    added: int = 0
    removed: int = 0
    hunk_old_left: int = 0
    hunk_new_left: int = 0

    def in_hunk(self) -> bool:
        return self.hunk_old_left > 0 or self.hunk_new_left > 0

    def resolved_path(self) -> str:
        path = self.new_path or self.old_path or self.diff_path
        if path is None:
            raise ValueError("diff section has no resolvable file path")
        return path


def _strip_cr(line: str) -> str:
    return line[:-1] if line.endswith("\r") else line


def _clean_header_path(raw: str, lineno: int) -> str | None:
    """Return the repository path in a ---/+++ header, or None for /dev/null."""
    value = raw.split("\t", 1)[0].rstrip()
    if value.startswith('"'):
        raise ValueError(f"line {lineno}: quoted paths are not supported")
    if value == _DEV_NULL:
        return None
    if value.startswith(("a/", "b/")):
        value = value[2:]
    if not value or value.startswith("/") or value.startswith(".."):
        raise ValueError(f"line {lineno}: unsafe or empty path {raw!r}")
    return value


def _diff_git_path(line: str, lineno: int) -> str:
    rest = line[len(_DIFF_GIT_PREFIX):]
    if rest.startswith('"'):
        raise ValueError(f"line {lineno}: quoted paths are not supported")
    if not rest.startswith("a/") or " b/" not in rest:
        raise ValueError(f"line {lineno}: malformed diff --git header")
    new_side = rest[rest.rfind(" b/") + len(" b/"):]
    if not new_side or new_side.startswith("/") or new_side.startswith(".."):
        raise ValueError(f"line {lineno}: unsafe or empty path")
    return new_side


def diff_summary(diff_text: str) -> DiffSummary:
    """Summarise added and removed lines of a unified diff.

    Raises ``TypeError`` if ``diff_text`` is not a ``str`` and ``ValueError``
    for malformed input: bad hunk headers, hunk bodies that do not match their
    declared line counts, body lines outside a hunk structure, unsafe paths, or
    quoted paths.
    """
    _check_str("diff_text", diff_text)

    sections: list[_Section] = []
    current: _Section | None = None

    for lineno, raw_line in enumerate(diff_text.split("\n"), start=1):
        line = _strip_cr(raw_line)

        if current is not None and current.in_hunk():
            if line.startswith("+"):
                current.added += 1
                current.hunk_new_left -= 1
            elif line.startswith("-"):
                current.removed += 1
                current.hunk_old_left -= 1
            elif line.startswith("\\"):
                pass  # "\ No newline at end of file"
            elif line == "" or line.startswith(" "):
                current.hunk_old_left -= 1
                current.hunk_new_left -= 1
            else:
                raise ValueError(f"line {lineno}: unexpected hunk line {line!r}")
            if current.hunk_old_left < 0 or current.hunk_new_left < 0:
                raise ValueError(f"line {lineno}: hunk has more lines than declared")
            continue

        if line.startswith(_DIFF_GIT_PREFIX):
            current = _Section(diff_path=_diff_git_path(line, lineno))
            sections.append(current)
        elif line.startswith(_OLD_HEADER):
            if current is None or current.seen_old:
                current = _Section()
                sections.append(current)
            current.seen_old = True
            current.old_path = _clean_header_path(line[len(_OLD_HEADER):], lineno)
        elif line.startswith(_NEW_HEADER):
            if current is None or current.seen_new:
                current = _Section()
                sections.append(current)
            current.seen_new = True
            current.new_path = _clean_header_path(line[len(_NEW_HEADER):], lineno)
        elif line.startswith("@@"):
            if current is None:
                raise ValueError(f"line {lineno}: hunk header without a file")
            match = _HUNK_RE.match(line)
            if match is None:
                raise ValueError(f"line {lineno}: malformed hunk header {line!r}")
            old_count = match.group("old_count")
            new_count = match.group("new_count")
            current.hunk_old_left = 1 if old_count is None else int(old_count)
            current.hunk_new_left = 1 if new_count is None else int(new_count)
        elif line.startswith(("+", "-", " ")):
            raise ValueError(f"line {lineno}: hunk line outside a hunk {line!r}")
        # Other extended headers (index, mode, rename, Binary files, blank
        # separators) carry no line counts and are ignored.

    for section in sections:
        if section.in_hunk():
            raise ValueError("diff ends inside a hunk; line counts are short")

    per_path: dict[str, list[int]] = {}
    for section in sections:
        path = section.resolved_path()
        totals = per_path.setdefault(path, [0, 0])
        totals[0] += section.added
        totals[1] += section.removed

    files = tuple(
        FileDiffSummary(
            path=path,
            extension=extension_of(path),
            added=totals[0],
            removed=totals[1],
        )
        for path, totals in sorted(per_path.items())
    )

    per_ext: dict[str, list[int]] = {}
    for item in files:
        bucket = per_ext.setdefault(item.extension, [0, 0, 0])
        bucket[0] += 1
        bucket[1] += item.added
        bucket[2] += item.removed
    extensions = tuple(
        ExtensionSummary(extension=ext, files=b[0], added=b[1], removed=b[2])
        for ext, b in sorted(per_ext.items())
    )

    return DiffSummary(
        files=files,
        extensions=extensions,
        added=sum(f.added for f in files),
        removed=sum(f.removed for f in files),
    )
