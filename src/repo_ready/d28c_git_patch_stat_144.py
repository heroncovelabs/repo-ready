"""Per-file statistics for ``git diff`` patches (variant d28c-144).

:func:`parse_patch` reads the unified diff emitted by ``git diff`` and returns
one :class:`FileStat` per file with its added/deleted line counts, change
status and rename source.  Parsing is strict: hunk headers must agree with the
hunk bodies, unknown header lines are rejected and every path must be a safe
repository-relative POSIX path.  Any violation raises :class:`PatchStatError`.

:func:`check_allowlist` reports the changed paths that fall outside a set of
allowed patterns.  Results are always sorted so output is deterministic.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass
from fnmatch import fnmatchcase

__all__ = [
    "FileStat",
    "PatchStat",
    "PatchStatError",
    "check_allowlist",
    "parse_patch",
]

_DIFF_GIT_PREFIX = "diff --git "
_DEV_NULL = "/dev/null"
_HUNK_RE = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@(?: .*)?$")
_IGNORED_HEADERS = ("index ", "old mode ", "new mode ", "similarity index ", "dissimilarity index ")


class PatchStatError(ValueError):
    """Raised when a patch or allowlist is malformed."""


@dataclass(frozen=True)
class FileStat:
    """Change summary for one file in a patch."""

    path: str
    additions: int
    deletions: int
    status: str
    old_path: str | None = None
    binary: bool = False

    @property
    def changes(self) -> int:
        return self.additions + self.deletions


@dataclass(frozen=True)
class PatchStat:
    """All file summaries of a patch, sorted by path."""

    files: tuple[FileStat, ...]

    @property
    def additions(self) -> int:
        return sum(item.additions for item in self.files)

    @property
    def deletions(self) -> int:
        return sum(item.deletions for item in self.files)

    @property
    def renames(self) -> tuple[tuple[str, str], ...]:
        """``(old_path, new_path)`` pairs for every renamed file."""
        return tuple((item.old_path, item.path) for item in self.files if item.old_path is not None)


@dataclass
class _Section:
    """Mutable parse state for one ``diff --git`` block."""

    line_no: int
    header_old: str | None
    header_new: str | None
    old_path: str | None = None
    new_path: str | None = None
    rename_from: str | None = None
    rename_to: str | None = None
    new_file: bool = False
    deleted_file: bool = False
    binary: bool = False
    saw_old_header: bool = False
    saw_new_header: bool = False
    hunks: int = 0
    additions: int = 0
    deletions: int = 0


def parse_patch(text: str) -> PatchStat:
    """Parse ``git diff`` output into per-file statistics.

    An empty (or whitespace-only) patch yields an empty :class:`PatchStat`.
    """
    if not isinstance(text, str):
        raise TypeError("patch text must be a string")

    lines = text.splitlines()
    sections: list[_Section] = []
    current: _Section | None = None
    index = 0
    while index < len(lines):
        line = lines[index]
        line_no = index + 1
        index += 1

        if line.startswith(_DIFF_GIT_PREFIX):
            header_old, header_new = _split_diff_git(line[len(_DIFF_GIT_PREFIX) :], line_no)
            current = _Section(line_no, header_old, header_new)
            sections.append(current)
            continue
        if current is None:
            if line.strip():
                raise PatchStatError(f"line {line_no}: expected 'diff --git' header")
            continue

        hunk = _HUNK_RE.match(line)
        if hunk:
            if not current.saw_new_header:
                raise PatchStatError(f"line {line_no}: hunk without '---'/'+++' file headers")
            old_count = 1 if hunk.group(2) is None else int(hunk.group(2))
            new_count = 1 if hunk.group(4) is None else int(hunk.group(4))
            index = _consume_hunk(lines, index, old_count, new_count, current)
            current.hunks += 1
        elif current.hunks:
            if not line.startswith("\\"):
                raise PatchStatError(f"line {line_no}: unexpected line after hunk: {line!r}")
        else:
            _parse_header_line(line, line_no, current)

    stats = [_finish(section) for section in sections]
    stats.sort(key=lambda item: item.path)
    for previous, item in zip(stats, stats[1:]):
        if previous.path == item.path:
            raise PatchStatError(f"duplicate entry for path {item.path!r}")
    return PatchStat(tuple(stats))


def check_allowlist(stat: PatchStat, allowed: Iterable[str]) -> tuple[str, ...]:
    """Return sorted paths touched by ``stat`` that no ``allowed`` pattern covers.

    A pattern ending in ``/`` allows everything below that directory; any other
    pattern is matched with :func:`fnmatch.fnmatchcase` (``*`` also matches
    ``/``).  Renames must have both their source and destination allowed.
    """
    if not isinstance(stat, PatchStat):
        raise TypeError("stat must be a PatchStat")
    if isinstance(allowed, (str, bytes)):
        raise TypeError("allowed must be an iterable of patterns, not a single string")
    patterns = tuple(allowed)
    for pattern in patterns:
        if not isinstance(pattern, str):
            raise TypeError("allowlist patterns must be strings")
        if not pattern.strip() or pattern.startswith("/") or "\\" in pattern:
            raise PatchStatError(f"invalid allowlist pattern {pattern!r}")

    touched = set()
    for item in stat.files:
        touched.add(item.path)
        if item.old_path is not None:
            touched.add(item.old_path)
    return tuple(sorted(path for path in touched if not _is_allowed(path, patterns)))


def _is_allowed(path: str, patterns: tuple[str, ...]) -> bool:
    for pattern in patterns:
        if pattern.endswith("/"):
            if path.startswith(pattern):
                return True
        elif fnmatchcase(path, pattern):
            return True
    return False


def _split_diff_git(rest: str, line_no: int) -> tuple[str | None, str | None]:
    """Split ``a/<old> b/<new>``; return ``(None, None)`` when ambiguous."""
    if rest.startswith('"'):
        raise PatchStatError(f"line {line_no}: quoted paths are not supported")
    if not rest.startswith("a/"):
        raise PatchStatError(f"line {line_no}: malformed 'diff --git' header")
    # Unchanged path: "a/P b/P" can be split exactly even if P contains spaces.
    length = (len(rest) - 5) // 2
    same = rest[2 : 2 + length]
    if length > 0 and rest == f"a/{same} b/{same}":
        return same, same
    if rest.count(" b/") == 1:
        old, new = rest[2:].split(" b/")
        return old, new
    return None, None


def _parse_header_line(line: str, line_no: int, section: _Section) -> None:
    if line.startswith("--- "):
        if section.saw_old_header:
            raise PatchStatError(f"line {line_no}: duplicate '---' header")
        section.old_path = _side_path(line[4:], "a/", line_no)
        section.saw_old_header = True
    elif line.startswith("+++ "):
        if not section.saw_old_header or section.saw_new_header:
            raise PatchStatError(f"line {line_no}: '+++' header must follow a single '---' header")
        section.new_path = _side_path(line[4:], "b/", line_no)
        section.saw_new_header = True
    elif line.startswith("rename from "):
        section.rename_from = line[len("rename from ") :]
    elif line.startswith("rename to "):
        section.rename_to = line[len("rename to ") :]
    elif line.startswith("new file mode "):
        section.new_file = True
    elif line.startswith("deleted file mode "):
        section.deleted_file = True
    elif line.startswith("Binary files ") and line.endswith(" differ"):
        section.binary = True
    elif not line.startswith(_IGNORED_HEADERS):
        raise PatchStatError(f"line {line_no}: unrecognised header line: {line!r}")


def _side_path(raw: str, prefix: str, line_no: int) -> str | None:
    raw = raw.split("\t", 1)[0]
    if raw == _DEV_NULL:
        return None
    if raw.startswith('"'):
        raise PatchStatError(f"line {line_no}: quoted paths are not supported")
    if not raw.startswith(prefix):
        raise PatchStatError(f"line {line_no}: expected path starting with {prefix!r}")
    return raw[len(prefix) :]


def _consume_hunk(lines: list[str], index: int, old_count: int, new_count: int, section: _Section) -> int:
    """Count hunk body lines starting at ``index``; return the next index."""
    while old_count or new_count:
        if index >= len(lines):
            raise PatchStatError("truncated hunk: patch ended before hunk body was complete")
        line = lines[index]
        marker = line[:1]
        if marker == " ":
            old_count -= 1
            new_count -= 1
        elif marker == "-":
            old_count -= 1
            section.deletions += 1
        elif marker == "+":
            new_count -= 1
            section.additions += 1
        elif marker != "\\":
            raise PatchStatError(f"line {index + 1}: invalid hunk line: {line!r}")
        if old_count < 0 or new_count < 0:
            raise PatchStatError(f"line {index + 1}: hunk body exceeds its header line counts")
        index += 1
    return index


def _finish(section: _Section) -> FileStat:
    where = f"diff at line {section.line_no}"
    if (section.rename_from is None) != (section.rename_to is None):
        raise PatchStatError(f"{where}: incomplete rename metadata")
    if section.new_file and section.deleted_file:
        raise PatchStatError(f"{where}: file cannot be both new and deleted")

    if section.saw_new_header:
        old_path, new_path = section.old_path, section.new_path
        if old_path is None and new_path is None:
            raise PatchStatError(f"{where}: both sides are /dev/null")
    elif section.rename_from is not None:
        old_path, new_path = section.rename_from, section.rename_to
    else:
        if section.header_old is None:
            raise PatchStatError(f"{where}: cannot determine paths from 'diff --git' header")
        old_path = None if section.new_file else section.header_old
        new_path = None if section.deleted_file else section.header_new

    if section.rename_from is not None and (old_path, new_path) != (section.rename_from, section.rename_to):
        raise PatchStatError(f"{where}: rename metadata disagrees with file headers")
    if (old_path is None) != section.new_file or (new_path is None) != section.deleted_file:
        raise PatchStatError(f"{where}: file mode headers disagree with file paths")

    for path in (old_path, new_path):
        if path is not None:
            _validate_path(path, where)

    if old_path is None:
        status, path, source = "added", new_path, None
    elif new_path is None:
        status, path, source = "deleted", old_path, None
    elif old_path != new_path:
        status, path, source = "renamed", new_path, old_path
    else:
        status, path, source = "modified", new_path, None
    return FileStat(path, section.additions, section.deletions, status, source, section.binary)


def _validate_path(path: str, where: str) -> None:
    parts = path.split("/")
    if not path or path.startswith("/") or "\x00" in path or any(part in ("", ".", "..") for part in parts):
        raise PatchStatError(f"{where}: unsafe path {path!r}")
