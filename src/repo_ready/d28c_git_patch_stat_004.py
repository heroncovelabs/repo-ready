"""Per-file statistics for unified Git diffs (variant d28c-004).

``parse_patch`` reads the output of ``git diff`` and returns a
:class:`PatchStat` holding one :class:`FileStat` per file, sorted by path.
Each record carries added/deleted line counts, the change status (including
rename and copy detection from Git's extended headers) and a binary flag.

Parsing is strict: hunk bodies are consumed by the counts in their ``@@``
headers, and malformed headers, truncated hunks, unsafe paths, duplicate
files and unrecognised lines all raise :class:`PatchStatError` with the
offending line number.  C-style quoted paths are not supported.

``check_allowlist`` reports touched paths that no allowlist pattern permits.
A pattern ending in ``/`` matches everything below that directory; any other
pattern is an :func:`fnmatch.fnmatchcase` glob, where ``*`` also matches ``/``.
"""

from __future__ import annotations

import fnmatch
import re
from collections.abc import Iterable
from dataclasses import dataclass

__all__ = [
    "STATUSES",
    "FileStat",
    "PatchStat",
    "PatchStatError",
    "check_allowlist",
    "is_path_allowed",
    "parse_patch",
]

STATUSES = ("added", "copied", "deleted", "modified", "renamed")

_DIFF_GIT = "diff --git "
_DEV_NULL = "/dev/null"
_HUNK_RE = re.compile(r"@@ -\d+(?:,(\d+))? \+\d+(?:,(\d+))? @@(?: .*)?")
_IGNORED_HEADERS = ("index ", "old mode ", "new mode ", "similarity index ", "dissimilarity index ")


class PatchStatError(ValueError):
    """Raised when a patch, record or allowlist is malformed."""


@dataclass(frozen=True)
class FileStat:
    """Line counts and status for one file in a patch.

    ``old_path`` is set only for renamed and copied files; for deletions
    ``path`` is the removed file.
    """

    path: str
    additions: int = 0
    deletions: int = 0
    status: str = "modified"
    old_path: str | None = None
    binary: bool = False

    def __post_init__(self) -> None:
        _check_path(self.path, "path")
        for name in ("additions", "deletions"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise PatchStatError(f"{name} must be a non-negative integer, got {value!r}")
        if self.status not in STATUSES:
            raise PatchStatError(f"status must be one of {STATUSES}, got {self.status!r}")
        if self.status in ("renamed", "copied"):
            if self.old_path is None:
                raise PatchStatError(f"{self.status} file {self.path!r} requires old_path")
            _check_path(self.old_path, "old_path")
        elif self.old_path is not None:
            raise PatchStatError(f"old_path is only valid for renamed or copied files, not {self.status!r}")
        if not isinstance(self.binary, bool):
            raise PatchStatError(f"binary must be a bool, got {self.binary!r}")

    @property
    def is_rename(self) -> bool:
        return self.status == "renamed"

    @property
    def touched_paths(self) -> tuple[str, ...]:
        """Sorted paths this change reads from or writes to."""
        if self.old_path is None or self.old_path == self.path:
            return (self.path,)
        return tuple(sorted((self.path, self.old_path)))


@dataclass(frozen=True)
class PatchStat:
    """All file records of a patch, sorted by path."""

    files: tuple[FileStat, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.files, tuple) or not all(isinstance(f, FileStat) for f in self.files):
            raise PatchStatError("files must be a tuple of FileStat")
        paths = [f.path for f in self.files]
        if paths != sorted(paths):
            raise PatchStatError("files must be sorted by path")
        if len(set(paths)) != len(paths):
            raise PatchStatError("files must not contain duplicate paths")

    @property
    def additions(self) -> int:
        return sum(f.additions for f in self.files)

    @property
    def deletions(self) -> int:
        return sum(f.deletions for f in self.files)

    @property
    def renames(self) -> tuple[FileStat, ...]:
        return tuple(f for f in self.files if f.is_rename)


@dataclass
class _Section:
    """Raw metadata collected for one ``diff --git`` section."""

    line_no: int
    header_old: str | None
    header_new: str | None
    minus: str | None = None
    plus: str | None = None
    rename_from: str | None = None
    rename_to: str | None = None
    copy_from: str | None = None
    copy_to: str | None = None
    new_file: bool = False
    deleted_file: bool = False
    binary: bool = False
    seen_hunk: bool = False
    additions: int = 0
    deletions: int = 0


def parse_patch(diff_text: str) -> PatchStat:
    """Parse ``git diff`` output into per-file statistics.

    Empty or blank input yields an empty :class:`PatchStat`.
    """
    if not isinstance(diff_text, str):
        raise TypeError("diff_text must be a string")

    sections: list[_Section] = []
    current: _Section | None = None
    old_left = new_left = 0
    lines = diff_text.split("\n")
    if lines[-1] == "":
        lines.pop()  # the final newline terminates a line rather than adding an empty one
    for line_no, raw in enumerate(lines, start=1):
        line = raw.removesuffix("\r")
        if old_left or new_left:
            old_left, new_left = _consume_hunk_line(current, line, line_no, old_left, new_left)
        elif line.startswith(_DIFF_GIT):
            current = _Section(line_no, *_split_git_header(line[len(_DIFF_GIT) :], line_no))
            sections.append(current)
        elif not line.strip():
            continue
        elif current is None:
            raise PatchStatError(f"line {line_no}: expected 'diff --git' header, got {line!r}")
        elif line.startswith("@@"):
            old_left, new_left = _parse_hunk_header(line, line_no)
            current.seen_hunk = True
        elif line.startswith("\\") and current.seen_hunk:
            continue
        elif current.seen_hunk:
            raise PatchStatError(f"line {line_no}: unexpected line after hunk: {line!r}")
        else:
            _apply_header(current, line, line_no)
    if old_left or new_left:
        raise PatchStatError(f"patch ends inside a hunk ({old_left} old / {new_left} new lines missing)")

    stats = sorted((_finish(section) for section in sections), key=lambda stat: stat.path)
    for previous, stat in zip(stats, stats[1:]):
        if previous.path == stat.path:
            raise PatchStatError(f"duplicate file in patch: {stat.path!r}")
    return PatchStat(tuple(stats))


def is_path_allowed(path: str, allowlist: Iterable[str]) -> bool:
    """Return whether ``path`` matches any pattern in ``allowlist``."""
    _check_path(path, "path")
    return _matches(path, _validate_patterns(allowlist))


def check_allowlist(patch: PatchStat, allowlist: Iterable[str]) -> tuple[str, ...]:
    """Return sorted paths touched by ``patch`` that ``allowlist`` does not permit.

    Renames and copies are checked on both their source and destination.
    """
    if not isinstance(patch, PatchStat):
        raise TypeError("patch must be a PatchStat")
    patterns = _validate_patterns(allowlist)
    touched = {path for stat in patch.files for path in stat.touched_paths}
    return tuple(sorted(path for path in touched if not _matches(path, patterns)))


def _consume_hunk_line(
    section: _Section | None, line: str, line_no: int, old_left: int, new_left: int
) -> tuple[int, int]:
    assert section is not None
    prefix = line[:1]
    if prefix == "\\":
        return old_left, new_left
    if prefix in ("", " ") and old_left and new_left:
        return old_left - 1, new_left - 1
    if prefix == "-" and old_left:
        section.deletions += 1
        return old_left - 1, new_left
    if prefix == "+" and new_left:
        section.additions += 1
        return old_left, new_left - 1
    raise PatchStatError(f"line {line_no}: hunk line does not match header counts: {line!r}")


def _parse_hunk_header(line: str, line_no: int) -> tuple[int, int]:
    match = _HUNK_RE.fullmatch(line)
    if match is None:
        raise PatchStatError(f"line {line_no}: malformed hunk header: {line!r}")
    old_count, new_count = (1 if group is None else int(group) for group in match.groups())
    if old_count == 0 and new_count == 0:
        raise PatchStatError(f"line {line_no}: empty hunk: {line!r}")
    return old_count, new_count


def _split_git_header(rest: str, line_no: int) -> tuple[str | None, str | None]:
    """Split ``a/<old> b/<new>``; return ``(None, None)`` if spaces make it ambiguous."""
    if not rest.startswith("a/"):
        raise PatchStatError(f"line {line_no}: malformed diff header (quoted paths are unsupported)")
    splits = [i for i in range(len(rest)) if rest.startswith(" b/", i)]
    if not splits:
        raise PatchStatError(f"line {line_no}: malformed diff header: missing 'b/' path")
    if len(splits) == 1:
        old, new = rest[2 : splits[0]], rest[splits[0] + 3 :]
    else:
        middle = (len(rest) - 1) // 2
        if middle not in splits or rest[2:middle] != rest[middle + 3 :]:
            return None, None
        old = new = rest[2:middle]
    return _check_path(old, f"line {line_no}"), _check_path(new, f"line {line_no}")


def _apply_header(section: _Section, line: str, line_no: int) -> None:
    where = f"line {line_no}"
    if line.startswith("--- "):
        section.minus = _side_path(line[4:], "a/", where)
    elif line.startswith("+++ "):
        section.plus = _side_path(line[4:], "b/", where)
    elif line.startswith("rename from "):
        section.rename_from = _check_path(line[12:], where)
    elif line.startswith("rename to "):
        section.rename_to = _check_path(line[10:], where)
    elif line.startswith("copy from "):
        section.copy_from = _check_path(line[10:], where)
    elif line.startswith("copy to "):
        section.copy_to = _check_path(line[8:], where)
    elif line.startswith("new file mode "):
        section.new_file = True
    elif line.startswith("deleted file mode "):
        section.deleted_file = True
    elif line.startswith("Binary files ") and line.endswith(" differ"):
        section.binary = True
    elif not line.startswith(_IGNORED_HEADERS):
        raise PatchStatError(f"{where}: unrecognised header line: {line!r}")


def _side_path(value: str, prefix: str, where: str) -> str:
    value = value.split("\t", 1)[0]
    if value == _DEV_NULL:
        return _DEV_NULL
    if not value.startswith(prefix):
        raise PatchStatError(f"{where}: expected path starting with {prefix!r}, got {value!r}")
    return _check_path(value[len(prefix) :], where)


def _check_path(path: object, where: str) -> str:
    if not isinstance(path, str) or not path:
        raise PatchStatError(f"{where}: path must be a non-empty string, got {path!r}")
    if path.startswith("/") or "\x00" in path or ".." in path.split("/"):
        raise PatchStatError(f"{where}: unsafe path: {path!r}")
    return path


def _finish(section: _Section) -> FileStat:
    where = f"diff starting at line {section.line_no}"
    renamed = section.rename_from is not None or section.rename_to is not None
    copied = section.copy_from is not None or section.copy_to is not None
    added = section.new_file or section.minus == _DEV_NULL
    deleted = section.deleted_file or section.plus == _DEV_NULL
    old = next(
        (p for p in (section.rename_from, section.copy_from, section.minus, section.header_old)
         if p is not None and p != _DEV_NULL),
        None,
    )
    new = next(
        (p for p in (section.rename_to, section.copy_to, section.plus, section.header_new)
         if p is not None and p != _DEV_NULL),
        None,
    )
    counts = {"additions": section.additions, "deletions": section.deletions, "binary": section.binary}

    if renamed or copied:
        status = "renamed" if renamed else "copied"
        source, target = (
            (section.rename_from, section.rename_to) if renamed else (section.copy_from, section.copy_to)
        )
        if (renamed and copied) or added or deleted:
            raise PatchStatError(f"{where}: conflicting {status} metadata")
        if source is None or target is None:
            raise PatchStatError(f"{where}: incomplete {status} metadata")
        return FileStat(target, status=status, old_path=source, **counts)
    if added and deleted:
        raise PatchStatError(f"{where}: file cannot be both added and deleted")
    if old is not None and new is not None and old != new:
        raise PatchStatError(f"{where}: old path {old!r} differs from new path {new!r} without rename")
    path = new if new is not None else old
    if path is None:
        raise PatchStatError(f"{where}: cannot determine file path")
    status = "added" if added else "deleted" if deleted else "modified"
    return FileStat(path, status=status, **counts)


def _validate_patterns(allowlist: Iterable[str]) -> tuple[str, ...]:
    if isinstance(allowlist, str) or not isinstance(allowlist, Iterable):
        raise TypeError("allowlist must be an iterable of pattern strings")
    patterns = tuple(allowlist)
    for pattern in patterns:
        if not isinstance(pattern, str) or not pattern or pattern != pattern.strip():
            raise PatchStatError(f"allowlist pattern must be a non-empty, unpadded string: {pattern!r}")
        if pattern.startswith("/"):
            raise PatchStatError(f"allowlist pattern must be repository-relative: {pattern!r}")
    return patterns


def _matches(path: str, patterns: tuple[str, ...]) -> bool:
    return any(
        path.startswith(pattern) if pattern.endswith("/") else fnmatch.fnmatchcase(path, pattern)
        for pattern in patterns
    )
