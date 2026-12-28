"""Per-file statistics for unified Git diffs (variant d28c-124).

``parse_patch_stat`` reads the text produced by ``git diff`` and returns one
:class:`FileStat` per file with its added and deleted line counts and its
status (added, deleted, modified, renamed or copied).  Parsing is strict: hunk
bodies must match the line counts declared in their ``@@`` headers, every line
must belong to a recognised record, and paths must be safe repository-relative
POSIX paths.  Any violation raises :class:`PatchStatError` naming the line.

``find_disallowed_paths`` checks the touched paths against an allowlist of
patterns.  A pattern ending in ``/`` allows everything below that directory;
any other pattern is matched with :func:`fnmatch.fnmatchcase`, where ``*`` also
matches ``/``.  Renames and copies are checked on both their source and
destination paths, and deletions on the deleted path.

Results are deterministic: files are ordered by path and violations are sorted.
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
    "find_disallowed_paths",
    "parse_patch_stat",
]

STATUSES = ("added", "copied", "deleted", "modified", "renamed")

_DIFF_GIT_PREFIX = "diff --git "
_DEV_NULL = "/dev/null"
_HUNK_RE = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@(?: .*)?$")
_NO_NEWLINE_PREFIX = "\\"
_IGNORED_PREFIXES = (
    "index ",
    "old mode ",
    "new mode ",
    "similarity index ",
    "dissimilarity index ",
)


class PatchStatError(ValueError):
    """Raised when a diff or allowlist is malformed."""


@dataclass(frozen=True)
class FileStat:
    """Line counts for one file in a patch.

    ``path`` is the new path, or the old path for a deleted file.
    ``old_path`` is set only for renamed and copied files.
    """

    path: str
    status: str
    additions: int = 0
    deletions: int = 0
    old_path: str | None = None
    binary: bool = False

    @property
    def is_rename(self) -> bool:
        return self.status == "renamed"

    @property
    def touched_paths(self) -> tuple[str, ...]:
        """Every path this change affects, sorted and de-duplicated."""
        paths = {self.path}
        if self.old_path is not None:
            paths.add(self.old_path)
        return tuple(sorted(paths))


@dataclass(frozen=True)
class PatchStat:
    """Statistics for a whole patch, with ``files`` sorted by path."""

    files: tuple[FileStat, ...] = ()

    @property
    def additions(self) -> int:
        return sum(item.additions for item in self.files)

    @property
    def deletions(self) -> int:
        return sum(item.deletions for item in self.files)

    @property
    def renames(self) -> tuple[FileStat, ...]:
        return tuple(item for item in self.files if item.is_rename)


@dataclass
class _Section:
    """Mutable state collected for one ``diff --git`` block."""

    line_no: int
    header_old: str
    header_new: str
    minus: str | None = None
    plus: str | None = None
    rename_from: str | None = None
    rename_to: str | None = None
    copy_from: str | None = None
    copy_to: str | None = None
    new_file: bool = False
    deleted_file: bool = False
    binary: bool = False
    saw_hunk: bool = False
    additions: int = 0
    deletions: int = 0


def parse_patch_stat(diff_text: str) -> PatchStat:
    """Parse ``diff_text`` and return per-file statistics.

    An empty string yields an empty :class:`PatchStat`.
    """
    if not isinstance(diff_text, str):
        raise TypeError("diff_text must be a string")

    sections: list[_Section] = []
    current: _Section | None = None
    old_left = new_left = 0
    after_hunk_line = False

    for line_no, line in enumerate(diff_text.splitlines(), start=1):
        if old_left or new_left:
            assert current is not None
            old_left, new_left = _consume_hunk_line(current, line, line_no, old_left, new_left)
            after_hunk_line = True
            continue
        if line.startswith(_NO_NEWLINE_PREFIX) and after_hunk_line:
            continue
        after_hunk_line = False

        if line.startswith(_DIFF_GIT_PREFIX):
            header_old, header_new = _parse_diff_git(line[len(_DIFF_GIT_PREFIX) :], line_no)
            current = _Section(line_no, header_old, header_new)
            sections.append(current)
            continue
        if current is None:
            raise PatchStatError(f"line {line_no}: expected 'diff --git' header")

        if line.startswith("@@"):
            if current.minus is None or current.plus is None:
                raise PatchStatError(f"line {line_no}: hunk before '---'/'+++' headers")
            old_left, new_left = _parse_hunk_header(line, line_no)
            current.saw_hunk = True
        elif current.saw_hunk:
            raise PatchStatError(f"line {line_no}: unexpected line after hunk: {line!r}")
        else:
            _parse_extended_header(current, line, line_no)

    if old_left or new_left:
        raise PatchStatError(
            f"patch ends inside a hunk ({old_left} old and {new_left} new lines missing)"
        )

    files = [_build_file_stat(section) for section in sections]
    _reject_duplicates(files)
    return PatchStat(files=tuple(sorted(files, key=lambda item: item.path)))


def find_disallowed_paths(stat: PatchStat, allowlist: Iterable[str]) -> tuple[str, ...]:
    """Return sorted paths touched by ``stat`` that no allowlist pattern permits."""
    if not isinstance(stat, PatchStat):
        raise TypeError("stat must be a PatchStat")
    if isinstance(allowlist, str):
        raise TypeError("allowlist must be an iterable of strings, not a string")
    patterns = tuple(allowlist)
    for pattern in patterns:
        _validate_pattern(pattern)

    touched = {path for item in stat.files for path in item.touched_paths}
    return tuple(
        sorted(path for path in touched if not any(_matches(path, p) for p in patterns))
    )


def _consume_hunk_line(
    section: _Section, line: str, line_no: int, old_left: int, new_left: int
) -> tuple[int, int]:
    marker = line[:1]
    if marker == "+":
        new_left -= 1
        section.additions += 1
    elif marker == "-":
        old_left -= 1
        section.deletions += 1
    elif marker == " ":
        old_left -= 1
        new_left -= 1
    elif marker == _NO_NEWLINE_PREFIX:
        return old_left, new_left
    else:
        raise PatchStatError(f"line {line_no}: invalid hunk line {line!r}")
    if old_left < 0 or new_left < 0:
        raise PatchStatError(f"line {line_no}: hunk has more lines than its header declares")
    return old_left, new_left


def _parse_hunk_header(line: str, line_no: int) -> tuple[int, int]:
    match = _HUNK_RE.match(line)
    if match is None:
        raise PatchStatError(f"line {line_no}: malformed hunk header {line!r}")
    old_start, old_count, new_start, new_count = (
        int(value) if value is not None else 1 for value in match.groups()
    )
    if old_count == 0 and new_count == 0:
        raise PatchStatError(f"line {line_no}: empty hunk")
    if (old_start == 0 and old_count) or (new_start == 0 and new_count):
        raise PatchStatError(f"line {line_no}: hunk range starts at line 0")
    return old_count, new_count


def _parse_extended_header(section: _Section, line: str, line_no: int) -> None:
    if line.startswith(_IGNORED_PREFIXES):
        return
    if line.startswith("new file mode "):
        section.new_file = True
    elif line.startswith("deleted file mode "):
        section.deleted_file = True
    elif line.startswith("rename from "):
        section.rename_from = _validate_path(line[len("rename from ") :], line_no)
    elif line.startswith("rename to "):
        section.rename_to = _validate_path(line[len("rename to ") :], line_no)
    elif line.startswith("copy from "):
        section.copy_from = _validate_path(line[len("copy from ") :], line_no)
    elif line.startswith("copy to "):
        section.copy_to = _validate_path(line[len("copy to ") :], line_no)
    elif line.startswith("Binary files ") and line.endswith(" differ"):
        section.binary = True
    elif line.startswith("--- ") and section.minus is None:
        section.minus = _parse_file_header(line[4:], "a/", line_no)
    elif line.startswith("+++ ") and section.minus is not None and section.plus is None:
        section.plus = _parse_file_header(line[4:], "b/", line_no)
    else:
        raise PatchStatError(f"line {line_no}: unrecognised diff line {line!r}")


def _parse_diff_git(rest: str, line_no: int) -> tuple[str, str]:
    """Split ``a/<old> b/<new>``; equal halves disambiguate paths with spaces."""
    if rest.startswith('"'):
        raise PatchStatError(f"line {line_no}: quoted paths are not supported")
    half = (len(rest) - 1) // 2
    if len(rest) % 2 == 1 and rest[half] == " " and rest[:half][2:] == rest[half + 1 :][2:]:
        old, new = rest[:half], rest[half + 1 :]
    else:
        old, sep, tail = rest.partition(" b/")
        if not sep:
            raise PatchStatError(f"line {line_no}: malformed 'diff --git' header")
        new = "b/" + tail
    if not old.startswith("a/") or not new.startswith("b/"):
        raise PatchStatError(f"line {line_no}: malformed 'diff --git' header")
    return _validate_path(old[2:], line_no), _validate_path(new[2:], line_no)


def _parse_file_header(raw: str, prefix: str, line_no: int) -> str:
    """Return the path from a ``---``/``+++`` header, or ``/dev/null``."""
    raw = raw.split("\t", 1)[0]
    if raw == _DEV_NULL:
        return _DEV_NULL
    if raw.startswith('"'):
        raise PatchStatError(f"line {line_no}: quoted paths are not supported")
    if not raw.startswith(prefix):
        raise PatchStatError(f"line {line_no}: expected path starting with {prefix!r}")
    return _validate_path(raw[len(prefix) :], line_no)


def _validate_path(path: str, line_no: int) -> str:
    parts = path.split("/")
    if (
        not path
        or path.startswith("/")
        or "\x00" in path
        or any(part in ("", ".", "..") for part in parts)
    ):
        raise PatchStatError(f"line {line_no}: unsafe or empty path {path!r}")
    return path


def _build_file_stat(section: _Section) -> FileStat:
    where = f"diff at line {section.line_no}"
    if section.saw_hunk and section.binary:
        raise PatchStatError(f"{where}: binary file with text hunks")
    if (section.rename_from is None) != (section.rename_to is None):
        raise PatchStatError(f"{where}: incomplete rename metadata")
    if (section.copy_from is None) != (section.copy_to is None):
        raise PatchStatError(f"{where}: incomplete copy metadata")

    old_path = section.header_old
    new_path = section.header_new
    if section.minus is not None and section.minus != _DEV_NULL:
        old_path = section.minus
    if section.plus is not None and section.plus != _DEV_NULL:
        new_path = section.plus
    is_new = section.new_file or section.minus == _DEV_NULL
    is_deleted = section.deleted_file or section.plus == _DEV_NULL
    if is_new and is_deleted:
        raise PatchStatError(f"{where}: file is both added and deleted")

    source = section.rename_from or section.copy_from
    target = section.rename_to or section.copy_to
    if source is not None and (source, target) != (old_path, new_path):
        raise PatchStatError(f"{where}: rename/copy paths disagree with file headers")
    if source is not None and (is_new or is_deleted):
        raise PatchStatError(f"{where}: rename/copy cannot add or delete a file")

    if is_new:
        status, path, origin = "added", new_path, None
    elif is_deleted:
        status, path, origin = "deleted", old_path, None
    elif section.copy_from is not None:
        status, path, origin = "copied", new_path, old_path
    elif section.rename_from is not None or old_path != new_path:
        status, path, origin = "renamed", new_path, old_path
    else:
        status, path, origin = "modified", new_path, None
    return FileStat(
        path=path,
        status=status,
        additions=section.additions,
        deletions=section.deletions,
        old_path=origin,
        binary=section.binary,
    )


def _reject_duplicates(files: list[FileStat]) -> None:
    seen: set[str] = set()
    for item in files:
        if item.path in seen:
            raise PatchStatError(f"file {item.path!r} appears more than once")
        seen.add(item.path)


def _validate_pattern(pattern: object) -> None:
    if not isinstance(pattern, str):
        raise TypeError("allowlist patterns must be strings")
    if not pattern.strip() or pattern != pattern.strip():
        raise PatchStatError(f"allowlist pattern {pattern!r} is blank or padded")
    parts = pattern.rstrip("/").split("/")
    if pattern.startswith("/") or "\x00" in pattern or any(p in ("", ".", "..") for p in parts):
        raise PatchStatError(f"allowlist pattern {pattern!r} is not a relative path")


def _matches(path: str, pattern: str) -> bool:
    if pattern.endswith("/"):
        return path.startswith(pattern)
    return fnmatchcase(path, pattern)
