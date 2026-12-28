"""Per-file statistics for unified Git diffs (variant d28c-074).

``parse_patch`` reads the text produced by ``git diff`` (optionally with
``-M``/``-C`` rename and copy detection) and returns one :class:`FileStat` per
file section with its additions, deletions, status and rename information.
Hunk bodies are validated against their ``@@ -a,b +c,d @@`` headers, so a
truncated or hand-edited patch raises :class:`PatchParseError` instead of
producing silently wrong numbers.  Results are sorted by path.

``check_allowlist`` reports which touched paths fall outside a list of allowed
patterns.  A pattern ending in ``/`` allows everything below that directory;
any other pattern is matched against the whole path with
:func:`fnmatch.fnmatchcase`.

Quoted (C-escaped) paths and ``GIT binary patch`` bodies are not supported and
are rejected as malformed input.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass
from fnmatch import fnmatchcase
from typing import Literal

__all__ = [
    "FileStat",
    "FileStatus",
    "PatchParseError",
    "PatchStat",
    "check_allowlist",
    "is_path_allowed",
    "parse_patch",
]

FileStatus = Literal["added", "deleted", "modified", "renamed", "copied"]

_DIFF_GIT_PREFIX = "diff --git "
_DEV_NULL = "/dev/null"
_HUNK_RE = re.compile(
    r"^@@ -(?P<old_start>\d+)(?:,(?P<old_count>\d+))? "
    r"\+(?P<new_start>\d+)(?:,(?P<new_count>\d+))? @@(?: .*)?$"
)
_IGNORED_HEADERS = (
    "index ",
    "old mode ",
    "new mode ",
    "similarity index ",
    "dissimilarity index ",
)


class PatchParseError(ValueError):
    """Raised when patch text is not a well-formed unified Git diff."""

    def __init__(self, line_number: int, message: str) -> None:
        super().__init__(f"line {line_number}: {message}")
        self.line_number = line_number


@dataclass(frozen=True)
class FileStat:
    """Line counts and status for one file section of a patch."""

    old_path: str | None
    new_path: str | None
    additions: int
    deletions: int
    status: FileStatus
    binary: bool = False

    @property
    def path(self) -> str:
        """The path the file has after the patch (or had, if deleted)."""
        path = self.new_path if self.new_path is not None else self.old_path
        assert path is not None  # guaranteed by parse_patch
        return path

    @property
    def is_rename(self) -> bool:
        return self.status == "renamed"


@dataclass(frozen=True)
class PatchStat:
    """All file statistics of a patch, sorted by :attr:`FileStat.path`."""

    files: tuple[FileStat, ...]

    @property
    def total_additions(self) -> int:
        return sum(f.additions for f in self.files)

    @property
    def total_deletions(self) -> int:
        return sum(f.deletions for f in self.files)

    @property
    def renames(self) -> tuple[tuple[str, str], ...]:
        """``(old_path, new_path)`` pairs for every renamed file."""
        return tuple(
            (f.old_path, f.new_path)
            for f in self.files
            if f.is_rename and f.old_path is not None and f.new_path is not None
        )


@dataclass
class _Section:
    line_number: int
    header_old: str | None
    header_new: str | None
    minus_path: str | None = None
    plus_path: str | None = None
    seen_file_headers: bool = False
    rename_from: str | None = None
    rename_to: str | None = None
    copy_from: str | None = None
    copy_to: str | None = None
    new_file: bool = False
    deleted_file: bool = False
    binary: bool = False
    has_hunks: bool = False
    additions: int = 0
    deletions: int = 0


def _split_git_header(line_number: int, rest: str) -> tuple[str | None, str | None]:
    """Split ``a/<old> b/<new>``; ambiguous names are resolved by later headers."""
    if rest.startswith('"'):
        raise PatchParseError(line_number, "quoted paths are not supported")
    if not rest.startswith("a/"):
        raise PatchParseError(line_number, "malformed diff --git header")
    # Without a rename both halves are equal, which makes the split unambiguous.
    if len(rest) % 2 == 1:
        half = len(rest) // 2
        old, new = rest[:half], rest[half + 1 :]
        if rest[half] == " " and new.startswith("b/") and old[2:] == new[2:]:
            return old[2:], new[2:]
    old, sep, new = rest[2:].partition(" b/")
    if not sep or not old or not new:
        raise PatchParseError(line_number, "malformed diff --git header")
    return old, new


def _file_header_path(line_number: int, value: str, prefix: str) -> str | None:
    value = value.split("\t", 1)[0]
    if value == _DEV_NULL:
        return None
    if value.startswith('"'):
        raise PatchParseError(line_number, "quoted paths are not supported")
    if not value.startswith(prefix) or len(value) == len(prefix):
        raise PatchParseError(line_number, f"expected path starting with {prefix!r}")
    return value[len(prefix) :]


def _finish(section: _Section) -> FileStat:
    old_path: str | None = section.header_old
    new_path: str | None = section.header_new
    if section.seen_file_headers:
        old_path, new_path = section.minus_path, section.plus_path
    if section.rename_from is not None or section.rename_to is not None:
        if section.rename_from is None or section.rename_to is None:
            raise PatchParseError(section.line_number, "incomplete rename metadata")
        old_path, new_path = section.rename_from, section.rename_to
    if section.copy_from is not None or section.copy_to is not None:
        if section.copy_from is None or section.copy_to is None:
            raise PatchParseError(section.line_number, "incomplete copy metadata")
        old_path, new_path = section.copy_from, section.copy_to
    if section.new_file:
        old_path = None
    if section.deleted_file:
        new_path = None

    status: FileStatus
    if old_path is None and new_path is None:
        raise PatchParseError(section.line_number, "file section has no path")
    if old_path is None:
        status = "added"
    elif new_path is None:
        status = "deleted"
    elif section.copy_from is not None:
        status = "copied"
    elif old_path != new_path:
        status = "renamed"
    else:
        status = "modified"
    return FileStat(
        old_path=old_path,
        new_path=new_path,
        additions=section.additions,
        deletions=section.deletions,
        status=status,
        binary=section.binary,
    )


def parse_patch(text: str) -> PatchStat:
    """Parse unified Git diff ``text`` into per-file statistics.

    Empty or whitespace-only input yields an empty :class:`PatchStat`.
    Raises :class:`TypeError` for non-string input and
    :class:`PatchParseError` for malformed patches.
    """
    if not isinstance(text, str):
        raise TypeError(f"text must be str, not {type(text).__name__}")

    sections: list[_Section] = []
    current: _Section | None = None
    old_left = new_left = 0

    for number, line in enumerate(text.splitlines(), start=1):
        if old_left or new_left:
            assert current is not None
            marker = line[:1]
            if marker == " " and old_left and new_left:
                old_left -= 1
                new_left -= 1
            elif marker == "-" and old_left:
                old_left -= 1
                current.deletions += 1
            elif marker == "+" and new_left:
                new_left -= 1
                current.additions += 1
            elif marker == "\\":
                pass
            else:
                raise PatchParseError(number, "hunk body does not match its header")
            continue

        if line.startswith(_DIFF_GIT_PREFIX):
            old, new = _split_git_header(number, line[len(_DIFF_GIT_PREFIX) :])
            current = _Section(number, old, new)
            sections.append(current)
            continue
        if not line.strip():
            continue
        if current is None:
            raise PatchParseError(number, "expected 'diff --git' header")

        match = _HUNK_RE.match(line)
        if match:
            if current.binary:
                raise PatchParseError(number, "hunk in binary file section")
            old_left = int(match["old_count"] or 1)
            new_left = int(match["new_count"] or 1)
            for start, count in (("old_start", old_left), ("new_start", new_left)):
                if int(match[start]) == 0 and count != 0:
                    raise PatchParseError(number, "hunk range starts at line 0")
            current.has_hunks = True
        elif line.startswith("\\") and current.has_hunks:
            pass
        elif current.has_hunks:
            raise PatchParseError(number, "unexpected line after hunk")
        elif line.startswith("--- "):
            current.minus_path = _file_header_path(number, line[4:], "a/")
        elif line.startswith("+++ "):
            current.plus_path = _file_header_path(number, line[4:], "b/")
            current.seen_file_headers = True
        elif line.startswith("rename from "):
            current.rename_from = line[len("rename from ") :]
        elif line.startswith("rename to "):
            current.rename_to = line[len("rename to ") :]
        elif line.startswith("copy from "):
            current.copy_from = line[len("copy from ") :]
        elif line.startswith("copy to "):
            current.copy_to = line[len("copy to ") :]
        elif line.startswith("new file mode "):
            current.new_file = True
        elif line.startswith("deleted file mode "):
            current.deleted_file = True
        elif line.startswith("Binary files ") and line.endswith(" differ"):
            current.binary = True
        elif not line.startswith(_IGNORED_HEADERS):
            raise PatchParseError(number, "unrecognised line in file header")

    if old_left or new_left:
        raise PatchParseError(len(text.splitlines()), "patch ends inside a hunk")

    stats: dict[str, FileStat] = {}
    for section in sections:
        stat = _finish(section)
        if stat.path in stats:
            raise PatchParseError(section.line_number, f"duplicate file section for {stat.path!r}")
        stats[stat.path] = stat
    return PatchStat(files=tuple(stats[path] for path in sorted(stats)))


def _validate_patterns(allowed: Iterable[str]) -> tuple[str, ...]:
    if isinstance(allowed, str):
        raise TypeError("allowed must be an iterable of patterns, not a single str")
    patterns = tuple(allowed)
    for pattern in patterns:
        if not isinstance(pattern, str):
            raise TypeError(f"allowlist pattern must be str, not {type(pattern).__name__}")
        if not pattern or pattern == "/":
            raise ValueError("allowlist patterns must be non-empty")
    return patterns


def _matches(path: str, patterns: tuple[str, ...]) -> bool:
    return any(
        path.startswith(pattern) if pattern.endswith("/") else fnmatchcase(path, pattern)
        for pattern in patterns
    )


def is_path_allowed(path: str, allowed: Iterable[str]) -> bool:
    """Return whether ``path`` matches at least one pattern in ``allowed``."""
    if not isinstance(path, str):
        raise TypeError(f"path must be str, not {type(path).__name__}")
    if not path:
        raise ValueError("path must be non-empty")
    return _matches(path, _validate_patterns(allowed))


def check_allowlist(stat: PatchStat, allowed: Iterable[str]) -> tuple[str, ...]:
    """Return the sorted, de-duplicated paths of ``stat`` outside ``allowed``.

    Both sides of a rename or copy must be allowed, since the patch touches
    each of them.  An empty allowlist rejects every touched path.
    """
    if not isinstance(stat, PatchStat):
        raise TypeError(f"stat must be PatchStat, not {type(stat).__name__}")
    patterns = _validate_patterns(allowed)
    touched = {
        path
        for file in stat.files
        for path in (file.old_path, file.new_path)
        if path is not None
    }
    return tuple(sorted(path for path in touched if not _matches(path, patterns)))
