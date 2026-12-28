"""Per-file statistics for unified git diffs (variant d28c-084).

``parse_patch_stat`` reads the output of ``git diff`` / ``git format-patch``
and returns one :class:`FileStat` per changed file with its added and deleted
line counts, its status (added, deleted, modified, renamed or copied) and, for
renames and copies, the source path.  Hunk bodies are validated against the
line counts in their ``@@`` headers, so truncated or padded hunks are rejected
instead of silently miscounted.  Files are always reported sorted by path.

``check_allowlist`` reports which changed paths fall outside a set of allowed
patterns.  A pattern ending in ``/`` allows everything under that directory;
any other pattern is matched with :func:`fnmatch.fnmatchcase` (where ``*``
also matches ``/``).

Only the subset of syntax Git emits is accepted.  C-style quoted paths are
rejected, as are absolute paths and paths containing ``..`` components.  Text
before the first ``diff --git`` header (such as a format-patch email preamble)
and after a ``-- `` signature separator is ignored.  Every malformed input
raises :class:`PatchStatError`.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass, field
from fnmatch import fnmatchcase

__all__ = [
    "FileStat",
    "PatchStat",
    "PatchStatError",
    "check_allowlist",
    "parse_patch_stat",
]

STATUSES = ("added", "copied", "deleted", "modified", "renamed")

_DIFF_GIT_PREFIX = "diff --git "
_DEV_NULL = "/dev/null"
_HUNK_RE = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@(?: .*)?$")
_IGNORED_HEADER_PREFIXES = (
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
    """Line statistics for one file in a diff.

    ``path`` is the new path, or the old path for a deleted file.
    ``old_path`` is set only for renames and copies.
    """

    path: str
    additions: int
    deletions: int
    status: str
    old_path: str | None = None
    binary: bool = False

    def __post_init__(self) -> None:
        _validate_path(self.path)
        if self.old_path is not None:
            _validate_path(self.old_path)
        for name in ("additions", "deletions"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise PatchStatError(f"{name} must be a non-negative integer, got {value!r}")
        if self.status not in STATUSES:
            raise PatchStatError(f"status must be one of {STATUSES}, got {self.status!r}")
        if (self.old_path is not None) != (self.status in ("renamed", "copied")):
            raise PatchStatError("old_path must be set exactly for renamed or copied files")
        if not isinstance(self.binary, bool):
            raise PatchStatError("binary must be a bool")

    @property
    def is_rename(self) -> bool:
        return self.status == "renamed"

    @property
    def changes(self) -> int:
        return self.additions + self.deletions


@dataclass(frozen=True)
class PatchStat:
    """All file statistics of a diff, sorted by path."""

    files: tuple[FileStat, ...] = field(default_factory=tuple)

    @property
    def additions(self) -> int:
        return sum(item.additions for item in self.files)

    @property
    def deletions(self) -> int:
        return sum(item.deletions for item in self.files)

    @property
    def renames(self) -> tuple[tuple[str, str], ...]:
        """``(old_path, new_path)`` pairs for every renamed file."""
        return tuple((item.old_path, item.path) for item in self.files if item.is_rename)

    @property
    def paths(self) -> tuple[str, ...]:
        return tuple(item.path for item in self.files)


@dataclass
class _Section:
    """Mutable accumulator for one ``diff --git`` section."""

    line_number: int
    old_path: str | None
    new_path: str | None
    old_header: str | None = None
    new_header: str | None = None
    rename_from: str | None = None
    rename_to: str | None = None
    copy_from: str | None = None
    copy_to: str | None = None
    new_file: bool = False
    deleted_file: bool = False
    binary: bool = False
    in_hunks: bool = False
    additions: int = 0
    deletions: int = 0


def parse_patch_stat(diff_text: str) -> PatchStat:
    """Parse ``diff_text`` and return per-file statistics sorted by path.

    An empty diff yields an empty :class:`PatchStat`.
    """
    if not isinstance(diff_text, str):
        raise TypeError("diff_text must be a string")

    lines = diff_text.split("\n")
    if lines[-1] == "":
        lines.pop()
    lines = [line[:-1] if line.endswith("\r") else line for line in lines]

    sections: list[_Section] = []
    current: _Section | None = None
    index = 0
    while index < len(lines):
        line = lines[index]
        number = index + 1
        index += 1

        if line.startswith(_DIFF_GIT_PREFIX):
            old_path, new_path = _split_diff_git(line[len(_DIFF_GIT_PREFIX) :], number)
            current = _Section(number, old_path, new_path)
            sections.append(current)
            continue
        if current is None:
            if line.startswith("@@"):
                raise PatchStatError(f"line {number}: hunk header before any 'diff --git' header")
            continue
        if current.binary:
            # Skip "GIT binary patch" payloads until the next file.
            continue

        match = _HUNK_RE.match(line)
        if match:
            if current.old_header is None or current.new_header is None:
                raise PatchStatError(f"line {number}: hunk header without '---'/'+++' file headers")
            current.in_hunks = True
            old_count = 1 if match.group(2) is None else int(match.group(2))
            new_count = 1 if match.group(4) is None else int(match.group(4))
            index = _consume_hunk(lines, index, old_count, new_count, current)
            continue
        if line.startswith("\\"):
            # "\ No newline at end of file" directly after a hunk.
            if not current.in_hunks:
                raise PatchStatError(f"line {number}: unexpected '{line}'")
            continue
        if line == "-- " and current.in_hunks:
            # format-patch signature separator: the rest is not diff content.
            break
        if current.in_hunks:
            raise PatchStatError(f"line {number}: unexpected line after hunk: {line!r}")
        _apply_header(current, line, number)

    stats = [_finish(section) for section in sections]
    stats.sort(key=lambda item: item.path)
    for previous, item in zip(stats, stats[1:]):
        if previous.path == item.path:
            raise PatchStatError(f"duplicate file in diff: {item.path!r}")
    return PatchStat(tuple(stats))


def check_allowlist(stat: PatchStat, allowed: Iterable[str]) -> tuple[str, ...]:
    """Return the sorted, de-duplicated paths of ``stat`` not matched by ``allowed``.

    Both sides of a rename must be allowed, since the old path is removed.
    Only the destination of a copy is checked.  An empty allowlist allows
    nothing.
    """
    if not isinstance(stat, PatchStat):
        raise TypeError("stat must be a PatchStat")
    if isinstance(allowed, (str, bytes)):
        raise TypeError("allowed must be an iterable of patterns, not a single string")
    patterns = tuple(allowed)
    for pattern in patterns:
        if not isinstance(pattern, str):
            raise TypeError(f"allowlist patterns must be strings, got {pattern!r}")
        if not pattern.strip() or pattern != pattern.strip():
            raise PatchStatError(f"invalid allowlist pattern: {pattern!r}")
        if pattern.startswith("/"):
            raise PatchStatError(f"allowlist pattern must be repository-relative: {pattern!r}")

    touched: set[str] = set()
    for item in stat.files:
        touched.add(item.path)
        if item.is_rename:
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


def _consume_hunk(lines: list[str], index: int, old_count: int, new_count: int, section: _Section) -> int:
    """Count one hunk body starting at ``index``; return the index after it."""
    old_left, new_left = old_count, new_count
    while old_left or new_left:
        if index >= len(lines):
            raise PatchStatError(f"line {index}: truncated hunk (missing {old_left} old / {new_left} new lines)")
        line = lines[index]
        number = index + 1
        index += 1
        tag = line[:1]
        if tag in (" ", ""):
            # Git writes blank context lines as " "; editors often strip it.
            old_left -= 1
            new_left -= 1
        elif tag == "-":
            old_left -= 1
            section.deletions += 1
        elif tag == "+":
            new_left -= 1
            section.additions += 1
        elif tag == "\\":
            continue
        else:
            raise PatchStatError(f"line {number}: invalid hunk line {line!r}")
        if old_left < 0 or new_left < 0:
            raise PatchStatError(f"line {number}: hunk has more lines than its header declares")
    return index


def _apply_header(section: _Section, line: str, number: int) -> None:
    if line.startswith("--- "):
        section.old_header = _header_path(line[4:], "a/", number)
    elif line.startswith("+++ "):
        section.new_header = _header_path(line[4:], "b/", number)
    elif line.startswith("rename from "):
        section.rename_from = _checked(line[len("rename from ") :], number)
    elif line.startswith("rename to "):
        section.rename_to = _checked(line[len("rename to ") :], number)
    elif line.startswith("copy from "):
        section.copy_from = _checked(line[len("copy from ") :], number)
    elif line.startswith("copy to "):
        section.copy_to = _checked(line[len("copy to ") :], number)
    elif line.startswith("new file mode "):
        section.new_file = True
    elif line.startswith("deleted file mode "):
        section.deleted_file = True
    elif line.startswith("Binary files ") or line == "GIT binary patch":
        section.binary = True
    elif not line.startswith(_IGNORED_HEADER_PREFIXES):
        raise PatchStatError(f"line {number}: unrecognised diff header {line!r}")


def _finish(section: _Section) -> FileStat:
    where = f"diff at line {section.line_number}"
    if section.new_file and section.deleted_file:
        raise PatchStatError(f"{where}: file is marked both new and deleted")
    if (section.rename_from is None) != (section.rename_to is None):
        raise PatchStatError(f"{where}: incomplete rename metadata")
    if (section.copy_from is None) != (section.copy_to is None):
        raise PatchStatError(f"{where}: incomplete copy metadata")
    if section.rename_from is not None and section.copy_from is not None:
        raise PatchStatError(f"{where}: file is marked both renamed and copied")

    old_path = section.rename_from or section.copy_from or section.old_path
    new_path = section.rename_to or section.copy_to or section.new_path
    if section.old_header not in (None, _DEV_NULL):
        old_path = section.old_header
    if section.new_header not in (None, _DEV_NULL):
        new_path = section.new_header
    added = section.new_file or section.old_header == _DEV_NULL
    deleted = section.deleted_file or section.new_header == _DEV_NULL
    if added and deleted:
        raise PatchStatError(f"{where}: file is both added and deleted")
    if old_path is None or new_path is None:
        raise PatchStatError(f"{where}: cannot determine file paths")
    if added and section.deletions:
        raise PatchStatError(f"{where}: new file has deleted lines")
    if deleted and section.additions:
        raise PatchStatError(f"{where}: deleted file has added lines")

    if added:
        status, path, source = "added", new_path, None
    elif deleted:
        status, path, source = "deleted", old_path, None
    elif section.copy_from is not None:
        status, path, source = "copied", new_path, old_path
    elif section.rename_from is not None or old_path != new_path:
        status, path, source = "renamed", new_path, old_path
    else:
        status, path, source = "modified", new_path, None
    return FileStat(
        path=path,
        additions=section.additions,
        deletions=section.deletions,
        status=status,
        old_path=source,
        binary=section.binary,
    )


def _split_diff_git(rest: str, number: int) -> tuple[str | None, str | None]:
    """Split ``a/<old> b/<new>``; paths may be refined by later headers."""
    if rest.startswith('"'):
        raise PatchStatError(f"line {number}: quoted paths are not supported")
    if not rest.startswith("a/"):
        raise PatchStatError(f"line {number}: malformed 'diff --git' header")
    # Unchanged paths are unambiguous even when they contain " b/".
    half = (len(rest) - 1) // 2
    if len(rest) % 2 == 1 and rest[half:half + 3] == " b/" and rest[2:half] == rest[half + 3 :]:
        path = _checked(rest[2:half], number)
        return path, path
    old, sep, new = rest[2:].partition(" b/")
    if not sep:
        raise PatchStatError(f"line {number}: malformed 'diff --git' header")
    return _checked(old, number), _checked(new, number)


def _header_path(raw: str, prefix: str, number: int) -> str:
    if raw == _DEV_NULL:
        return raw
    if raw.startswith('"'):
        raise PatchStatError(f"line {number}: quoted paths are not supported")
    if not raw.startswith(prefix):
        raise PatchStatError(f"line {number}: expected path starting with {prefix!r}, got {raw!r}")
    return _checked(raw[len(prefix) :], number)


def _checked(path: str, number: int) -> str:
    try:
        _validate_path(path)
    except PatchStatError as exc:
        raise PatchStatError(f"line {number}: {exc}") from None
    return path


def _validate_path(path: object) -> None:
    if not isinstance(path, str) or not path:
        raise PatchStatError(f"path must be a non-empty string, got {path!r}")
    if path.startswith('"'):
        raise PatchStatError(f"quoted paths are not supported: {path!r}")
    if "\0" in path or path.startswith("/") or path.endswith("/"):
        raise PatchStatError(f"invalid path: {path!r}")
    if any(part in ("", ".", "..") for part in path.split("/")):
        raise PatchStatError(f"path must be a normalised relative path: {path!r}")
