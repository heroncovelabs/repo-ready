"""Per-file statistics for unified Git patches (variant d28c-094).

``parse_patch`` reads the text produced by ``git diff`` / ``git show`` and
returns one :class:`FileStat` per file with added/deleted line counts and
rename metadata.  ``check_allowlist`` reports paths touched outside a set of
allowlist patterns, and ``compute_patch_stat`` combines both steps.

Parsing is strict: text outside a ``diff --git`` section, unknown header
lines, malformed hunk headers, hunks whose bodies disagree with their declared
line counts, unsafe paths, and inconsistent rename metadata all raise
:class:`PatchStatError` naming the offending line number.  Error messages never
echo patch content.  Results are sorted by path for deterministic output.
"""

from __future__ import annotations

import fnmatch
import re
from collections.abc import Iterable
from dataclasses import dataclass

__all__ = [
    "FileStat",
    "PatchStat",
    "PatchStatError",
    "check_allowlist",
    "compute_patch_stat",
    "is_path_allowed",
    "parse_patch",
]

_DIFF_GIT = "diff --git "
_DEV_NULL = "/dev/null"
_HUNK_RE = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@(?: .*)?$")
_SIMILARITY_RE = re.compile(r"^similarity index (\d{1,3})%$")
_UNSAFE_PATH = "path must be a non-empty relative path without '.' or '..' parts"
_IGNORED_HEADERS = ("index ", "old mode ", "new mode ", "dissimilarity index ")
_PATH_HEADERS = {
    "rename from ": "rename_from",
    "rename to ": "rename_to",
    "copy from ": "copy_from",
    "copy to ": "copy_to",
}


class PatchStatError(ValueError):
    """Raised when patch text or an allowlist is malformed."""


@dataclass(frozen=True)
class FileStat:
    """Line statistics for one file in a patch.

    ``status`` is one of ``"added"``, ``"deleted"``, ``"modified"``,
    ``"renamed"`` or ``"copied"``.  ``old_path`` is ``None`` for added files
    and ``new_path`` is ``None`` for deleted files.
    """

    old_path: str | None
    new_path: str | None
    status: str
    additions: int = 0
    deletions: int = 0
    similarity: int | None = None
    binary: bool = False

    @property
    def path(self) -> str:
        """The file's current path: the new side, or the old side if deleted."""
        path = self.new_path if self.new_path is not None else self.old_path
        assert path is not None
        return path

    @property
    def is_rename(self) -> bool:
        return self.status == "renamed"

    @property
    def touched_paths(self) -> tuple[str, ...]:
        """Sorted distinct paths this change reads from or writes to."""
        return tuple(sorted({p for p in (self.old_path, self.new_path) if p is not None}))


@dataclass(frozen=True)
class PatchStat:
    """Aggregate result of :func:`compute_patch_stat`."""

    files: tuple[FileStat, ...]
    disallowed_paths: tuple[str, ...] = ()

    @property
    def total_additions(self) -> int:
        return sum(item.additions for item in self.files)

    @property
    def total_deletions(self) -> int:
        return sum(item.deletions for item in self.files)

    @property
    def renames(self) -> tuple[FileStat, ...]:
        return tuple(item for item in self.files if item.is_rename)

    @property
    def allowed(self) -> bool:
        return not self.disallowed_paths


@dataclass
class _Section:
    """Mutable parse state for one ``diff --git`` section."""

    line_no: int
    header_old: str
    header_new: str
    minus: str | None = None
    plus: str | None = None
    rename_from: str | None = None
    rename_to: str | None = None
    copy_from: str | None = None
    copy_to: str | None = None
    similarity: int | None = None
    new_file: bool = False
    deleted_file: bool = False
    binary: bool = False
    additions: int = 0
    deletions: int = 0
    hunks: int = 0


def parse_patch(text: str) -> tuple[FileStat, ...]:
    """Parse unified Git diff ``text`` into per-file statistics sorted by path.

    Empty or whitespace-only text yields an empty tuple.
    """
    if not isinstance(text, str):
        raise TypeError("patch text must be a string")

    sections: list[_Section] = []
    current: _Section | None = None
    old_left = new_left = 0
    lines = text.splitlines()
    for line_no, line in enumerate(lines, start=1):
        if old_left or new_left:
            assert current is not None
            kind = line[:1]
            if kind == "+":
                current.additions += 1
                new_left -= 1
            elif kind == "-":
                current.deletions += 1
                old_left -= 1
            elif kind == " ":
                old_left -= 1
                new_left -= 1
            elif kind != "\\":
                raise _error(line_no, "hunk ended before its declared line counts")
            if old_left < 0 or new_left < 0:
                raise _error(line_no, "hunk body exceeds its declared line counts")
            continue

        if line.startswith(_DIFF_GIT):
            old, new = _parse_diff_git(line[len(_DIFF_GIT) :], line_no)
            current = _Section(line_no, old, new)
            sections.append(current)
            continue
        if current is None:
            if line.strip():
                raise _error(line_no, "expected a 'diff --git' header")
            continue

        match = _HUNK_RE.match(line)
        if match is not None:
            if current.plus is None:
                raise _error(line_no, "hunk appears before '---'/'+++' headers")
            old_left = int(match.group(2) or 1)
            new_left = int(match.group(4) or 1)
            if old_left == 0 and new_left == 0:
                raise _error(line_no, "hunk declares no lines")
            current.hunks += 1
            continue
        if current.hunks:
            if line.startswith("\\"):
                continue  # "\ No newline at end of file" after a hunk's last line
            raise _error(line_no, "unexpected line after hunk")
        _apply_header(current, line, line_no)

    if old_left or new_left:
        raise _error(len(lines), "patch ends inside a hunk")

    stats = [_finish(section) for section in sections]
    seen: set[str] = set()
    for section, stat in zip(sections, stats):
        if stat.path in seen:
            raise _error(section.line_no, "duplicate entry for the same file")
        seen.add(stat.path)
    return tuple(sorted(stats, key=lambda item: (item.path, item.old_path or "")))


def is_path_allowed(path: str, allowlist: Iterable[str]) -> bool:
    """Return whether repo-relative ``path`` matches any allowlist pattern.

    Patterns are :func:`fnmatch.fnmatchcase` globs (``*`` also matches ``/``);
    a pattern ending in ``/`` allows everything beneath that directory.
    """
    if not isinstance(path, str):
        raise TypeError("path must be a string")
    if not _is_safe_path(path):
        raise PatchStatError(_UNSAFE_PATH)
    return _matches(path, _validate_allowlist(allowlist))


def check_allowlist(files: Iterable[FileStat], allowlist: Iterable[str]) -> tuple[str, ...]:
    """Return sorted paths touched by ``files`` that the allowlist rejects.

    Both sides of a rename or copy are checked.  An empty allowlist rejects
    every touched path.
    """
    patterns = _validate_allowlist(allowlist)
    disallowed: set[str] = set()
    for item in files:
        if not isinstance(item, FileStat):
            raise TypeError("files must contain FileStat instances")
        disallowed.update(p for p in item.touched_paths if not _matches(p, patterns))
    return tuple(sorted(disallowed))


def compute_patch_stat(text: str, allowlist: Iterable[str] | None = None) -> PatchStat:
    """Parse ``text`` and, when ``allowlist`` is given, check touched paths."""
    files = parse_patch(text)
    disallowed = check_allowlist(files, allowlist) if allowlist is not None else ()
    return PatchStat(files, disallowed)


def _error(line_no: int, reason: str) -> PatchStatError:
    return PatchStatError(f"line {line_no}: {reason}")


def _validate_allowlist(allowlist: Iterable[str]) -> tuple[str, ...]:
    if isinstance(allowlist, str):
        raise TypeError("allowlist must be an iterable of patterns, not a string")
    patterns = tuple(allowlist)
    for pattern in patterns:
        if not isinstance(pattern, str):
            raise TypeError("allowlist patterns must be strings")
        if not pattern.strip() or pattern.startswith("/"):
            raise PatchStatError("allowlist patterns must be non-empty relative patterns")
    return patterns


def _matches(path: str, patterns: tuple[str, ...]) -> bool:
    return any(
        path.startswith(pattern) if pattern.endswith("/") else fnmatch.fnmatchcase(path, pattern)
        for pattern in patterns
    )


def _is_safe_path(path: str) -> bool:
    """Return whether ``path`` is a normalized repo-relative POSIX path."""
    return bool(path) and all(part not in ("", ".", "..") for part in path.split("/"))


def _clean_path(path: str, line_no: int) -> str:
    if not _is_safe_path(path):
        raise _error(line_no, _UNSAFE_PATH)
    return path


def _parse_diff_git(rest: str, line_no: int) -> tuple[str, str]:
    """Split the text after ``diff --git`` into its old and new paths."""
    if rest.startswith('"'):
        raise _error(line_no, "quoted paths are not supported")
    if not rest.startswith("a/"):
        raise _error(line_no, "'diff --git' header must start with 'a/'")
    candidates = [
        (rest[2 : match.start()], rest[match.end() :]) for match in re.finditer(" b/", rest)
    ]
    symmetric = [pair for pair in candidates if pair[0] == pair[1]]
    if symmetric:
        old, new = symmetric[0]
    elif len(candidates) == 1:
        old, new = candidates[0]
    else:
        raise _error(line_no, "cannot split 'diff --git' header into two paths")
    return _clean_path(old, line_no), _clean_path(new, line_no)


def _parse_side(raw: str, prefix: str, line_no: int) -> str:
    """Parse the path of a ``---``/``+++`` header (``/dev/null`` is kept as-is)."""
    token = raw.split("\t", 1)[0]
    if token == _DEV_NULL:
        return _DEV_NULL
    if token.startswith('"'):
        raise _error(line_no, "quoted paths are not supported")
    if not token.startswith(prefix):
        raise _error(line_no, f"file header path must start with '{prefix}'")
    return _clean_path(token[len(prefix) :], line_no)


def _set_once(section: _Section, field: str, value: object, line_no: int) -> None:
    existing = getattr(section, field)
    if existing is not None and existing is not False:
        raise _error(line_no, "duplicate header line")
    setattr(section, field, value)


def _apply_header(section: _Section, line: str, line_no: int) -> None:
    """Record one extended-header or ``---``/``+++`` line on ``section``."""
    if line.startswith("--- "):
        _set_once(section, "minus", _parse_side(line[4:], "a/", line_no), line_no)
        return
    if line.startswith("+++ "):
        if section.minus is None:
            raise _error(line_no, "'+++' header without preceding '---'")
        _set_once(section, "plus", _parse_side(line[4:], "b/", line_no), line_no)
        return
    for prefix, field in _PATH_HEADERS.items():
        if line.startswith(prefix):
            _set_once(section, field, _clean_path(line[len(prefix) :], line_no), line_no)
            return
    if line.startswith("similarity index "):
        match = _SIMILARITY_RE.match(line)
        if match is None or int(match.group(1)) > 100:
            raise _error(line_no, "similarity index must be a percentage from 0 to 100")
        _set_once(section, "similarity", int(match.group(1)), line_no)
    elif line.startswith("new file mode "):
        _set_once(section, "new_file", True, line_no)
    elif line.startswith("deleted file mode "):
        _set_once(section, "deleted_file", True, line_no)
    elif line.startswith("Binary files ") and line.endswith(" differ"):
        _set_once(section, "binary", True, line_no)
    elif line == "GIT binary patch":
        raise _error(line_no, "binary patch data is not supported")
    elif not line.startswith(_IGNORED_HEADERS):
        raise _error(line_no, "unrecognised header line")


def _finish(section: _Section) -> FileStat:
    """Validate a completed section and convert it to a :class:`FileStat`."""
    line_no = section.line_no
    old, new = section.header_old, section.header_new
    if section.minus is not None and section.plus is None:
        raise _error(line_no, "'---' header without matching '+++'")
    if section.minus not in (None, _DEV_NULL, old) or section.plus not in (None, _DEV_NULL, new):
        raise _error(line_no, "file headers disagree with 'diff --git' paths")
    if (section.rename_from is None) != (section.rename_to is None):
        raise _error(line_no, "incomplete rename metadata")
    if (section.copy_from is None) != (section.copy_to is None):
        raise _error(line_no, "incomplete copy metadata")
    renamed = section.rename_from is not None
    copied = section.copy_from is not None
    if renamed and copied:
        raise _error(line_no, "file cannot be both renamed and copied")
    if renamed or copied:
        source = section.rename_from if renamed else section.copy_from
        target = section.rename_to if renamed else section.copy_to
        if (source, target) != (old, new):
            raise _error(line_no, "rename/copy metadata disagrees with 'diff --git' paths")

    added = section.new_file or section.minus == _DEV_NULL
    deleted = section.deleted_file or section.plus == _DEV_NULL
    if added and deleted:
        raise _error(line_no, "file cannot be both added and deleted")
    if (added and section.minus not in (None, _DEV_NULL)) or (
        deleted and section.plus not in (None, _DEV_NULL)
    ):
        raise _error(line_no, "file headers disagree with new/deleted file mode")
    if (added or deleted) and (renamed or copied or old != new):
        raise _error(line_no, "added or deleted file cannot change its path")
    if section.similarity is not None and not (renamed or copied):
        raise _error(line_no, "similarity index without rename or copy metadata")

    if added:
        status, old_path, new_path = "added", None, new
    elif deleted:
        status, old_path, new_path = "deleted", old, None
    elif renamed:
        status, old_path, new_path = "renamed", old, new
    elif copied:
        status, old_path, new_path = "copied", old, new
    elif old != new:
        raise _error(line_no, "paths differ without rename or copy metadata")
    else:
        status, old_path, new_path = "modified", old, new
    return FileStat(
        old_path=old_path,
        new_path=new_path,
        status=status,
        additions=section.additions,
        deletions=section.deletions,
        similarity=section.similarity,
        binary=section.binary,
    )
