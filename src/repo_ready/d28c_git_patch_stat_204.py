"""Per-file statistics for unified git diffs (variant d28c-204).

``parse_patch`` reads the output of ``git diff`` / ``git show --format=`` and
returns a :class:`PatchStat` with one :class:`FileStat` per file, sorted by
path.  Each entry records added and deleted line counts, the change status
(added, deleted, modified, renamed or copied) and, for renames and copies, the
source path.  ``check_allowlist`` then reports which touched paths fall outside
a set of allowed patterns.

Parsing is strict: hunk line counts must match their ``@@`` headers, unknown
header lines are rejected, and paths must be repository-relative.  Quoted
(C-escaped) paths and ``GIT binary patch`` payloads are not supported and raise
:class:`GitPatchStatError`.  Blank lines outside hunks are ignored.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass
from fnmatch import fnmatchcase
from typing import Literal

__all__ = [
    "AllowlistReport",
    "FileStat",
    "GitPatchStatError",
    "PatchStat",
    "Status",
    "check_allowlist",
    "parse_patch",
]

Status = Literal["added", "deleted", "modified", "renamed", "copied"]

_STATUSES = ("added", "deleted", "modified", "renamed", "copied")
_DIFF_GIT = "diff --git "
_DEV_NULL = "/dev/null"
_HUNK_RE = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@(?: .*)?$")
_SIMILARITY_RE = re.compile(r"^similarity index (\d+)%$")
_IGNORED_HEADERS = ("index ", "old mode ", "new mode ", "dissimilarity index ")


class GitPatchStatError(ValueError):
    """Raised when a patch or allowlist pattern is malformed."""


@dataclass(frozen=True)
class FileStat:
    """Line counts and status for one file in a patch."""

    path: str
    status: Status
    additions: int = 0
    deletions: int = 0
    old_path: str | None = None
    similarity: int | None = None
    binary: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.path, str) or not self.path:
            raise GitPatchStatError("path must be a non-empty string")
        if self.status not in _STATUSES:
            raise GitPatchStatError(f"unknown status: {self.status!r}")
        for name in ("additions", "deletions"):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool) or value < 0:
                raise GitPatchStatError(f"{name} must be a non-negative integer")
        if (self.old_path is not None) != (self.status in ("renamed", "copied")):
            raise GitPatchStatError("old_path is required for, and only for, renames and copies")
        if self.similarity is not None and not 0 <= self.similarity <= 100:
            raise GitPatchStatError("similarity must be between 0 and 100")

    @property
    def is_rename(self) -> bool:
        return self.status == "renamed"


@dataclass(frozen=True)
class PatchStat:
    """All file statistics of a patch, sorted by path."""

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

    @property
    def paths(self) -> tuple[str, ...]:
        """Every path touched by the patch, including rename/copy sources."""
        touched = {item.path for item in self.files}
        touched.update(item.old_path for item in self.files if item.old_path is not None)
        return tuple(sorted(touched))


@dataclass(frozen=True)
class AllowlistReport:
    """Touched paths split into allowed ones and violations, both sorted."""

    allowed: tuple[str, ...]
    violations: tuple[str, ...]

    @property
    def ok(self) -> bool:
        return not self.violations


@dataclass
class _Section:
    """Raw metadata collected for one ``diff --git`` block."""

    lineno: int
    header_old: str | None
    header_new: str | None
    minus: str | None = None
    plus: str | None = None
    rename_from: str | None = None
    rename_to: str | None = None
    copy_from: str | None = None
    copy_to: str | None = None
    similarity: int | None = None
    created: bool = False
    deleted: bool = False
    binary: bool = False
    hunks: int = 0
    additions: int = 0
    deletions: int = 0


def parse_patch(text: str) -> PatchStat:
    """Parse unified git diff ``text`` into per-file statistics."""
    if not isinstance(text, str):
        raise TypeError("text must be a string")

    lines = [line.removesuffix("\r") for line in text.split("\n")]
    if lines[-1] == "":
        lines.pop()

    sections: list[_Section] = []
    index = 0
    while index < len(lines):
        line = lines[index]
        lineno = index + 1
        if line.startswith(_DIFF_GIT):
            old, new = _split_git_header(line[len(_DIFF_GIT) :], lineno)
            sections.append(_Section(lineno, old, new))
            index += 1
        elif not line.strip():
            index += 1
        elif not sections:
            raise GitPatchStatError(f"line {lineno}: expected a 'diff --git' header")
        elif match := _HUNK_RE.match(line):
            index = _consume_hunk(sections[-1], lines, index, match)
        else:
            _apply_header(sections[-1], line, lineno)
            index += 1

    files = sorted((_finalize(section) for section in sections), key=lambda item: item.path)
    for previous, current in zip(files, files[1:]):
        if previous.path == current.path:
            raise GitPatchStatError(f"duplicate file in patch: {current.path}")
    return PatchStat(tuple(files))


def check_allowlist(stat: PatchStat, patterns: Iterable[str]) -> AllowlistReport:
    """Split every path touched by ``stat`` into allowed paths and violations.

    A pattern ending in ``/`` allows everything below that directory; any other
    pattern is matched against the whole path with :func:`fnmatch.fnmatchcase`
    (where ``*`` also matches ``/``).  Rename and copy sources are checked too.
    """
    if not isinstance(stat, PatchStat):
        raise TypeError("stat must be a PatchStat")
    if isinstance(patterns, str) or not isinstance(patterns, Iterable):
        raise TypeError("patterns must be an iterable of strings")
    checked = tuple(_validate_pattern(pattern) for pattern in patterns)

    allowed: list[str] = []
    violations: list[str] = []
    for path in stat.paths:
        if any(_matches(path, pattern) for pattern in checked):
            allowed.append(path)
        else:
            violations.append(path)
    return AllowlistReport(tuple(allowed), tuple(violations))


def _split_git_header(rest: str, lineno: int) -> tuple[str | None, str | None]:
    if rest.startswith('"'):
        raise GitPatchStatError(f"line {lineno}: quoted paths are not supported")
    if not rest.startswith("a/"):
        raise GitPatchStatError(f"line {lineno}: malformed 'diff --git' header")
    splits = [match.start() for match in re.finditer(" b/", rest)]
    if not splits:
        raise GitPatchStatError(f"line {lineno}: malformed 'diff --git' header")
    candidates = [(rest[2:at], rest[at + 3 :]) for at in splits]
    if len(candidates) > 1:
        candidates = [pair for pair in candidates if pair[0] == pair[1]]
        if len(candidates) != 1:
            # Ambiguous; rename or ---/+++ lines must supply the paths.
            return None, None
    old, new = candidates[0]
    return _validate_path(old, lineno), _validate_path(new, lineno)


def _consume_hunk(section: _Section, lines: list[str], index: int, match: re.Match[str]) -> int:
    lineno = index + 1
    if section.minus is None or section.plus is None:
        raise GitPatchStatError(f"line {lineno}: hunk before '---'/'+++' file headers")
    old_left = 1 if match.group(2) is None else int(match.group(2))
    new_left = 1 if match.group(4) is None else int(match.group(4))
    section.hunks += 1
    index += 1

    while index < len(lines) and (old_left or new_left or lines[index].startswith("\\")):
        line = lines[index]
        if line.startswith("\\"):
            pass  # "\ No newline at end of file"
        elif line == "" or line.startswith(" "):
            old_left -= 1
            new_left -= 1
        elif line.startswith("-"):
            old_left -= 1
            section.deletions += 1
        elif line.startswith("+"):
            new_left -= 1
            section.additions += 1
        else:
            break
        if old_left < 0 or new_left < 0:
            raise GitPatchStatError(f"line {index + 1}: hunk has more lines than its header declares")
        index += 1

    if old_left or new_left:
        raise GitPatchStatError(f"line {lineno}: hunk is shorter than its header declares")
    return index


def _apply_header(section: _Section, line: str, lineno: int) -> None:
    if section.hunks:
        raise GitPatchStatError(f"line {lineno}: unexpected line after hunk: {line!r}")
    if line.startswith("--- "):
        if section.minus is not None:
            raise GitPatchStatError(f"line {lineno}: duplicate '---' header")
        section.minus = _parse_side(line[4:], "a/", lineno)
    elif line.startswith("+++ "):
        if section.minus is None or section.plus is not None:
            raise GitPatchStatError(f"line {lineno}: '+++' header must follow a single '---' header")
        section.plus = _parse_side(line[4:], "b/", lineno)
    elif line.startswith("rename from "):
        section.rename_from = _validate_path(line[len("rename from ") :], lineno)
    elif line.startswith("rename to "):
        section.rename_to = _validate_path(line[len("rename to ") :], lineno)
    elif line.startswith("copy from "):
        section.copy_from = _validate_path(line[len("copy from ") :], lineno)
    elif line.startswith("copy to "):
        section.copy_to = _validate_path(line[len("copy to ") :], lineno)
    elif line.startswith("similarity index "):
        match = _SIMILARITY_RE.match(line)
        if match is None or int(match.group(1)) > 100:
            raise GitPatchStatError(f"line {lineno}: malformed similarity index")
        section.similarity = int(match.group(1))
    elif line.startswith("new file mode "):
        section.created = True
    elif line.startswith("deleted file mode "):
        section.deleted = True
    elif line.startswith("Binary files ") and line.endswith(" differ"):
        section.binary = True
    elif line == "GIT binary patch":
        raise GitPatchStatError(f"line {lineno}: 'GIT binary patch' payloads are not supported")
    elif not line.startswith(_IGNORED_HEADERS):
        raise GitPatchStatError(f"line {lineno}: unrecognised diff header: {line!r}")


def _parse_side(raw: str, prefix: str, lineno: int) -> str:
    raw = raw.split("\t", 1)[0]
    if raw == _DEV_NULL:
        return raw
    if raw.startswith('"'):
        raise GitPatchStatError(f"line {lineno}: quoted paths are not supported")
    if not raw.startswith(prefix):
        raise GitPatchStatError(f"line {lineno}: expected path starting with {prefix!r}")
    return _validate_path(raw[len(prefix) :], lineno)


def _validate_path(path: str, lineno: int) -> str:
    if not path or path.startswith("/") or "\0" in path:
        raise GitPatchStatError(f"line {lineno}: invalid path {path!r}")
    if any(part in ("", ".", "..") for part in path.split("/")):
        raise GitPatchStatError(f"line {lineno}: path must be repository-relative: {path!r}")
    return path


def _finalize(section: _Section) -> FileStat:
    where = f"diff starting at line {section.lineno}"
    created = section.created or section.minus == _DEV_NULL
    deleted = section.deleted or section.plus == _DEV_NULL
    if created and deleted:
        raise GitPatchStatError(f"{where}: file cannot be both added and deleted")
    if (section.minus is None) != (section.plus is None):
        raise GitPatchStatError(f"{where}: '---' header without '+++' header")
    if (section.rename_from is None) != (section.rename_to is None):
        raise GitPatchStatError(f"{where}: incomplete rename headers")
    if (section.copy_from is None) != (section.copy_to is None):
        raise GitPatchStatError(f"{where}: incomplete copy headers")
    if section.rename_from is not None and section.copy_from is not None:
        raise GitPatchStatError(f"{where}: file cannot be both renamed and copied")

    source = section.rename_from or section.copy_from
    target = section.rename_to or section.copy_to
    for header, side in ((source, section.minus), (target, section.plus)):
        if header is not None and side is not None and header != side:
            raise GitPatchStatError(f"{where}: rename/copy headers disagree with file headers")

    old = _first_path(section.minus, source, section.header_old)
    new = _first_path(section.plus, target, section.header_new)
    if old is None or new is None:
        raise GitPatchStatError(f"{where}: cannot determine file path")

    old_path: str | None = None
    status: Status
    if created:
        status, path = "added", new
    elif deleted:
        status, path = "deleted", old
    elif section.copy_from is not None:
        status, path, old_path = "copied", new, old
    elif old != new:
        status, path, old_path = "renamed", new, old
    else:
        status, path = "modified", new

    return FileStat(
        path=path,
        status=status,
        additions=section.additions,
        deletions=section.deletions,
        old_path=old_path,
        similarity=section.similarity,
        binary=section.binary,
    )


def _first_path(*candidates: str | None) -> str | None:
    return next((item for item in candidates if item is not None and item != _DEV_NULL), None)


def _validate_pattern(pattern: object) -> str:
    if not isinstance(pattern, str):
        raise TypeError("allowlist patterns must be strings")
    if not pattern.strip() or pattern != pattern.strip():
        raise GitPatchStatError(f"invalid allowlist pattern: {pattern!r}")
    if pattern.startswith("/") or ".." in pattern.split("/"):
        raise GitPatchStatError(f"allowlist pattern must be repository-relative: {pattern!r}")
    return pattern


def _matches(path: str, pattern: str) -> bool:
    if pattern.endswith("/"):
        return path.startswith(pattern)
    return fnmatchcase(path, pattern)
