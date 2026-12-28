"""Per-file statistics for unified git diffs (variant d28c-174).

``parse_patch_stat`` strictly parses the output of ``git diff`` (without
``--binary``, ``-C`` or combined-diff options) and reports, for every file
section, the number of added and deleted lines, whether the file was added,
deleted, renamed or modified, and whether git reported it as binary.

Hunk bodies are validated against their ``@@ -a,b +c,d @@`` line counts, so a
truncated or malformed patch raises :class:`PatchStatError` instead of
producing silently wrong numbers.  Results are sorted by path.

``find_disallowed_paths`` checks the touched paths against an allowlist of
``fnmatch`` patterns; a pattern ending in ``/`` allows a whole directory.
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

_DIFF_GIT = "diff --git "
_DEV_NULL = "/dev/null"
_HUNK_RE = re.compile(
    r"@@ -(?P<old_start>\d+)(?:,(?P<old_count>\d+))? "
    r"\+(?P<new_start>\d+)(?:,(?P<new_count>\d+))? @@(?: .*)?"
)
# Extended header lines that carry no information needed for the stat.
_IGNORED_METADATA = (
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
    """Statistics for one file section of a diff.

    ``old_path`` is set only for renames; ``path`` is always the new path,
    except for deletions where it is the removed path.
    """

    path: str
    additions: int
    deletions: int
    status: str
    old_path: str | None = None
    binary: bool = False

    @property
    def is_rename(self) -> bool:
        return self.status == "renamed"

    @property
    def paths(self) -> tuple[str, ...]:
        """Every path this entry touches, old path first for renames."""
        return (self.path,) if self.old_path is None else (self.old_path, self.path)


@dataclass(frozen=True)
class PatchStat:
    """Statistics for a whole diff, files sorted by path."""

    files: tuple[FileStat, ...]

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
    """Mutable state collected while reading one ``diff --git`` section."""

    lineno: int
    header_old: str
    header_new: str
    minus: str | None = None
    plus: str | None = None
    rename_from: str | None = None
    rename_to: str | None = None
    new_file: bool = False
    deleted_file: bool = False
    binary: bool = False
    additions: int = 0
    deletions: int = 0


def parse_patch_stat(diff_text: str) -> PatchStat:
    """Parse ``diff_text`` into per-file statistics.

    Empty or whitespace-only input yields an empty :class:`PatchStat`.
    Raises :class:`TypeError` for non-string input and
    :class:`PatchStatError` for malformed diffs or duplicate file sections.
    """
    if not isinstance(diff_text, str):
        raise TypeError("diff_text must be a string")
    if not diff_text.strip():
        return PatchStat(())

    lines = diff_text.splitlines()
    files: list[FileStat] = []
    index = 0
    while index < len(lines):
        if not lines[index].startswith(_DIFF_GIT):
            raise PatchStatError(f"line {index + 1}: expected 'diff --git' header")
        stat, index = _parse_section(lines, index)
        files.append(stat)

    seen: set[str] = set()
    for stat in files:
        for path in stat.paths:
            if path in seen:
                raise PatchStatError(f"path {path!r} appears in more than one file section")
            seen.add(path)
    return PatchStat(tuple(sorted(files, key=lambda item: item.path)))


def find_disallowed_paths(stat: PatchStat, allowlist: Iterable[str]) -> tuple[str, ...]:
    """Return sorted paths touched by ``stat`` that match no allowlist pattern.

    Patterns use :func:`fnmatch.fnmatchcase` (``*`` also matches ``/``); a
    pattern ending in ``/`` allows everything below that directory.  Both
    sides of a rename must be allowed.
    """
    if not isinstance(stat, PatchStat):
        raise TypeError("stat must be a PatchStat")
    if isinstance(allowlist, str):
        raise TypeError("allowlist must be an iterable of patterns, not a string")
    patterns = tuple(allowlist)
    for pattern in patterns:
        if not isinstance(pattern, str) or not pattern.strip():
            raise PatchStatError("allowlist patterns must be non-empty strings")

    touched = {path for item in stat.files for path in item.paths}
    return tuple(sorted(path for path in touched if not _is_allowed(path, patterns)))


def _is_allowed(path: str, patterns: tuple[str, ...]) -> bool:
    for pattern in patterns:
        if pattern.endswith("/"):
            if path.startswith(pattern):
                return True
        elif fnmatchcase(path, pattern):
            return True
    return False


def _parse_section(lines: list[str], index: int) -> tuple[FileStat, int]:
    lineno = index + 1
    header_old, header_new = _split_git_header(lines[index][len(_DIFF_GIT) :], lineno)
    section = _Section(lineno, header_old, header_new)
    index += 1

    while index < len(lines) and not lines[index].startswith(("@@", _DIFF_GIT)):
        _apply_metadata(section, lines[index], index + 1)
        index += 1

    while index < len(lines) and lines[index].startswith("@@"):
        if section.minus is None or section.plus is None:
            raise PatchStatError(f"line {index + 1}: hunk before '---'/'+++' headers")
        index = _consume_hunk(section, lines, index)

    if index < len(lines) and not lines[index].startswith(_DIFF_GIT):
        raise PatchStatError(f"line {index + 1}: unexpected line after hunk")
    return _finish(section), index


def _split_git_header(rest: str, lineno: int) -> tuple[str, str]:
    """Split ``a/<old> b/<new>``, preferring the split where both sides match."""
    if rest.startswith('"'):
        raise PatchStatError(f"line {lineno}: quoted paths are not supported")
    if not rest.startswith("a/"):
        raise PatchStatError(f"line {lineno}: malformed 'diff --git' header")
    splits = [
        (rest[2:position], rest[position + 3 :])
        for position in range(len(rest))
        if rest.startswith(" b/", position)
    ]
    for old, new in splits:
        if old == new:
            return _check_path(old, lineno), _check_path(new, lineno)
    if len(splits) != 1:
        raise PatchStatError(f"line {lineno}: ambiguous or malformed 'diff --git' header")
    old, new = splits[0]
    return _check_path(old, lineno), _check_path(new, lineno)


def _apply_metadata(section: _Section, line: str, lineno: int) -> None:
    if line.startswith("--- "):
        if section.minus is not None:
            raise PatchStatError(f"line {lineno}: duplicate '---' header")
        section.minus = _file_header_path(line[4:], "a/", lineno)
    elif line.startswith("+++ "):
        if section.minus is None or section.plus is not None:
            raise PatchStatError(f"line {lineno}: '+++' header without preceding '---'")
        section.plus = _file_header_path(line[4:], "b/", lineno)
    elif line.startswith("new file mode "):
        section.new_file = True
    elif line.startswith("deleted file mode "):
        section.deleted_file = True
    elif line.startswith("rename from "):
        section.rename_from = _check_path(line[len("rename from ") :], lineno)
    elif line.startswith("rename to "):
        section.rename_to = _check_path(line[len("rename to ") :], lineno)
    elif line.startswith("Binary files ") and line.endswith(" differ"):
        section.binary = True
    elif not line.startswith(_IGNORED_METADATA):
        raise PatchStatError(f"line {lineno}: unrecognised diff header line")


def _file_header_path(raw: str, prefix: str, lineno: int) -> str:
    """Return the path of a ``---``/``+++`` header, or ``/dev/null``."""
    token = raw.split("\t", 1)[0]
    if token == _DEV_NULL:
        return _DEV_NULL
    if token.startswith('"'):
        raise PatchStatError(f"line {lineno}: quoted paths are not supported")
    if not token.startswith(prefix):
        raise PatchStatError(f"line {lineno}: file header path must start with {prefix!r}")
    return _check_path(token[len(prefix) :], lineno)


def _check_path(path: str, lineno: int) -> str:
    if (
        not path
        or path.startswith("/")
        or "\0" in path
        or any(part in ("", ".", "..") for part in path.split("/"))
    ):
        raise PatchStatError(f"line {lineno}: unsafe or empty path {path!r}")
    return path


def _consume_hunk(section: _Section, lines: list[str], index: int) -> int:
    """Count the hunk starting at ``index`` and return the index after it."""
    lineno = index + 1
    if section.binary:
        raise PatchStatError(f"line {lineno}: hunk in a binary file section")
    match = _HUNK_RE.fullmatch(lines[index])
    if match is None:
        raise PatchStatError(f"line {lineno}: malformed hunk header")
    old_left = _hunk_count(match, "old", lineno)
    new_left = _hunk_count(match, "new", lineno)
    if old_left == 0 and new_left == 0:
        raise PatchStatError(f"line {lineno}: empty hunk")

    index += 1
    while old_left or new_left:
        if index >= len(lines):
            raise PatchStatError(f"line {lineno}: hunk is truncated")
        tag = lines[index][:1]
        if tag == "+" and new_left:
            new_left -= 1
            section.additions += 1
        elif tag == "-" and old_left:
            old_left -= 1
            section.deletions += 1
        elif tag in (" ", "") and old_left and new_left:
            old_left -= 1
            new_left -= 1
        elif tag != "\\":
            raise PatchStatError(f"line {index + 1}: line does not fit hunk counts")
        index += 1
    # A trailing "\ No newline at end of file" marker belongs to this hunk.
    while index < len(lines) and lines[index].startswith("\\"):
        index += 1
    return index


def _hunk_count(match: re.Match[str], side: str, lineno: int) -> int:
    start = int(match.group(f"{side}_start"))
    raw_count = match.group(f"{side}_count")
    count = 1 if raw_count is None else int(raw_count)
    if start == 0 and count != 0:
        raise PatchStatError(f"line {lineno}: hunk starts at line 0 with a non-zero count")
    return count


def _finish(section: _Section) -> FileStat:
    lineno = section.lineno
    old, new = section.header_old, section.header_new

    if (section.rename_from is None) != (section.rename_to is None):
        raise PatchStatError(f"line {lineno}: incomplete rename metadata")
    if section.rename_from is not None and (section.rename_from, section.rename_to) != (old, new):
        raise PatchStatError(f"line {lineno}: rename metadata does not match header")
    if (section.minus is None) != (section.plus is None):
        raise PatchStatError(f"line {lineno}: '---' header without '+++'")
    if section.minus is not None:
        if section.new_file != (section.minus == _DEV_NULL):
            raise PatchStatError(f"line {lineno}: '---' header disagrees with file mode")
        if section.deleted_file != (section.plus == _DEV_NULL):
            raise PatchStatError(f"line {lineno}: '+++' header disagrees with file mode")
        if section.minus not in (_DEV_NULL, old) or section.plus not in (_DEV_NULL, new):
            raise PatchStatError(f"line {lineno}: file headers do not match 'diff --git' header")

    if section.new_file and section.deleted_file:
        raise PatchStatError(f"line {lineno}: file is both added and deleted")
    if (section.new_file or section.deleted_file) and old != new:
        raise PatchStatError(f"line {lineno}: added or deleted file cannot be renamed")
    if section.new_file and section.deletions:
        raise PatchStatError(f"line {lineno}: added file has deleted lines")
    if section.deleted_file and section.additions:
        raise PatchStatError(f"line {lineno}: deleted file has added lines")

    if section.new_file:
        status = "added"
    elif section.deleted_file:
        status = "deleted"
    elif old != new:
        status = "renamed"
    else:
        status = "modified"
    return FileStat(
        path=new,
        additions=section.additions,
        deletions=section.deletions,
        status=status,
        old_path=old if status == "renamed" else None,
        binary=section.binary,
    )
