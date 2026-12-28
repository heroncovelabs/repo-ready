"""Per-file statistics for Git-flavoured unified diffs (variant d28c-164).

``parse_patch_stat`` reads the output of ``git diff`` and returns one
:class:`FileStat` per file entry with its added and deleted line counts, its
status (added, deleted, modified, renamed or copied) and whether it is a
binary change.  ``check_allowlist`` reports the paths of a parsed patch that
fall outside an allowlist of exact paths and ``dir/`` prefixes.

Parsing is strict: anything outside the supported subset (text before the
first ``diff --git`` header, unknown extended headers, malformed or truncated
hunks, unsafe or duplicate paths, C-quoted paths) raises
:class:`PatchStatError` naming the offending line.  Output is sorted by path,
so equal input always yields equal results.  Only the standard library is used.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass

ADDED = "added"
DELETED = "deleted"
MODIFIED = "modified"
RENAMED = "renamed"
COPIED = "copied"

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
    """Raised when diff text or an allowlist entry is malformed."""


@dataclass(frozen=True, order=True)
class FileStat:
    """Statistics for one file entry of a diff.

    ``path`` is the post-image path, or the pre-image path for deletions.
    ``old_path`` is the pre-image path and is empty for added files; it
    differs from ``path`` only for renames and copies.
    """

    path: str
    old_path: str
    status: str
    additions: int
    deletions: int
    binary: bool = False

    @property
    def renamed(self) -> bool:
        return self.status == RENAMED

    @property
    def changes(self) -> int:
        return self.additions + self.deletions


@dataclass(frozen=True)
class PatchStat:
    """Result of :func:`parse_patch_stat`; ``files`` is sorted by path."""

    files: tuple[FileStat, ...]

    @property
    def additions(self) -> int:
        return sum(item.additions for item in self.files)

    @property
    def deletions(self) -> int:
        return sum(item.deletions for item in self.files)

    @property
    def renames(self) -> tuple[tuple[str, str], ...]:
        """``(old_path, path)`` pairs of renamed files, sorted by new path."""
        return tuple((item.old_path, item.path) for item in self.files if item.renamed)


def parse_patch_stat(text: str) -> PatchStat:
    """Parse unified diff ``text`` into per-file statistics.

    Empty or whitespace-only text yields an empty :class:`PatchStat`.
    """
    if not isinstance(text, str):
        raise TypeError(f"diff text must be a str, not {type(text).__name__}")
    if not text.strip():
        return PatchStat(files=())
    lines = text.split("\n")
    if lines[-1] == "":
        lines.pop()
    lines = [line[:-1] if line.endswith("\r") else line for line in lines]

    files: list[FileStat] = []
    seen: set[str] = set()
    index = 0
    while index < len(lines):
        if not lines[index].startswith(_DIFF_GIT_PREFIX):
            raise PatchStatError(f"line {index + 1}: expected a 'diff --git' header")
        lineno = index + 1
        stat, index = _parse_file(lines, index)
        if stat.path in seen:
            raise PatchStatError(f"line {lineno}: duplicate entry for {stat.path!r}")
        seen.add(stat.path)
        files.append(stat)
    return PatchStat(files=tuple(sorted(files)))


def check_allowlist(stat: PatchStat, allowed: Sequence[str]) -> tuple[str, ...]:
    """Return the sorted paths of ``stat`` not covered by ``allowed``.

    Each allowlist entry is an exact repository path or, when it ends with
    ``/``, a directory prefix.  Both sides of renames and copies are checked.
    """
    if not isinstance(stat, PatchStat):
        raise TypeError(f"stat must be a PatchStat, not {type(stat).__name__}")
    if isinstance(allowed, str) or not isinstance(allowed, Sequence):
        raise TypeError("allowed must be a sequence of path strings")
    rules: list[str] = []
    for entry in allowed:
        if not isinstance(entry, str):
            raise TypeError(f"allowlist entries must be str, not {type(entry).__name__}")
        _validate_path(entry.removesuffix("/"), f"allowlist entry {entry!r}")
        rules.append(entry)

    offending: set[str] = set()
    for item in stat.files:
        for path in (item.path, item.old_path):
            if path and not any(_matches(path, rule) for rule in rules):
                offending.add(path)
    return tuple(sorted(offending))


def _matches(path: str, rule: str) -> bool:
    return path == rule or (rule.endswith("/") and path.startswith(rule))


def _parse_file(lines: list[str], index: int) -> tuple[FileStat, int]:
    """Parse the file entry starting at ``lines[index]``; return it and the next index."""
    header_lineno = index + 1
    old_path, new_path = _split_header(lines[index][len(_DIFF_GIT_PREFIX) :], header_lineno)
    status = MODIFIED
    binary = False
    index += 1

    while index < len(lines) and not lines[index].startswith(("@@", _DIFF_GIT_PREFIX)):
        line = lines[index]
        lineno = index + 1
        if line.startswith("new file mode "):
            status = ADDED
        elif line.startswith("deleted file mode "):
            status = DELETED
        elif line.startswith("rename from "):
            old_path, status = line[len("rename from ") :], RENAMED
        elif line.startswith("rename to "):
            new_path, status = line[len("rename to ") :], RENAMED
        elif line.startswith("copy from "):
            old_path, status = line[len("copy from ") :], COPIED
        elif line.startswith("copy to "):
            new_path, status = line[len("copy to ") :], COPIED
        elif line.startswith(_IGNORED_HEADER_PREFIXES):
            pass
        elif line.startswith("--- "):
            side = _side_path(line[4:], "a/", lineno)
            if side is None:
                status = ADDED
            else:
                old_path = side
        elif line.startswith("+++ "):
            side = _side_path(line[4:], "b/", lineno)
            if side is None:
                status = DELETED
            else:
                new_path = side
        elif line.startswith("Binary files ") and line.endswith(" differ"):
            binary = True
        elif line == "GIT binary patch":
            binary = True
            index += 1
            while index < len(lines) and not lines[index].startswith(_DIFF_GIT_PREFIX):
                index += 1
            break
        else:
            raise PatchStatError(f"line {lineno}: unexpected header line {line!r}")
        index += 1

    additions = deletions = 0
    while index < len(lines) and lines[index].startswith("@@"):
        added, deleted, index = _parse_hunk(lines, index)
        additions += added
        deletions += deleted
    if index < len(lines) and not lines[index].startswith(_DIFF_GIT_PREFIX):
        raise PatchStatError(f"line {index + 1}: unexpected line after hunk")

    if status == MODIFIED and old_path != new_path:
        status = RENAMED
    _validate_path(old_path, f"line {header_lineno}")
    _validate_path(new_path, f"line {header_lineno}")
    path = old_path if status == DELETED else new_path
    stat = FileStat(
        path=path,
        old_path="" if status == ADDED else old_path,
        status=status,
        additions=additions,
        deletions=deletions,
        binary=binary,
    )
    return stat, index


def _parse_hunk(lines: list[str], index: int) -> tuple[int, int, int]:
    """Parse the hunk at ``lines[index]``; return additions, deletions and next index."""
    match = _HUNK_RE.match(lines[index])
    if match is None:
        raise PatchStatError(f"line {index + 1}: malformed hunk header {lines[index]!r}")
    old_left = int(match[2] or "1")
    new_left = int(match[4] or "1")
    if old_left == 0 and new_left == 0:
        raise PatchStatError(f"line {index + 1}: hunk has no lines")
    additions = deletions = 0
    index += 1
    while old_left or new_left:
        if index >= len(lines):
            raise PatchStatError(f"line {index}: truncated hunk")
        line = lines[index]
        marker = line[:1]
        if marker in ("", " "):
            old_left -= 1
            new_left -= 1
        elif marker == "-":
            old_left -= 1
            deletions += 1
        elif marker == "+":
            new_left -= 1
            additions += 1
        elif marker != "\\":
            raise PatchStatError(f"line {index + 1}: unexpected line in hunk")
        if old_left < 0 or new_left < 0:
            raise PatchStatError(f"line {index + 1}: hunk exceeds its header counts")
        index += 1
    while index < len(lines) and lines[index].startswith("\\"):
        index += 1
    return additions, deletions, index


def _split_header(rest: str, lineno: int) -> tuple[str, str]:
    """Split ``a/<old> b/<new>``, preferring the symmetric split for paths with spaces."""
    if rest.startswith('"'):
        raise PatchStatError(f"line {lineno}: quoted paths are not supported")
    if not rest.startswith("a/"):
        raise PatchStatError(f"line {lineno}: malformed 'diff --git' header")
    body = rest[2:]
    half, odd = divmod(len(body) - 3, 2)
    if half > 0 and not odd and body[half : half + 3] == " b/" and body[:half] == body[half + 3 :]:
        return body[:half], body[:half]
    old, sep, new = body.partition(" b/")
    if not sep:
        raise PatchStatError(f"line {lineno}: malformed 'diff --git' header")
    return old, new


def _side_path(value: str, prefix: str, lineno: int) -> str | None:
    """Return the path of a ``---``/``+++`` line, or ``None`` for ``/dev/null``."""
    value = value.partition("\t")[0]
    if value == _DEV_NULL:
        return None
    if not value.startswith(prefix):
        raise PatchStatError(f"line {lineno}: expected {prefix!r} or {_DEV_NULL!r}")
    return value[len(prefix) :]


def _validate_path(path: str, where: str) -> None:
    if not path:
        raise PatchStatError(f"{where}: empty path")
    if "\0" in path or path.startswith("/") or ".." in path.split("/"):
        raise PatchStatError(f"{where}: unsafe path {path!r}")
