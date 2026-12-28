"""Per-file statistics for unified git diffs (variant d28c-234).

``parse_patch`` reads the text of ``git diff`` / ``git format-patch`` output and
returns one ``FileStat`` per changed file with its added and deleted line
counts, its status (added, deleted, modified or renamed) and, for renames, the
original path.  ``disallowed_paths`` checks those paths against a list of
``fnmatch``-style allowlist patterns.

Parsing is strict: hunk bodies must match the line counts declared in their
``@@`` headers, and any unrecognised line inside a file section raises
``PatchStatError``.  Lines before the first ``diff --git`` header (such as a
format-patch email preamble) are ignored.  Files are reported sorted by path so
the same patch always yields an identical ``PatchStat``.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from fnmatch import fnmatchcase

_DEV_NULL = "/dev/null"
_DIFF_HEADER = "diff --git "
_HUNK_HEADER = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")
_EXTENDED_HEADERS = (
    "index ",
    "old mode ",
    "new mode ",
    "similarity index ",
    "dissimilarity index ",
    "copy from ",
    "copy to ",
)


class PatchStatError(ValueError):
    """Raised when a patch or allowlist is malformed."""


@dataclass(frozen=True)
class FileStat:
    """Line counts and status for one file touched by a patch.

    ``path`` is the file's path after the change (its old path for deletions);
    ``old_path`` is set only for renames.
    """

    path: str
    status: str
    additions: int
    deletions: int
    old_path: str | None = None
    binary: bool = False

    @property
    def is_rename(self) -> bool:
        return self.status == "renamed"


@dataclass(frozen=True)
class PatchStat:
    """Every file in a patch, sorted by ``path``."""

    files: tuple[FileStat, ...]

    @property
    def additions(self) -> int:
        return sum(f.additions for f in self.files)

    @property
    def deletions(self) -> int:
        return sum(f.deletions for f in self.files)

    @property
    def renames(self) -> tuple[FileStat, ...]:
        return tuple(f for f in self.files if f.is_rename)


class _FileBuilder:
    def __init__(self, header: str, lineno: int) -> None:
        self.old_path, self.new_path = _split_diff_header(header, lineno)
        self.added = False
        self.deleted = False
        self.rename_from: str | None = None
        self.rename_to: str | None = None
        self.binary = False
        self.additions = 0
        self.deletions = 0

    def header_line(self, line: str, lineno: int) -> None:
        if line.startswith("new file mode "):
            self.added = True
        elif line.startswith("deleted file mode "):
            self.deleted = True
        elif line.startswith("rename from "):
            self.rename_from = _require_path(line[len("rename from ") :], lineno)
        elif line.startswith("rename to "):
            self.rename_to = _require_path(line[len("rename to ") :], lineno)
        elif line.startswith("--- "):
            path = _marker_path(line[4:], "a/", lineno)
            if path is None:
                self.added = True
            else:
                self.old_path = path
        elif line.startswith("+++ "):
            path = _marker_path(line[4:], "b/", lineno)
            if path is None:
                self.deleted = True
            else:
                self.new_path = path
        elif line.startswith("Binary files ") and line.endswith(" differ"):
            self.binary = True
        elif not line.startswith(_EXTENDED_HEADERS):
            raise PatchStatError(f"line {lineno}: unexpected line in file header")

    def build(self, lineno: int) -> FileStat:
        if self.added and self.deleted:
            raise PatchStatError(f"line {lineno}: file is both added and deleted")
        if (self.rename_from is None) != (self.rename_to is None):
            raise PatchStatError(f"line {lineno}: incomplete rename header")
        if self.rename_from is not None and self.rename_to is not None:
            return self._stat(self.rename_to, "renamed", self.rename_from)
        if self.added:
            return self._stat(self.new_path, "added")
        if self.deleted:
            return self._stat(self.old_path, "deleted")
        return self._stat(self.new_path, "modified")

    def _stat(self, path: str, status: str, old_path: str | None = None) -> FileStat:
        return FileStat(path, status, self.additions, self.deletions, old_path, self.binary)


def parse_patch(text: str) -> PatchStat:
    """Parse unified git diff ``text`` into per-file statistics.

    Raises ``PatchStatError`` for truncated or overlong hunks, hunks outside a
    file section, unknown header lines, and files listed more than once.
    """
    if not isinstance(text, str):
        raise TypeError("text must be a str")
    lines = text.splitlines()
    builders: list[tuple[_FileBuilder, int]] = []
    current: _FileBuilder | None = None
    index = 0
    while index < len(lines):
        line = lines[index]
        lineno = index + 1
        index += 1
        if line.startswith(_DIFF_HEADER):
            current = _FileBuilder(line[len(_DIFF_HEADER) :], lineno)
            builders.append((current, lineno))
        elif current is None:
            if line.startswith("@@"):
                raise PatchStatError(f"line {lineno}: hunk before any diff header")
        elif line.startswith("@@"):
            index = _consume_hunk(current, lines, index, lineno)
        else:
            current.header_line(line, lineno)

    files: dict[str, FileStat] = {}
    for builder, lineno in builders:
        stat = builder.build(lineno)
        if stat.path in files:
            raise PatchStatError(f"line {lineno}: duplicate entry for {stat.path!r}")
        files[stat.path] = stat
    return PatchStat(tuple(files[path] for path in sorted(files)))


def disallowed_paths(stat: PatchStat, allowlist: Sequence[str]) -> tuple[str, ...]:
    """Return sorted paths in ``stat`` that match no ``allowlist`` pattern.

    Patterns use ``fnmatch`` syntax matched case-sensitively, where ``*`` also
    matches ``/``.  Both sides of a rename must be allowed.  An empty allowlist
    allows nothing.
    """
    if not isinstance(stat, PatchStat):
        raise TypeError("stat must be a PatchStat")
    if isinstance(allowlist, str) or not isinstance(allowlist, Sequence):
        raise TypeError("allowlist must be a sequence of str patterns")
    for pattern in allowlist:
        if not isinstance(pattern, str) or not pattern:
            raise PatchStatError("allowlist patterns must be non-empty strings")
    paths = {f.path for f in stat.files}
    paths.update(f.old_path for f in stat.files if f.old_path is not None)
    return tuple(
        sorted(p for p in paths if not any(fnmatchcase(p, pat) for pat in allowlist))
    )


def _consume_hunk(builder: _FileBuilder, lines: list[str], index: int, lineno: int) -> int:
    match = _HUNK_HEADER.match(lines[index - 1])
    if match is None:
        raise PatchStatError(f"line {lineno}: malformed hunk header")
    old_left = 1 if match.group(2) is None else int(match.group(2))
    new_left = 1 if match.group(4) is None else int(match.group(4))
    while old_left or new_left:
        if index >= len(lines):
            raise PatchStatError(f"line {lineno}: hunk is truncated")
        line = lines[index]
        index += 1
        marker = line[:1]
        if marker == " ":
            old_left -= 1
            new_left -= 1
        elif marker == "-":
            old_left -= 1
            builder.deletions += 1
        elif marker == "+":
            new_left -= 1
            builder.additions += 1
        elif marker != "\\":
            raise PatchStatError(f"line {index}: unexpected line in hunk")
        if old_left < 0 or new_left < 0:
            raise PatchStatError(f"line {lineno}: hunk exceeds its declared line counts")
    while index < len(lines) and lines[index].startswith("\\"):
        index += 1
    return index


def _split_diff_header(rest: str, lineno: int) -> tuple[str, str]:
    """Split ``a/<old> b/<new>``, preferring identical halves for paths with spaces."""
    path = rest[2 : 2 + (len(rest) - 5) // 2]
    if path and rest == f"a/{path} b/{path}":
        return path, path
    if not rest.startswith("a/") or " b/" not in rest:
        raise PatchStatError(f"line {lineno}: malformed diff --git header")
    old, _, new = rest[2:].partition(" b/")
    return _require_path(old, lineno), _require_path(new, lineno)


def _marker_path(value: str, prefix: str, lineno: int) -> str | None:
    value = value.split("\t", 1)[0]
    if value == _DEV_NULL:
        return None
    if not value.startswith(prefix):
        raise PatchStatError(f"line {lineno}: path must start with {prefix!r}")
    return _require_path(value[len(prefix) :], lineno)


def _require_path(path: str, lineno: int) -> str:
    if not path:
        raise PatchStatError(f"line {lineno}: empty path")
    return path
