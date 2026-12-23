"""Deterministic per-file line statistics for unified diffs.

``count_diff_line_stats`` accepts ``git diff`` / ``git format-patch`` output as
well as plain ``---``/``+++`` unified diffs.  Each diff entry yields one
:class:`FileStat` holding its status (added, deleted, renamed, copied or
modified) and the number of added and deleted lines in its hunks.

Line statistics of binary entries are zero.  A Git type change (for example a
file replaced by a symlink) is emitted by Git as a deletion plus an addition and
is reported that way.  Text preceding the first entry (such as a commit
message) is ignored.

Malformed input raises ``ValueError`` instead of producing partial counts:
text without any file entry, truncated or overlong hunks, hunks without a file
header, combined (merge) diffs, incomplete header pairs and unsafe paths.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from .diff_scope import _header_token, _parse_diff_git
from .models import repo_path

ADDED = "added"
DELETED = "deleted"
RENAMED = "renamed"
COPIED = "copied"
MODIFIED = "modified"

_HUNK_RE = re.compile(r"^@@ -\d+(?:,(\d+))? \+\d+(?:,(\d+))? @@")
_DIFF_GIT_PREFIX = "diff --git "
_COMBINED_PREFIXES = ("diff --cc ", "diff --combined ", "@@@")
_DEV_NULL = "/dev/null"


@dataclass(frozen=True)
class FileStat:
    """Statistics for one diff entry.

    ``path`` is the new path, or the removed path for a deletion.  ``old_path``
    is the source path of a rename or copy and ``None`` otherwise.
    """

    path: str
    status: str
    added_lines: int = 0
    deleted_lines: int = 0
    old_path: str | None = None
    binary: bool = False

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-serializable representation."""
        return {
            "path": self.path,
            "old_path": self.old_path,
            "status": self.status,
            "added_lines": self.added_lines,
            "deleted_lines": self.deleted_lines,
            "binary": self.binary,
        }


@dataclass(frozen=True)
class DiffStats:
    """Per-file statistics, sorted by path, with derived totals."""

    files: tuple[FileStat, ...] = ()

    def _count(self, status: str) -> int:
        return sum(1 for item in self.files if item.status == status)

    @property
    def files_added(self) -> int:
        return self._count(ADDED)

    @property
    def files_deleted(self) -> int:
        return self._count(DELETED)

    @property
    def files_renamed(self) -> int:
        return self._count(RENAMED)

    @property
    def files_copied(self) -> int:
        return self._count(COPIED)

    @property
    def files_modified(self) -> int:
        return self._count(MODIFIED)

    @property
    def added_lines(self) -> int:
        return sum(item.added_lines for item in self.files)

    @property
    def deleted_lines(self) -> int:
        return sum(item.deleted_lines for item in self.files)

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-serializable representation."""
        return {
            "files": [item.to_dict() for item in self.files],
            "totals": {
                "files": len(self.files),
                "files_added": self.files_added,
                "files_deleted": self.files_deleted,
                "files_renamed": self.files_renamed,
                "files_copied": self.files_copied,
                "files_modified": self.files_modified,
                "added_lines": self.added_lines,
                "deleted_lines": self.deleted_lines,
            },
        }


@dataclass
class _Entry:
    """Mutable state for the diff entry being parsed."""

    from_git: bool = False
    header_a: str | None = None
    header_b: str | None = None
    old: str | None = None
    new: str | None = None
    rename_from: str | None = None
    rename_to: str | None = None
    copy_from: str | None = None
    copy_to: str | None = None
    new_mode: bool = False
    deleted_mode: bool = False
    binary: bool = False
    hunks: int = 0
    added: int = 0
    deleted: int = 0


def count_diff_line_stats(diff_text: str) -> DiffStats:
    """Parse ``diff_text`` and return its :class:`DiffStats`.

    Empty or whitespace-only text yields empty statistics.  Raises
    ``TypeError`` if ``diff_text`` is not a string and ``ValueError`` if it is
    malformed.
    """
    if not isinstance(diff_text, str):
        raise TypeError("diff_text must be a string")
    if not diff_text.strip():
        return DiffStats()

    # Split on "\n" only: str.splitlines would also break hunk content on form
    # feeds and Unicode line separators.
    lines = diff_text.split("\n")
    if lines[-1] == "":
        lines.pop()

    entries = _parse_entries(lines)
    if not entries:
        raise ValueError("diff text contains no file entries")
    stats = [_file_stat(entry) for entry in entries]
    stats.sort(
        key=lambda item: (
            item.path,
            item.status,
            item.old_path or "",
            item.added_lines,
            item.deleted_lines,
            item.binary,
        )
    )
    return DiffStats(tuple(stats))


def _parse_entries(lines: list[str]) -> list[_Entry]:
    entries: list[_Entry] = []
    current: _Entry | None = None
    index = 0
    while index < len(lines):
        line = lines[index].rstrip("\r")
        number = index + 1

        if line.startswith(_DIFF_GIT_PREFIX):
            raw_a, raw_b = _parse_diff_git(line[len(_DIFF_GIT_PREFIX) :])
            current = _Entry(from_git=True, header_a=raw_a, header_b=raw_b)
            entries.append(current)
        elif line.startswith(_COMBINED_PREFIXES):
            raise ValueError(f"line {number}: combined diffs are not supported")
        elif line.startswith("@@"):
            if current is None or current.old is None:
                raise ValueError(f"line {number}: hunk without a file header")
            index = _count_hunk(lines, index, current)
            continue
        elif line.startswith("--- "):
            following = lines[index + 1] if index + 1 < len(lines) else ""
            if following.startswith("+++ "):
                if current is None or not current.from_git or current.old is not None:
                    current = _Entry()
                    entries.append(current)
                current.old = _token(line[4:], number)
                current.new = _token(following.rstrip("\r")[4:], number + 1)
                index += 2
                continue
            if current is not None:
                raise ValueError(f"line {number}: '---' header without '+++'")
        elif line in ("--", "-- "):
            # Signature separator of format-patch output: the entry is over.
            current = None
        elif current is None:
            if line.startswith(("Binary files ", "GIT binary patch")):
                raise ValueError(f"line {number}: binary marker without a file header")
        elif line.startswith("+++ "):
            raise ValueError(f"line {number}: '+++' header without '---'")
        elif line.startswith(("+", "-")):
            raise ValueError(f"line {number}: change line outside a hunk")
        elif current.from_git:
            if line.startswith("GIT binary patch"):
                current.binary = True
                # Base85 payload lines may start with "+" or "-"; skip them.
                while index + 1 < len(lines) and not lines[index + 1].startswith(
                    (_DIFF_GIT_PREFIX, "-- ")
                ):
                    index += 1
            else:
                _read_metadata(current, line, number)
        elif line.startswith("Binary files "):
            raise ValueError(f"line {number}: binary marker without a file header")
        index += 1
    return entries


def _read_metadata(entry: _Entry, line: str, number: int) -> None:
    """Record one extended header line of a ``diff --git`` entry."""
    if line.startswith("new file mode "):
        entry.new_mode = True
    elif line.startswith("deleted file mode "):
        entry.deleted_mode = True
    elif line.startswith("Binary files ") and line.endswith(" differ"):
        entry.binary = True
    elif line.startswith("rename from "):
        entry.rename_from = _token(line[len("rename from ") :], number)
    elif line.startswith("rename to "):
        entry.rename_to = _token(line[len("rename to ") :], number)
    elif line.startswith("copy from "):
        entry.copy_from = _token(line[len("copy from ") :], number)
    elif line.startswith("copy to "):
        entry.copy_to = _token(line[len("copy to ") :], number)


def _count_hunk(lines: list[str], index: int, entry: _Entry) -> int:
    """Add the hunk at ``index`` to ``entry`` and return the index past it."""
    number = index + 1
    match = _HUNK_RE.match(lines[index])
    if match is None:
        raise ValueError(f"line {number}: malformed hunk header")
    old_left, new_left = (1 if size is None else int(size) for size in match.groups())
    index += 1
    while old_left or new_left:
        if index >= len(lines):
            raise ValueError(f"line {number}: truncated hunk")
        marker = lines[index][:1]
        if marker == "+":
            new_left -= 1
            entry.added += 1
        elif marker == "-":
            old_left -= 1
            entry.deleted += 1
        elif marker in (" ", "", "\r"):
            old_left -= 1
            new_left -= 1
        elif marker != "\\":
            raise ValueError(f"line {index + 1}: truncated or invalid hunk")
        if old_left < 0 or new_left < 0:
            raise ValueError(f"line {index + 1}: hunk exceeds its declared length")
        index += 1
    entry.hunks += 1
    return index


def _token(raw: str, number: int) -> str:
    token = _header_token(raw)
    if token is None:
        raise ValueError(f"line {number}: empty or unterminated path")
    return token


def _safe_path(path: str) -> str:
    normalized = repo_path(path)
    if normalized == "." or "\x00" in normalized:
        raise ValueError(f"invalid file path: {path!r}")
    return normalized


def _header_paths(entry: _Entry) -> tuple[str | None, str | None]:
    """Return the (old, new) paths of ``entry`` without Git's a/ b/ prefixes."""
    old = entry.old if entry.old is not None else entry.header_a
    new = entry.new if entry.new is not None else entry.header_b
    # Strip only when both sides look prefixed, so that real top-level "a" or
    # "b" directories survive in --no-prefix and plain diffs.
    if (
        old is not None
        and new is not None
        and (old == _DEV_NULL or old.startswith("a/"))
        and (new == _DEV_NULL or new.startswith("b/"))
    ):
        old = old if old == _DEV_NULL else old[2:]
        new = new if new == _DEV_NULL else new[2:]
    return old, new


def _file_stat(entry: _Entry) -> FileStat:
    old, new = _header_paths(entry)
    old_path: str | None = None

    renamed = (entry.rename_from, entry.rename_to)
    copied = (entry.copy_from, entry.copy_to)
    if any(renamed) or any(copied):
        status = RENAMED if any(renamed) else COPIED
        source, target = renamed if any(renamed) else copied
        if source is None or target is None:
            raise ValueError(f"incomplete {status} metadata")
        old_path, path = _safe_path(source), target
    elif entry.new_mode or old == _DEV_NULL:
        status, path = ADDED, new
    elif entry.deleted_mode or new == _DEV_NULL:
        status, path = DELETED, old
    else:
        status, path = MODIFIED, new

    if path is None or path == _DEV_NULL:
        raise ValueError("file entry has no usable path")
    return FileStat(
        path=_safe_path(path),
        status=status,
        added_lines=entry.added,
        deleted_lines=entry.deleted,
        old_path=old_path,
        binary=entry.binary,
    )
