"""Stdlib-only parser for unified git diffs.

Computes per-file statistics (additions, deletions, status, rename/copy
detection, binary marker) from ``git diff`` output and checks changed paths
against an allowlist.  Results are sorted so output is deterministic.

Malformed diffs and unsafe paths raise :class:`PatchStatError`; wrong argument
types raise :class:`TypeError`.
"""

from __future__ import annotations

import fnmatch
import re
from collections.abc import Iterable
from dataclasses import dataclass

__all__ = [
    "FileStat",
    "PatchStatError",
    "check_allowlist",
    "is_path_allowed",
    "parse_patch",
    "total_changes",
]

_NULL_SIDE = "/dev/null"
_HUNK_RE = re.compile(r"^@@ -\d+(?:,(\d+))? \+\d+(?:,(\d+))? @@")
_GIT_HEADER_RE = re.compile(r"^diff --git a/(?P<old>.+?) b/(?P<new>.+)$")
_ESCAPES = {"n": "\n", "t": "\t", "\\": "\\", '"': '"'}


class PatchStatError(ValueError):
    """A diff is malformed or a path is unsafe."""


@dataclass(frozen=True)
class FileStat:
    """Line statistics for one file touched by a diff."""

    path: str
    old_path: str | None
    status: str
    additions: int
    deletions: int
    is_binary: bool


@dataclass
class _Record:
    old: str | None = None
    new: str | None = None
    old_null: bool = False
    new_null: bool = False
    new_file: bool = False
    deleted_file: bool = False
    moved_kind: str | None = None
    moved_from: str | None = None
    moved_to: str | None = None
    additions: int = 0
    deletions: int = 0
    is_binary: bool = False
    seen_minus: bool = False


def _unquote(value: str) -> str:
    """Undo git's C-style quoting for a path token."""
    if not value.startswith('"'):
        return value
    if len(value) < 2 or not value.endswith('"'):
        raise PatchStatError(f"unterminated quoted path: {value!r}")
    inner = value[1:-1]
    out: list[str] = []
    i = 0
    while i < len(inner):
        ch = inner[i]
        if ch == "\\" and i + 1 < len(inner):
            out.append(_ESCAPES.get(inner[i + 1], inner[i + 1]))
            i += 2
        else:
            out.append(ch)
            i += 1
    return "".join(out)


def _strip_side(value: str, prefix: str) -> str | None:
    """Return the path of a ``---``/``+++`` value, or None for /dev/null."""
    value = value.split("\t", 1)[0]
    if value == _NULL_SIDE:
        return None
    path = _unquote(value)
    if path.startswith(prefix):
        path = path[len(prefix):]
    return path


def _validate_path(path: str) -> str:
    if not isinstance(path, str):
        raise TypeError("path must be a str")
    parts = path.split("/")
    if (
        not path
        or "\x00" in path
        or path.startswith("/")
        or any(part in ("", ".", "..") for part in parts)
    ):
        raise PatchStatError(f"unsafe or empty path: {path!r}")
    return path


def _finish(rec: _Record) -> FileStat:
    old_path: str | None = None
    if rec.moved_kind is not None:
        status = rec.moved_kind
        old_path = rec.moved_from or rec.old
        path = rec.moved_to or rec.new
    elif rec.deleted_file or rec.new_null:
        status = "deleted"
        path = rec.old
    elif rec.new_file or rec.old_null:
        status = "added"
        path = rec.new
    else:
        status = "modified"
        path = rec.new
    if path is None:
        raise PatchStatError("cannot determine file path for diff record")
    path = _validate_path(path)
    if old_path is not None:
        old_path = _validate_path(old_path)
    return FileStat(
        path=path,
        old_path=old_path,
        status=status,
        additions=rec.additions,
        deletions=rec.deletions,
        is_binary=rec.is_binary,
    )


def parse_patch(text: str) -> list[FileStat]:
    """Parse unified diff text into per-file stats sorted by path.

    Empty text yields an empty list.  Hunk body lines are counted using the
    hunk header, so content lines such as ``--- x`` are not mistaken for
    file headers.
    """
    if not isinstance(text, str):
        raise TypeError("patch text must be a str")
    lines = text.splitlines()
    records: list[_Record] = []
    rec: _Record | None = None
    i = 0
    while i < len(lines):
        line = lines[i]
        i += 1
        if line.startswith("diff --git "):
            rec = _Record()
            header = _GIT_HEADER_RE.match(line)
            if header is not None:
                rec.old = header.group("old")
                rec.new = header.group("new")
            records.append(rec)
            continue
        hunk = _HUNK_RE.match(line)
        if hunk is not None:
            if rec is None:
                raise PatchStatError("hunk appears before any file header")
            old_left = int(hunk.group(1) or 1)
            new_left = int(hunk.group(2) or 1)
            while old_left > 0 or new_left > 0:
                if i >= len(lines):
                    raise PatchStatError("truncated hunk")
                body = lines[i]
                i += 1
                if body.startswith("\\"):
                    continue
                if body.startswith("+"):
                    rec.additions += 1
                    new_left -= 1
                elif body.startswith("-"):
                    rec.deletions += 1
                    old_left -= 1
                elif body == "" or body.startswith(" "):
                    old_left -= 1
                    new_left -= 1
                else:
                    raise PatchStatError(f"malformed hunk line: {body!r}")
                if old_left < 0 or new_left < 0:
                    raise PatchStatError("hunk line count mismatch")
            continue
        if line.startswith("--- "):
            if rec is None or rec.seen_minus:
                rec = _Record()
                records.append(rec)
            rec.seen_minus = True
            side = _strip_side(line[4:], "a/")
            if side is None:
                rec.old_null = True
            else:
                rec.old = side
            continue
        if line.startswith("+++ "):
            if rec is None or not rec.seen_minus:
                raise PatchStatError("'+++' header without preceding '---'")
            side = _strip_side(line[4:], "b/")
            if side is None:
                rec.new_null = True
            else:
                rec.new = side
            continue
        if rec is None:
            continue
        if line.startswith("new file mode "):
            rec.new_file = True
        elif line.startswith("deleted file mode "):
            rec.deleted_file = True
        elif line.startswith("rename from "):
            rec.moved_kind = "renamed"
            rec.moved_from = _unquote(line[len("rename from "):])
        elif line.startswith("rename to "):
            rec.moved_kind = "renamed"
            rec.moved_to = _unquote(line[len("rename to "):])
        elif line.startswith("copy from "):
            rec.moved_kind = "copied"
            rec.moved_from = _unquote(line[len("copy from "):])
        elif line.startswith("copy to "):
            rec.moved_kind = "copied"
            rec.moved_to = _unquote(line[len("copy to "):])
        elif line.startswith("Binary files ") or line == "GIT binary patch":
            rec.is_binary = True

    stats = [_finish(r) for r in records]
    stats.sort(key=lambda s: (s.path, s.old_path or "", s.status))
    return stats


def _validate_pattern(pattern: str) -> str:
    if not isinstance(pattern, str):
        raise TypeError("allowlist patterns must be str")
    if not pattern.strip():
        raise ValueError("allowlist pattern must be non-empty")
    return pattern


def _patterns(allowlist: Iterable[str]) -> tuple[str, ...]:
    if isinstance(allowlist, str):
        raise TypeError("allowlist must be an iterable of str, not str")
    return tuple(_validate_pattern(p) for p in allowlist)


def is_path_allowed(path: str, allowlist: Iterable[str]) -> bool:
    """Return True if ``path`` matches an allowlist entry.

    An entry ending in ``/`` allows everything beneath that directory; other
    entries must match exactly or as an ``fnmatch`` glob.
    """
    normalized = _validate_path(path)
    for pattern in _patterns(allowlist):
        if pattern.endswith("/"):
            if normalized.startswith(pattern):
                return True
        elif normalized == pattern or fnmatch.fnmatchcase(normalized, pattern):
            return True
    return False


def check_allowlist(paths: Iterable[str], allowlist: Iterable[str]) -> tuple[str, ...]:
    """Return the sorted, unique paths that match no allowlist entry."""
    if isinstance(paths, str):
        raise TypeError("paths must be an iterable of str, not str")
    patterns = _patterns(allowlist)
    return tuple(sorted({p for p in paths if not is_path_allowed(p, patterns)}))


def total_changes(stats: Iterable[FileStat]) -> tuple[int, int]:
    """Return the summed ``(additions, deletions)`` over ``stats``."""
    additions = 0
    deletions = 0
    for stat in stats:
        if not isinstance(stat, FileStat):
            raise TypeError("stats must contain FileStat instances")
        additions += stat.additions
        deletions += stat.deletions
    return additions, deletions
