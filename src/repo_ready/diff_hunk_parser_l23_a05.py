"""Parse git unified diffs into per-file change records with line ranges.

:func:`parse_diff` returns one :class:`FileChange` per changed file, sorted by
path.  Each record carries the change ``status`` (``added``, ``modified``,
``deleted`` or ``renamed``), the old and new paths, whether the file is
binary, and the changed line ranges on the new side (``added_ranges``) and
old side (``removed_ranges``) as inclusive ``(start, end)`` tuples.

Header handling:

* ``diff --git`` headers, ``---``/``+++`` headers, ``rename from/to`` and
  ``new file mode``/``deleted file mode`` metadata are understood.
* ``Binary files ... differ`` and ``GIT binary patch`` sections mark the file
  as binary and produce no line ranges.
* Mode-only changes are reported as ``modified`` with no ranges.

Paths containing ``..`` segments, absolute paths, drive-letter paths and
backslash-rooted paths are rejected with :class:`UnsafePathError` (fail-closed).
Malformed hunk headers raise :class:`DiffParseError`.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

__all__ = [
    "ADDED",
    "DELETED",
    "DiffParseError",
    "FileChange",
    "MODIFIED",
    "RENAMED",
    "UnsafePathError",
    "normalize_repo_path",
    "parse_diff",
]

ADDED = "added"
MODIFIED = "modified"
DELETED = "deleted"
RENAMED = "renamed"

_DEV_NULL = "/dev/null"
_DIFF_GIT = "diff --git "
_HUNK_RE = re.compile(
    r"^@@ -(?P<old_start>\d+)(?:,(?P<old_count>\d+))? "
    r"\+(?P<new_start>\d+)(?:,(?P<new_count>\d+))? @@"
)
_BINARY_RE = re.compile(r"^Binary files (?P<a>.*) and (?P<b>.*) differ$")


class DiffParseError(ValueError):
    """Raised when a unified diff is malformed (for example a bad hunk header)."""


class UnsafePathError(ValueError):
    """Raised when a diff path is absolute or contains ``..`` segments."""


@dataclass(frozen=True)
class FileChange:
    """One changed file from a unified diff.

    ``old_path`` is ``None`` for added files and ``new_path`` is ``None`` for
    deleted files.  Ranges are inclusive 1-based ``(start, end)`` tuples.
    """

    status: str
    old_path: str | None
    new_path: str | None
    is_binary: bool = False
    added_ranges: tuple[tuple[int, int], ...] = ()
    removed_ranges: tuple[tuple[int, int], ...] = ()

    @property
    def path(self) -> str:
        """The path on the new side, or the old side for deletions."""
        return self.new_path if self.new_path is not None else self.old_path or ""


@dataclass
class _Draft:
    old_path: str | None = None
    new_path: str | None = None
    rename_from: str | None = None
    rename_to: str | None = None
    is_new: bool = False
    is_deleted: bool = False
    is_binary: bool = False
    header_a: str | None = None
    header_b: str | None = None
    added: list[tuple[int, int]] = field(default_factory=list)
    removed: list[tuple[int, int]] = field(default_factory=list)


def normalize_repo_path(raw: str) -> str:
    """Return ``raw`` as a clean repo-relative POSIX path.

    Strips ``a/``/``b/`` prefixes from git headers, collapses ``.`` and empty
    segments, and converts backslashes.  Raises :class:`UnsafePathError` for
    empty paths, absolute paths, drive-letter paths and ``..`` segments.
    """
    if not isinstance(raw, str):
        raise TypeError("path must be a string")
    text = raw.strip().replace("\\", "/")
    if not text:
        raise UnsafePathError("empty path")
    if text.startswith("/") or re.match(r"^[A-Za-z]:", text):
        raise UnsafePathError(f"absolute path rejected: {raw!r}")
    parts = [part for part in text.split("/") if part not in ("", ".")]
    if any(part == ".." for part in parts):
        raise UnsafePathError(f"path traversal rejected: {raw!r}")
    if not parts:
        raise UnsafePathError(f"path has no components: {raw!r}")
    return "/".join(parts)


def _unquote(token: str) -> str:
    """Strip git C-style quoting from a path token (common escapes only)."""
    token = token.rstrip("\t").rstrip()
    if len(token) >= 2 and token.startswith('"') and token.endswith('"'):
        body = token[1:-1]
        out = []
        index = 0
        escapes = {"n": "\n", "t": "\t", '"': '"', "\\": "\\"}
        while index < len(body):
            char = body[index]
            if char == "\\" and index + 1 < len(body) and body[index + 1] in escapes:
                out.append(escapes[body[index + 1]])
                index += 2
            else:
                out.append(char)
                index += 1
        return "".join(out)
    return token


def _strip_side(token: str) -> str | None:
    """Return the path of a ---/+++ header token, or ``None`` for /dev/null."""
    token = _unquote(token.split("\t", 1)[0].rstrip())
    if token == _DEV_NULL:
        return None
    if token.startswith(("a/", "b/")):
        token = token[2:]
    return normalize_repo_path(token)


def _split_diff_git(rest: str) -> tuple[str, str]:
    """Split the text after ``diff --git`` into (a-path, b-path) raw tokens."""
    rest = rest.rstrip()
    if rest.startswith('"'):
        end = rest.find('"', 1)
        while end != -1 and rest[end - 1] == "\\":
            end = rest.find('"', end + 1)
        if end == -1:
            raise DiffParseError(f"unterminated quoted path: {rest!r}")
        raw_a = rest[: end + 1]
        remainder = rest[end + 1 :].strip()
        return _unquote(raw_a), _unquote(remainder) if remainder else ""
    parts = rest.split(" b/", 1)
    if len(parts) == 2:
        return parts[0], "b/" + parts[1]
    parts = rest.split(" ", 1)
    if len(parts) == 2:
        return parts[0], parts[1]
    raise DiffParseError(f"malformed diff --git header: {rest!r}")


def _parse_hunk_range(match: re.Match[str], which: str) -> tuple[int, int]:
    start = int(match.group(f"{which}_start"))
    count_text = match.group(f"{which}_count")
    count = 1 if count_text is None else int(count_text)
    return start, count


def _to_range(start: int, count: int) -> tuple[int, int] | None:
    """Return the inclusive range for ``count`` lines from ``start``; ``None`` if empty."""
    if count == 0:
        return None
    return (start, start + count - 1)


def _finish(draft: _Draft) -> FileChange | None:
    """Turn a draft into a FileChange, resolving status and paths."""
    old_path = draft.old_path
    new_path = draft.new_path
    if draft.rename_from is not None and draft.rename_to is not None:
        old_path = draft.rename_from
        new_path = draft.rename_to
    if draft.is_new:
        old_path = None
    if draft.is_deleted:
        new_path = None
    # Without ---/+++ lines (mode-only or binary changes) fall back to the
    # ``diff --git`` paths; new/deleted files keep their missing side empty.
    if draft.is_new and new_path is None:
        new_path = draft.header_b
    elif draft.is_deleted and old_path is None:
        old_path = draft.header_a
    elif not draft.is_new and not draft.is_deleted and old_path is None and new_path is None:
        old_path = draft.header_a
        new_path = draft.header_b
    if old_path is None and new_path is None:
        return None

    if draft.is_new or (old_path is None and new_path is not None):
        status = ADDED
    elif draft.is_deleted or (new_path is None and old_path is not None):
        status = DELETED
    elif old_path is not None and new_path is not None and old_path != new_path:
        status = RENAMED
    else:
        status = MODIFIED

    return FileChange(
        status=status,
        old_path=old_path,
        new_path=new_path,
        is_binary=draft.is_binary,
        added_ranges=tuple(draft.added),
        removed_ranges=tuple(draft.removed),
    )


def _header_path(token: str) -> str | None:
    """Normalize one side of a ``diff --git`` header; ``None`` for /dev/null."""
    if token == _DEV_NULL:
        return None
    if token.startswith(("a/", "b/")):
        token = token[2:]
    return normalize_repo_path(token)


def _runs(numbers: list[int]) -> tuple[tuple[int, int], ...]:
    """Collapse sorted line numbers into inclusive contiguous ranges."""
    ranges: list[tuple[int, int]] = []
    for number in numbers:
        if ranges and number == ranges[-1][1] + 1:
            ranges[-1] = (ranges[-1][0], number)
        else:
            ranges.append((number, number))
    return tuple(ranges)


def _walk_hunk(
    lines: list[str], index: int, match: re.Match[str], draft: _Draft
) -> int:
    """Consume one hunk body starting after its header; return the next index.

    Counts from the hunk header bound the body, so ``---``/``+++`` lookalikes
    inside the hunk are treated as content rather than file headers.
    """
    old_line, old_left = _parse_hunk_range(match, "old")
    new_line, new_left = _parse_hunk_range(match, "new")
    added: list[int] = []
    removed: list[int] = []
    index += 1
    while index < len(lines) and (old_left > 0 or new_left > 0):
        line = lines[index]
        if line.startswith("\\"):
            index += 1
            continue
        if line.startswith("+"):
            added.append(new_line)
            new_line += 1
            new_left -= 1
        elif line.startswith("-"):
            removed.append(old_line)
            old_line += 1
            old_left -= 1
        elif line.startswith(" ") or line == "":
            old_line += 1
            new_line += 1
            old_left -= 1
            new_left -= 1
        else:
            raise DiffParseError(f"unexpected line in hunk: {line!r}")
        index += 1
    if old_left != 0 or new_left != 0:
        raise DiffParseError("hunk ended before its header counts were satisfied")
    draft.added.extend(_runs(added))
    draft.removed.extend(_runs(removed))
    return index


def parse_diff(diff_text: str) -> tuple[FileChange, ...]:
    """Parse a unified diff into :class:`FileChange` records sorted by path.

    Sorting key is ``(path, old_path or "")``.  A rename contributes one
    record with ``status == RENAMED``; a deletion contributes one record with
    ``status == DELETED`` and no new path.
    """
    if not isinstance(diff_text, str):
        raise TypeError("diff_text must be a string")

    lines = diff_text.splitlines()
    drafts: list[_Draft] = []
    current: _Draft | None = None
    index = 0
    while index < len(lines):
        line = lines[index]

        if line.startswith(_DIFF_GIT):
            raw_a, raw_b = _split_diff_git(line[len(_DIFF_GIT) :])
            current = _Draft(
                header_a=_header_path(_strip_ab(raw_a)),
                header_b=_header_path(_strip_ab(raw_b)) if raw_b else None,
            )
            drafts.append(current)
            index += 1
            continue

        if line.startswith("@@"):
            match = _HUNK_RE.match(line)
            if match is None:
                raise DiffParseError(f"malformed hunk header: {line!r}")
            if current is None:
                current = _Draft()
                drafts.append(current)
            index = _walk_hunk(lines, index, match, current)
            continue

        if line.startswith("--- "):
            if current is None or current.old_path is not None or current.new_path is not None:
                current = _Draft()
                drafts.append(current)
            # ``--- /dev/null`` marks a file created by this diff.
            current.old_path = _strip_side(line[4:])
            if _unquote(line[4:].split("\t", 1)[0].rstrip()) == _DEV_NULL:
                current.is_new = True
            index += 1
            continue

        if line.startswith("+++ "):
            if current is None:
                current = _Draft()
                drafts.append(current)
            current.new_path = _strip_side(line[4:])
            index += 1
            continue

        if current is not None:
            if line.startswith("new file mode"):
                current.is_new = True
            elif line.startswith("deleted file mode"):
                current.is_deleted = True
            elif line.startswith("rename from "):
                current.rename_from = normalize_repo_path(_unquote(line[len("rename from ") :]))
            elif line.startswith("rename to "):
                current.rename_to = normalize_repo_path(_unquote(line[len("rename to ") :]))
            elif line.startswith("GIT binary patch") or _BINARY_RE.match(line):
                current.is_binary = True

        index += 1

    changes = [change for change in (_finish(draft) for draft in drafts) if change is not None]
    return tuple(sorted(changes, key=lambda c: (c.path, c.old_path or "")))


def _strip_ab(token: str) -> str:
    """Unquote a raw ``diff --git`` token; prefix removal happens in ``_header_path``."""
    return _unquote(token)
