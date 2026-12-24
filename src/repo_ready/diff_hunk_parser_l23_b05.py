"""Parse git unified diffs into per-file change records with hunk line ranges.

:func:`parse_diff` returns one :class:`FileChange` per file section, sorted by
the new-side path (old-side path for deletions).  Each change has a ``kind``
of ``"added"``, ``"modified"``, ``"deleted"`` or ``"renamed"``, the repository
relative POSIX paths on both sides, a ``binary`` flag and a tuple of
:class:`HunkRange` values giving the changed line ranges on the new side.

Binary sections and ``diff --git`` header-only sections (mode changes, pure
renames) are parsed without hunks.  Any path that is absolute or contains a
``..`` segment raises :class:`UnsafePathError` (fail-closed) instead of being
dropped silently.  Malformed hunk headers raise :class:`DiffParseError`.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

__all__ = [
    "DiffParseError",
    "FileChange",
    "HunkRange",
    "UnsafePathError",
    "parse_diff",
    "validate_repo_path",
]

KINDS = ("added", "modified", "deleted", "renamed")

_HUNK_RE = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")
_DIFF_GIT_RE = re.compile(r"^diff --git (?:\"?a/(.*?)\"?) (?:\"?b/(.*?)\"?)$")


class DiffParseError(ValueError):
    """Raised when the diff text is structurally malformed."""


class UnsafePathError(ValueError):
    """Raised when a diff path is absolute or escapes the repository."""


@dataclass(frozen=True)
class HunkRange:
    """A changed range on the new side: ``start`` line, ``count`` lines.

    ``count`` of zero means a pure deletion point (no new lines).
    """

    start: int
    count: int

    @property
    def end(self) -> int:
        """Last affected new-side line (inclusive); ``start - 1`` if empty."""
        return self.start + self.count - 1


@dataclass(frozen=True)
class FileChange:
    """One file section of a diff."""

    kind: str
    path: str
    old_path: str | None
    binary: bool = False
    hunks: tuple[HunkRange, ...] = field(default=())


def validate_repo_path(raw: str) -> str:
    """Return ``raw`` as a normalized repo-relative POSIX path or raise.

    Backslashes are treated as separators.  Empty paths, absolute paths
    (leading ``/`` or a drive letter) and any ``..`` segment raise
    :class:`UnsafePathError`.  ``.`` segments and duplicate slashes are removed.
    """
    if not isinstance(raw, str):
        raise TypeError("path must be a string")
    text = raw.replace("\\", "/")
    if not text.strip():
        raise UnsafePathError("empty path")
    if text.startswith("/") or re.match(r"^[A-Za-z]:", text):
        raise UnsafePathError(f"absolute path not allowed: {raw!r}")
    parts = text.split("/")
    if any(part == ".." for part in parts):
        raise UnsafePathError(f"path traversal not allowed: {raw!r}")
    normalized = "/".join(part for part in parts if part not in ("", "."))
    if not normalized:
        raise UnsafePathError(f"empty path: {raw!r}")
    return normalized


def _strip_quotes(token: str) -> str:
    if len(token) >= 2 and token.startswith('"') and token.endswith('"'):
        return token[1:-1]
    return token


def _header_path(token: str) -> str | None:
    """Return the path from a ``---``/``+++`` token, or None for /dev/null."""
    token = _strip_quotes(token.split("\t", 1)[0].rstrip())
    if token == "/dev/null":
        return None
    if token.startswith(("a/", "b/")):
        token = token[2:]
    return validate_repo_path(token)


def _split_diff_git(rest: str) -> tuple[str, str]:
    """Split the text after ``diff --git`` into raw a/ and b/ paths."""
    rest = rest.rstrip()
    match = _DIFF_GIT_RE.match("diff --git " + rest)
    if match:
        return match.group(1), match.group(2)
    # Unquoted paths containing spaces: split where the b/ side repeats a/.
    half = len(rest) // 2
    if len(rest) % 2 == 1 and rest[half] == " " and rest[:half] == rest[half + 1 :]:
        return rest[2:half], rest[half + 3 :]
    parts = rest.split(" ")
    if len(parts) == 2:
        return parts[0], parts[1]
    raise DiffParseError(f"cannot parse diff --git header: {rest!r}")


def _strip_prefix(raw: str) -> str:
    raw = _strip_quotes(raw)
    if raw.startswith(("a/", "b/")):
        raw = raw[2:]
    return raw


def _safe(raw: str) -> str:
    return validate_repo_path(raw)


@dataclass
class _Section:
    """Mutable accumulator for one file section while parsing."""

    a_raw: str
    b_raw: str
    old: str | None = None
    new: str | None = None
    new_file: bool = False
    deleted: bool = False
    rename_from: str | None = None
    rename_to: str | None = None
    binary: bool = False
    hunks: list[HunkRange] = field(default_factory=list)


def _finish(section: _Section) -> FileChange:
    a_path = _safe(_strip_prefix(section.a_raw))
    b_path = _safe(_strip_prefix(section.b_raw))
    if section.rename_from is not None or section.rename_to is not None:
        old = _safe(section.rename_from) if section.rename_from else a_path
        new = _safe(section.rename_to) if section.rename_to else b_path
        return FileChange("renamed", new, old, section.binary, tuple(section.hunks))
    if section.deleted:
        return FileChange("deleted", a_path, a_path, section.binary, tuple(section.hunks))
    if section.new_file:
        return FileChange("added", b_path, None, section.binary, tuple(section.hunks))
    return FileChange("modified", b_path, a_path, section.binary, tuple(section.hunks))


def _parse_hunk_header(line: str) -> HunkRange:
    match = _HUNK_RE.match(line)
    if match is None:
        raise DiffParseError(f"malformed hunk header: {line!r}")
    new_start = int(match.group(3))
    new_count = int(match.group(4)) if match.group(4) is not None else 1
    if new_count == 0:
        # "+N,0" means the change sits after line N; no new lines are covered.
        return HunkRange(start=new_start + 1, count=0)
    return HunkRange(start=new_start, count=new_count)


def _skip_hunk_body(lines: list[str], index: int, header: str) -> int:
    """Consume hunk body lines using the counts in ``header``."""
    match = _HUNK_RE.match(header)
    if match is None:
        raise DiffParseError(f"malformed hunk header: {header!r}")
    old_left = int(match.group(2)) if match.group(2) is not None else 1
    new_left = int(match.group(4)) if match.group(4) is not None else 1
    while index < len(lines) and (old_left > 0 or new_left > 0):
        line = lines[index]
        if line.startswith("\\"):
            index += 1
            continue
        if line.startswith("+"):
            new_left -= 1
        elif line.startswith("-"):
            old_left -= 1
        elif line.startswith(" ") or line == "":
            old_left -= 1
            new_left -= 1
        else:
            break
        if old_left < 0 or new_left < 0:
            raise DiffParseError(f"hunk body does not match header: {header!r}")
        index += 1
    if old_left > 0 or new_left > 0:
        raise DiffParseError(f"truncated hunk: {header!r}")
    return index


def parse_diff(diff_text: str) -> tuple[FileChange, ...]:
    """Parse ``diff_text`` into sorted :class:`FileChange` records.

    Results are sorted by ``(path, old_path or "")``.  Raises
    :class:`DiffParseError` for malformed structure and
    :class:`UnsafePathError` for absolute or traversal paths.
    """
    if not isinstance(diff_text, str):
        raise TypeError("diff_text must be a string")

    lines = diff_text.splitlines()
    sections: list[_Section] = []
    current: _Section | None = None
    index = 0
    while index < len(lines):
        line = lines[index]
        if line.startswith("diff --git "):
            a_raw, b_raw = _split_diff_git(line[len("diff --git ") :])
            current = _Section(a_raw=a_raw, b_raw=b_raw)
            sections.append(current)
            index += 1
            continue
        if current is None:
            index += 1
            continue
        if line.startswith("new file mode"):
            current.new_file = True
        elif line.startswith("deleted file mode"):
            current.deleted = True
        elif line.startswith("rename from "):
            current.rename_from = _strip_quotes(line[len("rename from ") :].rstrip())
        elif line.startswith("rename to "):
            current.rename_to = _strip_quotes(line[len("rename to ") :].rstrip())
        elif line.startswith("Binary files ") or line.startswith("GIT binary patch"):
            current.binary = True
        elif line.startswith("--- "):
            current.old = _header_path(line[4:])
            if current.old is None:
                current.new_file = True
        elif line.startswith("+++ "):
            current.new = _header_path(line[4:])
            if current.new is None:
                current.deleted = True
        elif _HUNK_RE.match(line):
            current.hunks.append(_parse_hunk_header(line))
            index = _skip_hunk_body(lines, index + 1, line)
            continue
        index += 1

    changes = [_finish(section) for section in sections]
    changes.sort(key=lambda change: (change.path, change.old_path or ""))
    return tuple(changes)
