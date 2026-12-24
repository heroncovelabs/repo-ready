"""Parse unified git diffs into per-file change records with hunk line ranges.

:func:`parse_diff` returns a tuple of :class:`FileChange` records sorted by
``path``.  Each record has a ``status`` (``added``, ``modified``, ``deleted``,
``renamed`` or ``binary``), the new-side ``path`` (for renames the destination,
for deletions the old path), an optional ``old_path`` (renames only), a
``binary`` flag and a tuple of :class:`LineRange` hunks on the new side.

Binary files and mode-only changes carry no hunks.  Paths that are absolute or
contain ``..`` segments raise :class:`UnsafePathError` (fail-closed).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

__all__ = [
    "FileChange",
    "LineRange",
    "UnsafePathError",
    "parse_diff",
    "normalize_repo_path",
]

STATUSES = ("added", "modified", "deleted", "renamed", "binary")

_DIFF_GIT_RE = re.compile(r"^diff --git (?P<a>\S+) (?P<b>\S+)$")
_HUNK_RE = re.compile(
    r"^@@ -(?P<old_start>\d+)(?:,(?P<old_count>\d+))? "
    r"\+(?P<new_start>\d+)(?:,(?P<new_count>\d+))? @@"
)


class UnsafePathError(ValueError):
    """Raised when a diff path is absolute or contains a ``..`` segment."""

    def __init__(self, path: str) -> None:
        self.path = path
        super().__init__(f"unsafe path rejected: {path!r}")


@dataclass(frozen=True)
class LineRange:
    """Inclusive 1-based line range ``start..end`` on the new side of a file."""

    start: int
    end: int

    def __post_init__(self) -> None:
        if self.start < 1:
            raise ValueError(f"line range start must be >= 1, got {self.start}")
        if self.end < self.start:
            raise ValueError(f"line range end {self.end} precedes start {self.start}")

    @property
    def length(self) -> int:
        return self.end - self.start + 1


@dataclass(frozen=True)
class FileChange:
    """One file's change: status, paths, binary flag and new-side hunks."""

    status: str
    path: str
    old_path: str | None = None
    binary: bool = False
    hunks: tuple[LineRange, ...] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        if self.status not in STATUSES:
            raise ValueError(f"unknown status {self.status!r}")


def normalize_repo_path(raw: str) -> str:
    """Return ``raw`` as a clean POSIX repo-relative path.

    Strips ``a/`` / ``b/`` git prefixes, ``./`` segments and duplicate slashes.
    Raises :class:`UnsafePathError` for empty, absolute, drive-letter or
    ``..``-containing paths.
    """
    if not isinstance(raw, str):
        raise TypeError("path must be a string")
    text = raw.strip().replace("\\", "/")
    if not text:
        raise UnsafePathError(raw)
    if text.startswith("/") or re.match(r"^[A-Za-z]:", text):
        raise UnsafePathError(raw)
    if text.startswith(("a/", "b/")):
        text = text[2:]
    parts = [part for part in text.split("/") if part not in ("", ".")]
    if any(part == ".." for part in text.split("/")):
        raise UnsafePathError(raw)
    if not parts:
        raise UnsafePathError(raw)
    return "/".join(parts)


def _unquote(token: str) -> str:
    """Strip git C-quoting for simple quoted paths (no octal decoding)."""
    if len(token) >= 2 and token.startswith('"') and token.endswith('"'):
        inner = token[1:-1]
        return inner.replace('\\"', '"').replace("\\\\", "\\")
    return token


def _strip_side(token: str) -> str | None:
    """Return the path of a ``---``/``+++`` side, or ``None`` for /dev/null."""
    token = _unquote(token.split("\t", 1)[0].rstrip())
    if token == "/dev/null":
        return None
    return token


def _new_hunk(line: str) -> LineRange | None:
    """Return the new-side range of a hunk header, or ``None`` if empty."""
    match = _HUNK_RE.match(line)
    if match is None:
        raise ValueError(f"malformed hunk header: {line!r}")
    start = int(match.group("new_start"))
    count = match.group("new_count")
    count = 1 if count is None else int(count)
    if count == 0:
        return None
    return LineRange(start, start + count - 1)


@dataclass
class _Draft:
    old: str | None = None
    new: str | None = None
    header_a: str | None = None
    header_b: str | None = None
    rename_from: str | None = None
    rename_to: str | None = None
    new_file: bool = False
    deleted_file: bool = False
    binary: bool = False
    hunks: list[LineRange] = field(default_factory=list)


def _finish(draft: _Draft) -> FileChange | None:
    """Convert a draft section into a :class:`FileChange` (or skip it)."""
    if draft.rename_to is not None:
        old = draft.rename_from or draft.old or draft.header_a
        return FileChange(
            status="renamed",
            path=normalize_repo_path(draft.rename_to),
            old_path=normalize_repo_path(old) if old else None,
            binary=draft.binary,
            hunks=tuple(draft.hunks),
        )
    if draft.deleted_file or (draft.new is None and draft.old is not None):
        path = draft.old or draft.header_a
        if path is None:
            return None
        return FileChange("deleted", normalize_repo_path(path), binary=draft.binary)
    path = draft.new or draft.header_b
    if path is None:
        return None
    # Binary files keep their added/modified status; the binary flag marks them.
    status = "added" if draft.new_file else "modified"
    return FileChange(
        status=status,
        path=normalize_repo_path(path),
        binary=draft.binary,
        hunks=tuple(draft.hunks),
    )


def _parse_diff_git_header(line: str) -> tuple[str | None, str | None]:
    """Return the (a, b) tokens of a ``diff --git`` line, unquoted."""
    rest = line[len("diff --git ") :].rstrip()
    if rest.startswith('"') and '" "' in rest:
        end = rest.index('" "') + 1
        return _unquote(rest[:end]), _unquote(rest[end + 1 :].strip())
    match = _DIFF_GIT_RE.match("diff --git " + rest)
    if match is not None:
        return match.group("a"), match.group("b")
    parts = rest.split(" ")
    if len(parts) == 2:
        return parts[0], parts[1]
    return None, None


def parse_diff(diff_text: str) -> tuple[FileChange, ...]:
    """Parse a git unified diff into :class:`FileChange` records sorted by path.

    Raises :class:`UnsafePathError` if any header path is unsafe, and
    :class:`ValueError` for a malformed hunk header or non-string input.
    An empty diff yields an empty tuple.
    """
    if not isinstance(diff_text, str):
        raise TypeError("diff_text must be a string")

    sections: list[_Draft] = []
    current: _Draft | None = None
    lines = diff_text.splitlines()
    index = 0
    while index < len(lines):
        line = lines[index]
        index += 1

        if line.startswith("diff --git "):
            header_a, header_b = _parse_diff_git_header(line)
            current = _Draft()
            current.header_a = _strip_prefix(header_a)
            current.header_b = _strip_prefix(header_b)
            sections.append(current)
            continue

        if current is None:
            continue

        if line.startswith("new file mode"):
            current.new_file = True
        elif line.startswith("deleted file mode"):
            current.deleted_file = True
        elif line.startswith("rename from "):
            current.rename_from = _unquote(line[len("rename from ") :].rstrip())
        elif line.startswith("rename to "):
            current.rename_to = _unquote(line[len("rename to ") :].rstrip())
        elif line.startswith("Binary files ") or line.startswith("GIT binary patch"):
            current.binary = True
        elif line.startswith("--- "):
            current.old = _strip_side(line[4:])
        elif line.startswith("+++ "):
            current.new = _strip_side(line[4:])
        elif line.startswith("@@"):
            # Consume the hunk body so that body lines are never read as headers.
            hunk = _new_hunk(line)
            if hunk is not None:
                current.hunks.append(hunk)
            match = _HUNK_RE.match(line)
            old_left = 1 if match.group("old_count") is None else int(match.group("old_count"))
            new_left = 1 if match.group("new_count") is None else int(match.group("new_count"))
            while index < len(lines) and (old_left > 0 or new_left > 0):
                body = lines[index]
                if body.startswith("\\"):
                    index += 1
                    continue
                if body.startswith("+"):
                    new_left -= 1
                elif body.startswith("-"):
                    old_left -= 1
                elif body.startswith(" ") or body == "":
                    old_left -= 1
                    new_left -= 1
                else:
                    break
                index += 1

    changes: list[FileChange] = []
    for draft in sections:
        change = _finish(draft)
        if change is not None:
            changes.append(change)
    return tuple(sorted(changes, key=lambda change: (change.path, change.status)))


def _strip_prefix(token: str | None) -> str | None:
    """Drop the git ``a/`` or ``b/`` side prefix from a header token."""
    if token is None:
        return None
    return token[2:] if token.startswith(("a/", "b/")) else token
