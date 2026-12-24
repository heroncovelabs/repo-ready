"""Parse git unified diffs into per-file change records with exact line ranges.

:func:`parse_diff` returns a tuple of :class:`FileChange` objects sorted by
``path``.  Each record carries a change ``kind`` (``added``, ``modified``,
``deleted`` or ``renamed``), the old and new repo-relative paths, a ``binary``
flag and the hunks of the file as :class:`LineRange` pairs.

Paths are validated fail-closed: an absolute path or any ``..`` segment raises
:class:`UnsafePathError`.  Malformed diff structure raises :class:`DiffParseError`.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

__all__ = [
    "ADDED",
    "DELETED",
    "DiffParseError",
    "FileChange",
    "LineRange",
    "MODIFIED",
    "RENAMED",
    "UnsafePathError",
    "parse_diff",
    "validate_repo_path",
]

ADDED = "added"
MODIFIED = "modified"
DELETED = "deleted"
RENAMED = "renamed"

_DEV_NULL = "/dev/null"
_HUNK_RE = re.compile(
    r"^@@ -(?P<old_start>\d+)(?:,(?P<old_count>\d+))? "
    r"\+(?P<new_start>\d+)(?:,(?P<new_count>\d+))? @@"
)
_DIFF_GIT_RE = re.compile(r"^diff --git (?P<a>\S+) (?P<b>\S+)\s*$")


class DiffParseError(ValueError):
    """Raised when the diff text is structurally malformed."""


class UnsafePathError(ValueError):
    """Raised for absolute paths or paths containing ``..`` segments."""


@dataclass(frozen=True)
class LineRange:
    """A hunk range: ``start`` line number and ``count`` lines (1-based)."""

    start: int
    count: int

    @property
    def end(self) -> int:
        """Last line of the range (inclusive); ``start - 1`` when empty."""
        return self.start + self.count - 1


@dataclass(frozen=True)
class FileChange:
    """Change record for one file in a diff.

    ``old_path`` is ``None`` for added files and ``new_path`` is ``None`` for
    deleted files.  ``old_ranges``/``new_ranges`` hold the hunk line ranges on
    each side.
    """

    kind: str
    path: str
    old_path: str | None
    new_path: str | None
    binary: bool = False
    old_ranges: tuple[LineRange, ...] = ()
    new_ranges: tuple[LineRange, ...] = ()


def validate_repo_path(raw: str) -> str:
    """Return ``raw`` normalised to a POSIX repo-relative path, or raise.

    Backslashes are treated as separators.  ``.`` and empty segments are
    dropped.  Absolute paths (leading ``/`` or a drive letter) and any ``..``
    segment raise :class:`UnsafePathError`.
    """
    if not isinstance(raw, str):
        raise TypeError("path must be a string")
    text = raw.replace("\\", "/")
    if not text.strip():
        raise UnsafePathError("path must be non-empty")
    if text.startswith("/") or re.match(r"^[A-Za-z]:", text):
        raise UnsafePathError(f"absolute path rejected: {raw!r}")
    parts = text.split("/")
    if ".." in parts:
        raise UnsafePathError(f"path traversal rejected: {raw!r}")
    normalized = "/".join(part for part in parts if part not in ("", "."))
    if not normalized:
        raise UnsafePathError(f"path has no components: {raw!r}")
    return normalized


def _strip_prefix(token: str) -> str:
    if token.startswith(("a/", "b/")):
        return token[2:]
    return token


def _unquote(token: str) -> str:
    """Decode a simple C-style quoted git path (no octal handling needed)."""
    if len(token) >= 2 and token.startswith('"') and token.endswith('"'):
        body = token[1:-1]
        return body.replace('\\"', '"').replace("\\\\", "\\").replace("\\t", "\t")
    return token


@dataclass
class _Builder:
    """Mutable state for one file section while scanning the diff."""

    old_path: str | None = None
    new_path: str | None = None
    diff_a: str | None = None
    diff_b: str | None = None
    rename_from: str | None = None
    rename_to: str | None = None
    is_new: bool = False
    is_deleted: bool = False
    old_seen: bool = False
    binary: bool = False
    old_ranges: list[LineRange] = field(default_factory=list)
    new_ranges: list[LineRange] = field(default_factory=list)


def _safe_or_none(raw: str | None) -> str | None:
    """Validate a path token; ``None`` passes through, unsafe paths raise."""
    if raw is None:
        return None
    return validate_repo_path(raw)


def _finish(section: _Builder) -> FileChange | None:
    """Turn a scanned section into a :class:`FileChange`, or ``None``."""
    old_path = section.old_path
    new_path = section.new_path
    if section.rename_from is not None or section.rename_to is not None:
        if section.rename_from is None or section.rename_to is None:
            raise DiffParseError("rename metadata is incomplete")
        return FileChange(
            kind=RENAMED,
            path=section.rename_to,
            old_path=section.rename_from,
            new_path=section.rename_to,
            binary=section.binary,
            old_ranges=tuple(section.old_ranges),
            new_ranges=tuple(section.new_ranges),
        )
    if old_path is None and new_path is None:
        old_path = section.diff_a
        new_path = section.diff_b
    if section.is_deleted or new_path is None and old_path is not None:
        if old_path is None:
            return None
        return FileChange(
            kind=DELETED,
            path=old_path,
            old_path=old_path,
            new_path=None,
            binary=section.binary,
            old_ranges=tuple(section.old_ranges),
            new_ranges=tuple(section.new_ranges),
        )
    if new_path is None:
        return None
    kind = ADDED if section.is_new or old_path is None else MODIFIED
    return FileChange(
        kind=kind,
        path=new_path,
        old_path=None if kind == ADDED else old_path,
        new_path=new_path,
        binary=section.binary,
        old_ranges=tuple(section.old_ranges),
        new_ranges=tuple(section.new_ranges),
    )


def _set_header_path(section: _Builder, side: str, raw: str) -> None:
    token = _unquote(raw.split("\t", 1)[0].strip())
    if token == _DEV_NULL:
        if side == "old":
            section.is_new = True
            section.old_path = None
        else:
            section.is_deleted = True
            section.new_path = None
        return
    path = _strip_prefix(token)
    if side == "old":
        section.old_path = _safe_or_none(path)
    else:
        section.new_path = _safe_or_none(path)


def parse_diff(text: str) -> tuple[FileChange, ...]:
    """Parse unified diff ``text`` into :class:`FileChange` records.

    Results are sorted by ``path`` then ``kind``.  Hunk line ranges are taken
    from the ``@@`` headers.  Binary files are flagged and carry no ranges.
    Empty input yields an empty tuple.
    """
    if not isinstance(text, str):
        raise TypeError("diff text must be a string")
    changes: list[FileChange] = []
    section: _Builder | None = None

    def flush() -> None:
        if section is not None:
            change = _finish(section)
            if change is not None:
                changes.append(change)

    lines = text.splitlines()
    index = 0
    while index < len(lines):
        line = lines[index]
        match_git = _DIFF_GIT_RE.match(line)
        if line.startswith("diff --git "):
            flush()
            section = _Builder()
            if match_git is not None:
                section.diff_a = validate_repo_path(_strip_prefix(_unquote(match_git.group("a"))))
                section.diff_b = validate_repo_path(_strip_prefix(_unquote(match_git.group("b"))))
            else:
                parts = line[len("diff --git "):].split()
                if len(parts) < 2:
                    raise DiffParseError(f"malformed diff header: {line!r}")
                section.diff_a = validate_repo_path(_strip_prefix(_unquote(parts[0])))
                section.diff_b = validate_repo_path(_strip_prefix(_unquote(parts[-1])))
            index += 1
            continue
        if section is None:
            # Plain unified diffs (no "diff --git" header) start a section at ---/+++.
            if not line.startswith(("--- ", "+++ ")):
                index += 1
                continue
            section = _Builder()
        if line.startswith("--- ") and section.old_seen:
            # A second "---" without a "diff --git" header begins a new file.
            flush()
            section = _Builder()
        if line.startswith("rename from "):
            section.rename_from = validate_repo_path(_unquote(line[len("rename from "):].strip()))
        elif line.startswith("rename to "):
            section.rename_to = validate_repo_path(_unquote(line[len("rename to "):].strip()))
        elif line.startswith("new file mode"):
            section.is_new = True
        elif line.startswith("deleted file mode"):
            section.is_deleted = True
        elif line.startswith("Binary files ") or line.startswith("GIT binary patch"):
            section.binary = True
        elif line.startswith("--- "):
            section.old_seen = True
            _set_header_path(section, "old", line[4:])
        elif line.startswith("+++ "):
            _set_header_path(section, "new", line[4:])
        else:
            hunk = _HUNK_RE.match(line)
            if hunk is not None:
                old_count = int(hunk.group("old_count")) if hunk.group("old_count") is not None else 1
                new_count = int(hunk.group("new_count")) if hunk.group("new_count") is not None else 1
                old_start = int(hunk.group("old_start"))
                new_start = int(hunk.group("new_start"))
                section.old_ranges.append(LineRange(old_start, old_count))
                section.new_ranges.append(LineRange(new_start, new_count))
                # Skip the hunk body so header-like lines inside it are not parsed.
                old_left, new_left = old_count, new_count
                index += 1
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
                continue
        index += 1
    flush()
    return tuple(sorted(changes, key=lambda change: (change.path, change.kind)))
