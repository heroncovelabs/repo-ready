"""Parse unified (``git diff``) output into per-file changes with exact line ranges.

``parse_unified_diff(text)`` reads injected diff text -- nothing is read from
disk -- and returns one :class:`FileChange` per file section, in diff order.

Recognised file sections
------------------------
- ``diff --git a/<old> b/<new>`` headers followed by git extended headers
  (``new file mode``, ``deleted file mode``, ``rename from``/``rename to``,
  ``copy from``/``copy to``, ``similarity index``, ``old mode``/``new mode``,
  ``index``);
- plain unified diffs that start directly with ``--- <old>`` / ``+++ <new>``;
- ``/dev/null`` on either side marks an added or deleted file;
- ``Binary files ... differ`` and ``GIT binary patch`` mark a binary change,
  which carries no hunks.

Each ``@@ -a,b +c,d @@`` hunk records its old and new ranges and the exact
old-side line numbers removed and new-side line numbers added.  Hunk bodies
are checked against their header counts; a mismatch raises
:class:`DiffParseError`.

Path safety
-----------
Every path is validated fail-closed: an absolute path (``/x``, ``\\x``,
``C:...``), a ``..`` segment, an empty path or a NUL byte raises
:class:`PathTraversalError`.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

__all__ = [
    "DiffParseError",
    "FileChange",
    "Hunk",
    "PathTraversalError",
    "parse_unified_diff",
    "validate_path",
]

ADDED = "added"
MODIFIED = "modified"
DELETED = "deleted"
RENAMED = "renamed"
COPIED = "copied"

_DEV_NULL = "/dev/null"
_HUNK_RE = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@(.*)$")
_DRIVE_RE = re.compile(r"^[A-Za-z]:")
_ESCAPES = {"n": "\n", "t": "\t", '"': '"', "\\": "\\", "a": "\a", "b": "\b",
            "f": "\f", "r": "\r", "v": "\v"}


class DiffParseError(ValueError):
    """The diff text is malformed."""


class PathTraversalError(ValueError):
    """A diff path is absolute or escapes the repository root."""


@dataclass(frozen=True)
class Hunk:
    """One ``@@`` hunk with exact old/new line numbers."""

    old_start: int
    old_count: int
    new_start: int
    new_count: int
    section: str = ""
    added_lines: tuple[int, ...] = ()
    deleted_lines: tuple[int, ...] = ()

    @property
    def old_range(self) -> tuple[int, int] | None:
        """Inclusive old-side ``(first, last)`` line range, or ``None`` if empty."""
        if self.old_count == 0:
            return None
        return (self.old_start, self.old_start + self.old_count - 1)

    @property
    def new_range(self) -> tuple[int, int] | None:
        """Inclusive new-side ``(first, last)`` line range, or ``None`` if empty."""
        if self.new_count == 0:
            return None
        return (self.new_start, self.new_start + self.new_count - 1)


@dataclass(frozen=True)
class FileChange:
    """One file section of a diff."""

    status: str
    old_path: str | None
    new_path: str | None
    hunks: tuple[Hunk, ...] = ()
    is_binary: bool = False
    old_mode: str | None = None
    new_mode: str | None = None
    similarity: int | None = None

    @property
    def path(self) -> str:
        """The path the change applies to: the new path unless the file was deleted."""
        return self.new_path if self.new_path is not None else self.old_path  # type: ignore[return-value]

    @property
    def paths(self) -> tuple[str, ...]:
        """Every distinct path touched (old path first for renames)."""
        out: list[str] = []
        for p in (self.old_path, self.new_path):
            if p is not None and p not in out:
                out.append(p)
        return tuple(out)

    @property
    def added_lines(self) -> tuple[int, ...]:
        return tuple(n for h in self.hunks for n in h.added_lines)

    @property
    def deleted_lines(self) -> tuple[int, ...]:
        return tuple(n for h in self.hunks for n in h.deleted_lines)


def validate_path(path: str) -> str:
    """Return ``path`` if it is a safe repository-relative path, else raise."""
    if not isinstance(path, str):
        raise TypeError("path must be a string")
    if path == "" or "\x00" in path:
        raise PathTraversalError(f"invalid path: {path!r}")
    if path.startswith(("/", "\\")) or _DRIVE_RE.match(path):
        raise PathTraversalError(f"absolute path rejected: {path!r}")
    for segment in re.split(r"[\\/]", path):
        if segment == "..":
            raise PathTraversalError(f"path traversal rejected: {path!r}")
    return path


def _unquote(token: str) -> str:
    if not (len(token) >= 2 and token.startswith('"') and token.endswith('"')):
        return token
    body = token[1:-1]
    out = bytearray()
    i = 0
    while i < len(body):
        ch = body[i]
        if ch == "\\" and i + 1 < len(body):
            nxt = body[i + 1]
            if nxt in "01234567" and re.match(r"[0-7]{3}", body[i + 1:i + 4]):
                out.append(int(body[i + 1:i + 4], 8))
                i += 4
                continue
            if nxt in _ESCAPES:
                out.extend(_ESCAPES[nxt].encode())
                i += 2
                continue
        out.extend(ch.encode())
        i += 1
    return out.decode("utf-8", errors="replace")


def _strip_prefix(raw: str, prefix: str) -> str | None:
    """Turn a ``---``/``+++``/header path token into a repository path."""
    token = raw.split("\t", 1)[0].rstrip("\r")
    token = _unquote(token)
    if token == _DEV_NULL:
        return None
    if token.startswith(prefix):
        token = token[len(prefix):]
    return validate_path(token)


def _split_git_header(rest: str) -> tuple[str | None, str | None]:
    """Split ``a/<old> b/<new>`` from a ``diff --git`` line."""
    rest = rest.rstrip("\r")
    if rest.startswith('"'):
        m = re.match(r'^("(?:[^"\\]|\\.)*")\s+(.*)$', rest)
        if not m:
            raise DiffParseError(f"malformed diff --git header: {rest!r}")
        return _strip_prefix(m.group(1), "a/"), _strip_prefix(m.group(2), "b/")
    if rest.endswith('"'):
        m = re.match(r'^(.*?)\s+("(?:[^"\\]|\\.)*")$', rest)
        if not m:
            raise DiffParseError(f"malformed diff --git header: {rest!r}")
        return _strip_prefix(m.group(1), "a/"), _strip_prefix(m.group(2), "b/")
    # Unquoted: prefer a split where both halves name the same file.
    candidates = [m.start() for m in re.finditer(r" b/", rest)]
    if not candidates or not rest.startswith("a/"):
        raise DiffParseError(f"malformed diff --git header: {rest!r}")
    for idx in candidates:
        if rest[2:idx] == rest[idx + 3:]:
            return _strip_prefix(rest[:idx], "a/"), _strip_prefix(rest[idx + 1:], "b/")
    idx = candidates[0]
    return _strip_prefix(rest[:idx], "a/"), _strip_prefix(rest[idx + 1:], "b/")


class _Builder:
    def __init__(self, old_path: str | None, new_path: str | None, git: bool) -> None:
        self.old_path = old_path
        self.new_path = new_path
        self.git = git
        self.new_file = False
        self.deleted_file = False
        self.renamed = False
        self.copied = False
        self.is_binary = False
        self.old_mode: str | None = None
        self.new_mode: str | None = None
        self.similarity: int | None = None
        self.hunks: list[Hunk] = []

    def build(self) -> FileChange:
        old_path, new_path = self.old_path, self.new_path
        if self.new_file:
            old_path = None
        if self.deleted_file:
            new_path = None
        if old_path is None and new_path is None:
            raise DiffParseError("file section names no path")
        if self.renamed:
            status = RENAMED
        elif self.copied:
            status = COPIED
        elif old_path is None:
            status = ADDED
        elif new_path is None:
            status = DELETED
        elif old_path != new_path:
            status = RENAMED
        else:
            status = MODIFIED
        return FileChange(
            status=status,
            old_path=old_path,
            new_path=new_path,
            hunks=tuple(self.hunks),
            is_binary=self.is_binary,
            old_mode=self.old_mode,
            new_mode=self.new_mode,
            similarity=self.similarity,
        )


def _parse_hunk(lines: list[str], i: int) -> tuple[Hunk, int]:
    m = _HUNK_RE.match(lines[i].rstrip("\r"))
    if not m:
        raise DiffParseError(f"malformed hunk header at line {i + 1}: {lines[i]!r}")
    old_start = int(m.group(1))
    old_count = int(m.group(2)) if m.group(2) is not None else 1
    new_start = int(m.group(3))
    new_count = int(m.group(4)) if m.group(4) is not None else 1
    section = m.group(5).strip()
    old_line = old_start if old_count else old_start + 1
    new_line = new_start if new_count else new_start + 1
    old_seen = new_seen = 0
    added: list[int] = []
    deleted: list[int] = []
    i += 1
    while (old_seen < old_count or new_seen < new_count) and i < len(lines):
        line = lines[i]
        tag = line[:1]
        if tag == "\\":  # "\ No newline at end of file"
            i += 1
            continue
        if tag == "+":
            added.append(new_line)
            new_line += 1
            new_seen += 1
        elif tag == "-":
            deleted.append(old_line)
            old_line += 1
            old_seen += 1
        elif tag == " " or line in ("", "\r"):
            old_line += 1
            new_line += 1
            old_seen += 1
            new_seen += 1
        else:
            break
        i += 1
    if old_seen != old_count or new_seen != new_count:
        raise DiffParseError(
            f"hunk -{old_start},{old_count} +{new_start},{new_count} body does not "
            f"match its header (saw {old_seen} old, {new_seen} new lines)"
        )
    while i < len(lines) and lines[i].startswith("\\"):
        i += 1
    hunk = Hunk(old_start, old_count, new_start, new_count, section,
                tuple(added), tuple(deleted))
    return hunk, i


def parse_unified_diff(text: str) -> list[FileChange]:
    """Parse ``text`` into a list of :class:`FileChange`, in diff order."""
    if not isinstance(text, str):
        raise TypeError("diff text must be a string")
    lines = text.split("\n")
    if lines and lines[-1] == "":
        lines.pop()
    changes: list[FileChange] = []
    current: _Builder | None = None
    i = 0

    def finish() -> None:
        nonlocal current
        if current is not None:
            changes.append(current.build())
            current = None

    while i < len(lines):
        line = lines[i].rstrip("\r")
        if line.startswith("diff --git "):
            finish()
            old, new = _split_git_header(line[len("diff --git "):])
            current = _Builder(old, new, git=True)
            i += 1
            continue
        if line.startswith("--- ") and i + 1 < len(lines) and lines[i + 1].startswith("+++ "):
            old = _strip_prefix(line[4:], "a/")
            new = _strip_prefix(lines[i + 1].rstrip("\r")[4:], "b/")
            if current is None or current.hunks or not current.git:
                finish()
                current = _Builder(old, new, git=False)
            else:
                if not current.renamed and not current.copied:
                    current.old_path, current.new_path = old, new
                if old is None:
                    current.new_file = True
                if new is None:
                    current.deleted_file = True
            i += 2
            continue
        if line.startswith("@@"):
            if current is None:
                raise DiffParseError(f"hunk outside a file section at line {i + 1}")
            hunk, i = _parse_hunk(lines, i)
            current.hunks.append(hunk)
            continue
        if current is not None and current.git and not current.hunks:
            if line.startswith("new file mode "):
                current.new_file = True
                current.new_mode = line[len("new file mode "):].strip()
            elif line.startswith("deleted file mode "):
                current.deleted_file = True
                current.old_mode = line[len("deleted file mode "):].strip()
            elif line.startswith("old mode "):
                current.old_mode = line[len("old mode "):].strip()
            elif line.startswith("new mode "):
                current.new_mode = line[len("new mode "):].strip()
            elif line.startswith("rename from "):
                current.renamed = True
                current.old_path = _strip_prefix(line[len("rename from "):], "")
            elif line.startswith("rename to "):
                current.renamed = True
                current.new_path = _strip_prefix(line[len("rename to "):], "")
            elif line.startswith("copy from "):
                current.copied = True
                current.old_path = _strip_prefix(line[len("copy from "):], "")
            elif line.startswith("copy to "):
                current.copied = True
                current.new_path = _strip_prefix(line[len("copy to "):], "")
            elif line.startswith(("similarity index ", "dissimilarity index ")):
                value = line.split()[-1].rstrip("%")
                if value.isdigit():
                    current.similarity = int(value)
            elif line.startswith("Binary files ") and line.endswith(" differ"):
                current.is_binary = True
            elif line == "GIT binary patch":
                current.is_binary = True
                i += 1
                while i < len(lines) and not lines[i].startswith("diff --git "):
                    i += 1
                continue
        elif line.startswith("Binary files ") and line.endswith(" differ"):
            m = re.match(r"^Binary files (.+) and (.+) differ$", line)
            if not m:
                raise DiffParseError(f"malformed binary marker: {line!r}")
            finish()
            current = _Builder(_strip_prefix(m.group(1), "a/"),
                               _strip_prefix(m.group(2), "b/"), git=False)
            current.is_binary = True
        i += 1
    finish()
    return changes
