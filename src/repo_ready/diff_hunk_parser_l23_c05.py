"""Unified-diff parser that extracts per-file changes with exact line ranges.

The parser understands the unified-diff syntax emitted by Git: ``diff --git``
headers, ``new file``/``deleted file`` mode lines, ``rename from``/``rename to``
metadata, C-style quoted paths, ``/dev/null`` markers, ``Binary files ...
differ`` notices and ``GIT binary patch`` payloads.  Plain unified diffs that
start directly with ``---``/``+++`` headers are accepted as well.

Each file becomes a :class:`FileChange` with a status of ``added``,
``modified``, ``deleted`` or ``renamed``, its hunks, and merged inclusive
ranges of added (new-side) and removed (old-side) line numbers.

Every path is validated fail-closed: absolute paths and paths containing
``..`` segments raise :class:`DiffPathError` instead of being skipped.
"""

from __future__ import annotations

import codecs
import re
from dataclasses import dataclass

ADDED = "added"
MODIFIED = "modified"
DELETED = "deleted"
RENAMED = "renamed"

_DEV_NULL = "/dev/null"
_DIFF_GIT_PREFIX = "diff --git "
_HUNK_RE = re.compile(
    r"^@@ -(?P<old_start>\d+)(?:,(?P<old_count>\d+))? "
    r"\+(?P<new_start>\d+)(?:,(?P<new_count>\d+))? @@"
)
_BINARY_RE = re.compile(r"^Binary files (?P<old>.+) and (?P<new>.+) differ$")
_DRIVE_RE = re.compile(r"^[A-Za-z]:")


class DiffParseError(ValueError):
    """Raised when the diff text is structurally malformed."""


class DiffPathError(ValueError):
    """Raised when a diff names an absolute or repository-escaping path."""


@dataclass(frozen=True)
class Hunk:
    """One ``@@`` hunk with its old/new line spans."""

    old_start: int
    old_count: int
    new_start: int
    new_count: int


@dataclass(frozen=True)
class FileChange:
    """All changes recorded in the diff for a single file.

    ``path`` is the new-side path, except for deletions where it is the removed
    file.  ``old_path`` is the old-side path (``None`` for added files).
    ``added_ranges`` and ``removed_ranges`` are merged inclusive ``(first,
    last)`` line ranges on the new and old side respectively.
    """

    status: str
    path: str
    old_path: str | None
    hunks: tuple[Hunk, ...] = ()
    added_ranges: tuple[tuple[int, int], ...] = ()
    removed_ranges: tuple[tuple[int, int], ...] = ()
    binary: bool = False

    @property
    def paths(self) -> tuple[str, ...]:
        """Every distinct path this change touches, old side first."""
        if self.old_path is None or self.old_path == self.path:
            return (self.path,)
        return (self.old_path, self.path)


def validate_repo_path(path: str) -> str:
    """Return ``path`` as a normalised POSIX path or raise :class:`DiffPathError`."""
    if not path or "\x00" in path:
        raise DiffPathError(f"invalid path in diff: {path!r}")
    posix = path.replace("\\", "/")
    if posix.startswith("/") or _DRIVE_RE.match(posix):
        raise DiffPathError(f"absolute path in diff: {path!r}")
    segments = [segment for segment in posix.split("/") if segment not in ("", ".")]
    if ".." in segments:
        raise DiffPathError(f"path traversal in diff: {path!r}")
    if not segments:
        raise DiffPathError(f"invalid path in diff: {path!r}")
    return "/".join(segments)


def _unquote(raw: str) -> str:
    if len(raw) >= 2 and raw.startswith('"') and raw.endswith('"'):
        decoded, _ = codecs.escape_decode(raw[1:-1].encode("utf-8"))
        return decoded.decode("utf-8")
    return raw


def _header_path(raw: str) -> str | None:
    """Turn a ``---``/``+++`` header value into a repo path (``None`` = absent)."""
    value = raw.split("\t", 1)[0].rstrip()
    value = _unquote(value)
    if value == _DEV_NULL:
        return None
    if value.startswith(("a/", "b/")):
        value = value[2:]
    return validate_repo_path(value)


def _diff_git_paths(rest: str) -> tuple[str | None, str | None]:
    """Best-effort split of ``a/<old> b/<new>`` from a ``diff --git`` line."""
    if rest.startswith('"'):
        end = rest.find('"', 1)
        while end != -1 and rest[end - 1] == "\\":
            end = rest.find('"', end + 1)
        if end == -1:
            raise DiffParseError(f"unterminated quoted path: {rest!r}")
        old_raw, new_raw = rest[: end + 1], rest[end + 1 :].strip()
    else:
        # Unquoted paths may contain spaces; prefer the split with equal halves.
        candidates = [i for i in range(len(rest)) if rest.startswith(" b/", i)]
        if not candidates:
            return None, None
        split = candidates[0]
        for index in candidates:
            if rest[2:index] == rest[index + 3 :]:
                split = index
                break
        old_raw, new_raw = rest[:split], rest[split + 1 :]
    return _header_path(old_raw), _header_path(new_raw)


def _merge_lines(lines: list[int]) -> tuple[tuple[int, int], ...]:
    ranges: list[tuple[int, int]] = []
    for line in sorted(lines):
        if ranges and line == ranges[-1][1] + 1:
            ranges[-1] = (ranges[-1][0], line)
        elif not ranges or line > ranges[-1][1]:
            ranges.append((line, line))
    return tuple(ranges)


class _Section:
    def __init__(self, old: str | None = None, new: str | None = None) -> None:
        self.git_old = old
        self.git_new = new
        self.minus: str | None = None
        self.plus: str | None = None
        self.saw_minus = False
        self.saw_plus = False
        self.rename_from: str | None = None
        self.rename_to: str | None = None
        self.new_file = False
        self.deleted_file = False
        self.binary = False
        self.hunks: list[Hunk] = []
        self.added: list[int] = []
        self.removed: list[int] = []

    def build(self) -> FileChange:
        old = self.rename_from or (self.minus if self.saw_minus else self.git_old)
        new = self.rename_to or (self.plus if self.saw_plus else self.git_new)
        if self.saw_minus and self.minus is None:
            self.new_file = True
        if self.saw_plus and self.plus is None:
            self.deleted_file = True
        if self.new_file:
            status, path, old_path = ADDED, new, None
        elif self.deleted_file:
            status, path, old_path = DELETED, old, old
        elif old is not None and new is not None and old != new:
            status, path, old_path = RENAMED, new, old
        else:
            status, path, old_path = MODIFIED, new or old, old or new
        if path is None:
            raise DiffParseError("diff section does not name a file")
        return FileChange(
            status=status,
            path=path,
            old_path=old_path,
            hunks=tuple(self.hunks),
            added_ranges=_merge_lines(self.added),
            removed_ranges=_merge_lines(self.removed),
            binary=self.binary,
        )


def parse_unified_diff(text: str) -> list[FileChange]:
    """Parse unified-diff ``text`` into one :class:`FileChange` per file."""
    changes: list[FileChange] = []
    section: _Section | None = None
    old_left = new_left = 0
    old_line = new_line = 0
    in_binary_patch = False

    def flush() -> None:
        if section is not None:
            changes.append(section.build())

    for raw in text.splitlines():
        if old_left > 0 or new_left > 0:
            assert section is not None
            tag = raw[:1]
            if tag == "\\":
                continue
            if tag in (" ", ""):
                old_left, new_left = old_left - 1, new_left - 1
                old_line, new_line = old_line + 1, new_line + 1
            elif tag == "-":
                section.removed.append(old_line)
                old_left, old_line = old_left - 1, old_line + 1
            elif tag == "+":
                section.added.append(new_line)
                new_left, new_line = new_left - 1, new_line + 1
            else:
                raise DiffParseError(f"unexpected line inside hunk: {raw!r}")
            if old_left < 0 or new_left < 0:
                raise DiffParseError(f"hunk body exceeds header counts: {raw!r}")
            continue

        if raw.startswith(_DIFF_GIT_PREFIX):
            flush()
            section = _Section(*_diff_git_paths(raw[len(_DIFF_GIT_PREFIX) :]))
            in_binary_patch = False
            continue
        if in_binary_patch:
            continue
        if raw.startswith("--- ") and (section is None or section.saw_plus or section.hunks):
            flush()
            section = _Section()
        if section is None:
            continue
        if raw.startswith("--- "):
            section.minus, section.saw_minus = _header_path(raw[4:]), True
        elif raw.startswith("+++ "):
            section.plus, section.saw_plus = _header_path(raw[4:]), True
        elif raw.startswith("new file mode"):
            section.new_file = True
        elif raw.startswith("deleted file mode"):
            section.deleted_file = True
        elif raw.startswith("rename from "):
            section.rename_from = validate_repo_path(_unquote(raw[12:]))
        elif raw.startswith("rename to "):
            section.rename_to = validate_repo_path(_unquote(raw[10:]))
        elif raw == "GIT binary patch":
            section.binary = in_binary_patch = True
        elif match := _BINARY_RE.match(raw):
            section.binary = True
            old, new = _header_path(match["old"]), _header_path(match["new"])
            section.new_file = section.new_file or old is None
            section.deleted_file = section.deleted_file or new is None
        elif match := _HUNK_RE.match(raw):
            hunk = Hunk(
                old_start=int(match["old_start"]),
                old_count=int(match["old_count"] or 1),
                new_start=int(match["new_start"]),
                new_count=int(match["new_count"] or 1),
            )
            section.hunks.append(hunk)
            old_left, new_left = hunk.old_count, hunk.new_count
            old_line, new_line = hunk.old_start, hunk.new_start

    if old_left > 0 or new_left > 0:
        raise DiffParseError("diff ended inside a hunk")
    flush()
    return changes
