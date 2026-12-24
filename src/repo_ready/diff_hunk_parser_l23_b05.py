"""Parse git unified diffs into per-file change records with exact line ranges.

:func:`parse_diff` returns one :class:`FileChange` per file touched by the
diff, sorted by ``path``.  Each record carries its change ``kind``
(``added``, ``modified``, ``deleted`` or ``renamed``), the old and new paths,
whether the file is binary, and its hunks as :class:`LineRange` values.

Line ranges are 1-based and inclusive on the new side for added and modified
files (``start`` .. ``start + count - 1``) and on the old side for deleted
files.  A hunk with a zero count is reported as an empty range
(``count == 0``) positioned at the line *after which* the change applies.

Paths that are absolute, contain ``..`` segments, or are otherwise unsafe
raise :class:`PathTraversalError`; the parser fails closed rather than
silently dropping the file.  Malformed hunk headers raise :class:`DiffParseError`.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

__all__ = [
    "DiffParseError",
    "FileChange",
    "LineRange",
    "PathTraversalError",
    "parse_diff",
    "safe_repo_path",
]

KINDS = ("added", "modified", "deleted", "renamed")


class DiffParseError(ValueError):
    """Raised when a diff is malformed (bad hunk header or input type)."""


class PathTraversalError(DiffParseError):
    """Raised when a diff path is absolute or contains a ``..`` segment."""


@dataclass(frozen=True)
class LineRange:
    """A 1-based inclusive line range; ``count`` 0 means an insertion point."""

    start: int
    count: int

    @property
    def end(self) -> int:
        """Last line of the range (``start - 1`` when ``count`` is 0)."""
        return self.start + self.count - 1


@dataclass(frozen=True)
class FileChange:
    """One file's change record from a unified diff."""

    path: str
    kind: str
    old_path: str | None
    binary: bool = False
    old_ranges: tuple[LineRange, ...] = field(default_factory=tuple)
    new_ranges: tuple[LineRange, ...] = field(default_factory=tuple)


_HUNK_RE = re.compile(
    r"^@@ -(?P<os>\d+)(?:,(?P<oc>\d+))? \+(?P<ns>\d+)(?:,(?P<nc>\d+))? @@"
)
_DIFF_RE = re.compile(r"^diff --git (?P<a>\S+) (?P<b>\S+)$")


def safe_repo_path(raw: str) -> str:
    """Return ``raw`` as a normalized repo-relative POSIX path, or raise.

    Backslashes are treated as separators.  Empty paths, absolute paths
    (leading ``/`` or a drive letter) and any ``..`` segment raise
    :class:`PathTraversalError`.  ``.`` and empty segments are dropped.
    """
    if not isinstance(raw, str):
        raise DiffParseError("path must be a string")
    text = raw.replace("\\", "/")
    if not text.strip():
        raise PathTraversalError("empty path")
    if text.startswith("/") or re.match(r"^[A-Za-z]:", text):
        raise PathTraversalError(f"absolute path rejected: {raw!r}")
    parts = [part for part in text.split("/") if part not in ("", ".")]
    if ".." in parts:
        raise PathTraversalError(f"path traversal rejected: {raw!r}")
    if not parts:
        raise PathTraversalError(f"empty path: {raw!r}")
    return "/".join(parts)


def _strip_prefix(token: str) -> str:
    """Remove a git ``a/`` or ``b/`` side prefix and surrounding quotes."""
    if len(token) >= 2 and token[0] == '"' and token[-1] == '"':
        token = token[1:-1]
    if token.startswith(("a/", "b/")):
        token = token[2:]
    return token


def _header_path(token: str) -> str | None:
    """Return the path in a ``---``/``+++`` header, or ``None`` for /dev/null."""
    token = token.split("\t", 1)[0].rstrip()
    if token == "/dev/null":
        return None
    return safe_repo_path(_strip_prefix(token))


@dataclass
class _Builder:
    """Mutable state for one file while its section is being read."""

    old_path: str | None = None
    new_path: str | None = None
    diff_a: str | None = None
    diff_b: str | None = None
    kind: str | None = None
    binary: bool = False
    rename_from: str | None = None
    rename_to: str | None = None
    old_ranges: list[LineRange] = field(default_factory=list)
    new_ranges: list[LineRange] = field(default_factory=list)

    def finish(self) -> FileChange:
        new_side = self.new_path or self.rename_to
        old_side = self.old_path or self.rename_from
        if self.kind == "deleted" or new_side is None:
            path = old_side or _strip_prefix(self.diff_a or "")
            kind = "deleted"
            old_path = None
        else:
            path = new_side
            if self.rename_from or (
                old_side is not None and old_side != new_side
            ):
                kind = "renamed"
                old_path = old_side
            elif self.kind == "added" or old_side is None:
                kind = "added"
                old_path = None
            else:
                # old_path is only meaningful for renames; modified files keep path.
                kind = "modified"
                old_path = None
        return FileChange(
            path=path,
            kind=kind,
            old_path=old_path,
            binary=self.binary,
            old_ranges=tuple(self.old_ranges),
            new_ranges=tuple(self.new_ranges),
        )


def _finalize(builder: _Builder) -> FileChange:
    """Fill in paths that only the ``diff --git`` line supplies, then finish.

    Binary changes and mode-only changes have no ``---``/``+++`` headers, so
    their paths come from the ``a/`` and ``b/`` tokens of the git header.
    """
    diff_b = _strip_prefix(builder.diff_b) if builder.diff_b else None
    diff_a = _strip_prefix(builder.diff_a) if builder.diff_a else None
    if builder.kind != "deleted" and builder.new_path is None and builder.rename_to is None:
        if diff_b:
            builder.new_path = safe_repo_path(diff_b)
    if builder.kind == "deleted" and builder.old_path is None and builder.rename_from is None:
        if diff_a:
            builder.old_path = safe_repo_path(diff_a)
    if (
        builder.kind not in ("deleted", "added")
        and builder.old_path is None
        and builder.rename_from is None
        and diff_a
    ):
        builder.old_path = safe_repo_path(diff_a)
    return builder.finish()


def _parse_hunk_header(line: str) -> tuple[LineRange, LineRange, int, int]:
    """Return (old range, new range, old lines, new lines) for a hunk header."""
    match = _HUNK_RE.match(line)
    if match is None:
        raise DiffParseError(f"malformed hunk header: {line!r}")
    oc = 1 if match.group("oc") is None else int(match.group("oc"))
    nc = 1 if match.group("nc") is None else int(match.group("nc"))
    old = LineRange(int(match.group("os")), oc)
    new = LineRange(int(match.group("ns")), nc)
    return old, new, oc, nc


def parse_diff(diff_text: str) -> tuple[FileChange, ...]:
    """Parse a unified diff into :class:`FileChange` records sorted by path.

    Raises :class:`DiffParseError` for non-string input or malformed hunk
    headers, and :class:`PathTraversalError` for unsafe paths.  An empty diff
    yields an empty tuple.
    """
    if not isinstance(diff_text, str):
        raise DiffParseError("diff_text must be a string")

    builders: list[_Builder] = []
    current: _Builder | None = None
    lines = diff_text.splitlines()
    index = 0
    while index < len(lines):
        line = lines[index]
        match = _DIFF_RE.match(line)
        if line.startswith("diff --git "):
            current = _Builder()
            builders.append(current)
            if match is not None:
                current.diff_a, current.diff_b = match.group("a"), match.group("b")
            else:
                current.diff_a, current.diff_b = _split_git_header(line[len("diff --git "):])
            index += 1
            continue
        if _HUNK_RE.match(line):
            old, new, old_left, new_left = _parse_hunk_header(line)
            if current is None:
                current = _Builder()
                builders.append(current)
            current.old_ranges.append(old)
            current.new_ranges.append(new)
            index += 1
            # Skip the hunk body by counting lines, so header-looking text
            # inside a hunk is never mistaken for a file header.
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
        if line.startswith("@@"):
            raise DiffParseError(f"malformed hunk header: {line!r}")
        if line.startswith("--- "):
            if current is None or current.old_path is not None or current.new_path is not None:
                current = _Builder()
                builders.append(current)
            current.old_path = _header_path(line[4:])
            if current.old_path is None:
                current.kind = current.kind or "added"
            index += 1
            continue
        if line.startswith("+++ "):
            if current is None or current.new_path is not None:
                current = _Builder()
                builders.append(current)
            current.new_path = _header_path(line[4:])
            if current.new_path is None:
                current.kind = "deleted"
            index += 1
            continue
        if current is not None:
            if line.startswith("new file mode"):
                current.kind = "added"
            elif line.startswith("deleted file mode"):
                current.kind = "deleted"
            elif line.startswith("rename from "):
                current.rename_from = safe_repo_path(_strip_prefix(line[len("rename from "):].strip()))
            elif line.startswith("rename to "):
                current.rename_to = safe_repo_path(_strip_prefix(line[len("rename to "):].strip()))
            elif line.startswith("Binary files ") or line.startswith("GIT binary patch"):
                current.binary = True
        index += 1

    changes = [_finalize(builder) for builder in builders]
    return tuple(sorted(changes, key=lambda change: (change.path, change.kind)))


def _split_git_header(rest: str) -> tuple[str | None, str | None]:
    """Split unquoted ``a/x b/x`` git header text into its two tokens."""
    parts = rest.split()
    if len(parts) == 2:
        return parts[0], parts[1]
    if parts:
        return parts[0], parts[-1]
    return None, None
