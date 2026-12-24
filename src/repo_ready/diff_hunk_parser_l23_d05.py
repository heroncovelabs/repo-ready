"""Parse unified diffs into per-file change records with exact line ranges.

:func:`parse_diff` returns a tuple of :class:`FileDiff` records sorted by
``path``.  Each record has a change ``kind`` of ``"added"``, ``"modified"``,
``"deleted"`` or ``"renamed"``, the repo-relative ``path`` (the destination for
renames), the ``old_path`` for renames, a ``binary`` flag and a tuple of
:class:`Hunk` ranges on the new side (``new_start``/``new_count``) and old side
(``old_start``/``old_count``).

Binary files (``Binary files ... differ`` or ``GIT binary patch``) carry no
hunks.  Header lines such as ``index``, ``similarity index`` and mode lines are
skipped.  Any path that is absolute, contains a ``..`` segment or is empty
raises :class:`UnsafePathError`; malformed hunk headers raise
:class:`DiffParseError`.  Failing closed on unsafe paths is deliberate: a
change-impact result must never be computed from a path that escapes the
repository.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

__all__ = [
    "DiffParseError",
    "FileDiff",
    "Hunk",
    "UnsafePathError",
    "parse_diff",
]

KINDS = ("added", "modified", "deleted", "renamed")

_HUNK_RE = re.compile(
    r"^@@ -(?P<os>\d+)(?:,(?P<oc>\d+))? \+(?P<ns>\d+)(?:,(?P<nc>\d+))? @@"
)
_DIFF_RE = re.compile(r"^diff --git (?P<a>\S+) (?P<b>\S+)$")


class DiffParseError(ValueError):
    """Raised when diff text is structurally malformed."""


class UnsafePathError(ValueError):
    """Raised when a diff path is absolute, empty or contains ``..``."""


@dataclass(frozen=True)
class Hunk:
    """One hunk: 1-based start line and line count on each side."""

    old_start: int
    old_count: int
    new_start: int
    new_count: int


@dataclass(frozen=True)
class FileDiff:
    """Change record for one file in the diff."""

    kind: str
    path: str
    old_path: str | None = None
    binary: bool = False
    hunks: tuple[Hunk, ...] = field(default_factory=tuple)


@dataclass
class _Pending:
    """Mutable state while a file section is being read."""

    old: str | None = None
    new: str | None = None
    kind: str | None = None
    rename_from: str | None = None
    rename_to: str | None = None
    binary: bool = False
    hunks: list[Hunk] = field(default_factory=list)


def _check_path(raw: str) -> str:
    """Return ``raw`` if it is a safe relative path, else raise."""
    if raw is None or raw == "":
        raise UnsafePathError("empty path in diff")
    if raw.startswith("/") or re.match(r"^[A-Za-z]:[\\/]", raw) or raw.startswith("\\"):
        raise UnsafePathError(f"absolute path rejected: {raw!r}")
    parts = raw.replace("\\", "/").split("/")
    if ".." in parts:
        raise UnsafePathError(f"path traversal rejected: {raw!r}")
    cleaned = "/".join(p for p in parts if p not in ("", "."))
    if not cleaned:
        raise UnsafePathError(f"empty path in diff: {raw!r}")
    return cleaned


def _strip_prefix(raw: str) -> str | None:
    """Strip a/ or b/ and return None for /dev/null."""
    if raw == "/dev/null":
        return None
    if raw.startswith(("a/", "b/")):
        return raw[2:]
    return raw


def _finish(pending: _Pending, out: list[FileDiff]) -> None:
    """Convert a pending section into a FileDiff and append it to ``out``."""
    if pending.kind is None and pending.old is None and pending.new is None:
        return
    kind = pending.kind
    if kind is None:
        if pending.old is None:
            kind = "added"
        elif pending.new is None:
            kind = "deleted"
        else:
            kind = "modified"
    if kind == "renamed":
        path = pending.rename_to
        old_path = pending.rename_from
    elif kind == "deleted":
        path = pending.old
        old_path = None
    else:
        path = pending.new if pending.new is not None else pending.old
        old_path = None
    if path is None:
        return
    out.append(
        FileDiff(
            kind=kind,
            path=path,
            old_path=old_path,
            binary=pending.binary,
            hunks=tuple(pending.hunks),
        )
    )


def parse_diff(text: str) -> tuple[FileDiff, ...]:
    """Parse unified diff ``text`` into records sorted by path.

    Raises :class:`UnsafePathError` for absolute or traversal paths and
    :class:`DiffParseError` for a malformed hunk header or non-string input.
    """
    if not isinstance(text, str):
        raise DiffParseError("diff text must be a string")

    out: list[FileDiff] = []
    pending: _Pending | None = None
    lines = text.splitlines()
    index = 0
    while index < len(lines):
        line = lines[index]
        index += 1

        m = _DIFF_RE.match(line)
        if m:
            if pending is not None:
                _finish(pending, out)
            pending = _Pending()
            pending.old = _strip_prefix(m.group("a"))
            pending.new = _strip_prefix(m.group("b"))
            if pending.old is not None:
                pending.old = _check_path(pending.old)
            if pending.new is not None:
                pending.new = _check_path(pending.new)
            continue

        if pending is None:
            # Plain "---/+++" diffs without a git header are not supported
            # here; lines outside a section are ignored.
            continue

        if line.startswith("new file mode"):
            pending.kind = "added"
        elif line.startswith("deleted file mode"):
            pending.kind = "deleted"
        elif line.startswith("rename from "):
            pending.kind = "renamed"
            pending.rename_from = _check_path(line[len("rename from ") :].strip())
        elif line.startswith("rename to "):
            pending.kind = "renamed"
            pending.rename_to = _check_path(line[len("rename to ") :].strip())
        elif line.startswith("Binary files ") or line.startswith("GIT binary patch"):
            pending.binary = True
        elif line.startswith("--- "):
            raw = line[4:].split("\t", 1)[0].strip()
            pending.old = None if raw == "/dev/null" else _check_path(_strip_prefix(raw))
            if raw == "/dev/null":
                pending.old = None
        elif line.startswith("+++ "):
            raw = line[4:].split("\t", 1)[0].strip()
            pending.new = None if raw == "/dev/null" else _check_path(_strip_prefix(raw))
        elif line.startswith("@@"):
            hm = _HUNK_RE.match(line)
            if hm is None:
                raise DiffParseError(f"malformed hunk header: {line!r}")
            old_count = int(hm.group("oc")) if hm.group("oc") is not None else 1
            new_count = int(hm.group("nc")) if hm.group("nc") is not None else 1
            pending.hunks.append(
                Hunk(
                    old_start=int(hm.group("os")),
                    old_count=old_count,
                    new_start=int(hm.group("ns")),
                    new_count=new_count,
                )
            )
            # Skip the hunk body so that content lines starting with
            # "diff --git" or "---" are never read as headers.
            remaining_old = old_count
            remaining_new = new_count
            while index < len(lines) and (remaining_old > 0 or remaining_new > 0):
                body = lines[index]
                if body.startswith("\\"):
                    index += 1
                    continue
                if body.startswith("+"):
                    remaining_new -= 1
                elif body.startswith("-"):
                    remaining_old -= 1
                elif body.startswith(" ") or body == "":
                    remaining_old -= 1
                    remaining_new -= 1
                else:
                    break
                index += 1

    if pending is not None:
        _finish(pending, out)
    out.sort(key=lambda record: (record.path, record.kind))
    return tuple(out)
