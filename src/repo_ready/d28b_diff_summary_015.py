"""Unified-diff summary: per-file and per-extension added/removed line counts.

Stdlib-only and deterministic.  The parser understands the unified-diff syntax
emitted by Git and by ``diff -u``:

* ``diff --git a/X b/Y`` headers (paths are taken from ``---``/``+++`` when
  present, otherwise from the ``diff --git`` line);
* ``---`` / ``+++`` file headers, optional ``\\t<timestamp>`` suffixes and
  ``/dev/null`` markers for added and deleted files;
* extended header lines (``index``, mode, ``rename``/``copy``, similarity);
* ``@@ -a,b +c,d @@`` hunks whose body is validated against the declared
  line counts, and ``\\ No newline at end of file`` markers.

Results are sorted by path (files) and by extension (totals), so identical
input always yields identical output.  Malformed input raises :class:`DiffError`;
wrong argument types raise :class:`TypeError`.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

__all__ = [
    "DiffError",
    "FileDiff",
    "ExtensionTotals",
    "DiffSummary",
    "extension_of",
    "parse_file_diffs",
    "diff_summary",
]

_DIFF_GIT = "diff --git "
_DEV_NULL = "/dev/null"
_HUNK_RE = re.compile(
    r"^@@ -(?P<old_start>\d+)(?:,(?P<old_count>\d+))? "
    r"\+(?P<new_start>\d+)(?:,(?P<new_count>\d+))? @@(?:[ ].*)?$"
)
_METADATA_PREFIXES = (
    "index ",
    "old mode ",
    "new mode ",
    "new file mode ",
    "deleted file mode ",
    "similarity index ",
    "dissimilarity index ",
    "rename from ",
    "rename to ",
    "copy from ",
    "copy to ",
    "Binary files ",
)


class DiffError(ValueError):
    """Raised when diff text is malformed or contains an unsafe path."""


@dataclass(frozen=True, slots=True)
class FileDiff:
    """Line counts for one file section of a unified diff.

    ``old_path``/``new_path`` are repository-relative POSIX paths with the
    ``a/``/``b/`` prefixes removed, or ``None`` when the side is ``/dev/null``.
    ``path`` is the new path, or the old path for deleted files.
    """

    old_path: str | None
    new_path: str | None
    added: int
    removed: int

    @property
    def path(self) -> str:
        if self.new_path is not None:
            return self.new_path
        assert self.old_path is not None  # guaranteed by the parser
        return self.old_path

    @property
    def extension(self) -> str:
        return extension_of(self.path)


@dataclass(frozen=True, slots=True)
class ExtensionTotals:
    """Aggregated counts for all files sharing one extension (``""`` = none)."""

    extension: str
    files: int
    added: int
    removed: int


@dataclass(frozen=True, slots=True)
class DiffSummary:
    """Summary of a whole diff: per-file rows plus totals."""

    files: tuple[FileDiff, ...]
    added: int
    removed: int

    def by_extension(self) -> tuple[ExtensionTotals, ...]:
        """Totals grouped by extension, sorted by extension."""
        grouped: dict[str, list[int]] = {}
        for item in self.files:
            row = grouped.setdefault(item.extension, [0, 0, 0])
            row[0] += 1
            row[1] += item.added
            row[2] += item.removed
        return tuple(
            ExtensionTotals(ext, files, added, removed)
            for ext, (files, added, removed) in sorted(grouped.items())
        )


@dataclass
class _Record:
    header_old: str | None  # from "diff --git" line (already unprefixed)
    header_new: str | None
    old_raw: str | None = None
    new_raw: str | None = None
    seen_minus: bool = False
    seen_plus: bool = False
    added: int = 0
    removed: int = 0
    old_left: int = 0
    new_left: int = 0
    in_hunk: bool = False


def extension_of(path: str) -> str:
    """Return the extension including the dot (``".py"``), or ``""``.

    Only the final path segment is considered; leading-dot names such as
    ``.gitignore`` have no extension, matching :mod:`pathlib`.
    """
    if not isinstance(path, str):
        raise TypeError("path must be a str")
    name = path.rsplit("/", 1)[-1]
    stem, dot, ext = name.lstrip(".").rpartition(".")
    if not dot or not stem:
        return ""
    return "." + ext


def _strip_timestamp(value: str) -> str:
    return value.split("\t", 1)[0].rstrip()


def _safe_path(raw: str, prefix: str) -> str:
    """Strip ``prefix`` (``a/`` or ``b/``) and validate a repository path."""
    if raw.startswith('"'):
        raise DiffError(f"quoted paths are not supported: {raw!r}")
    path = raw[len(prefix):] if raw.startswith(prefix) else raw
    if not path or path.startswith("/") or "\x00" in path or "\\" in path:
        raise DiffError(f"unsafe or empty path: {raw!r}")
    if any(part in ("", ".", "..") for part in path.split("/")):
        raise DiffError(f"unsafe or non-normalized path: {raw!r}")
    return path


def _side_path(raw: str, prefix: str) -> str | None:
    if raw == _DEV_NULL:
        return None
    return _safe_path(raw, prefix)


def _parse_git_header(line: str) -> tuple[str, str]:
    rest = line[len(_DIFF_GIT):]
    if rest.startswith('"'):
        raise DiffError(f"quoted paths are not supported: {line!r}")
    if not rest.startswith("a/") or " b/" not in rest:
        raise DiffError(f"malformed diff --git header: {line!r}")
    old_raw, new_raw = rest.split(" b/", 1)
    old = _safe_path(old_raw, "a/")
    new = _safe_path("b/" + new_raw, "b/")
    return old, new


def _finish(record: _Record, out: list[FileDiff]) -> None:
    if record.in_hunk and (record.old_left or record.new_left):
        raise DiffError("truncated hunk: body shorter than declared counts")
    if record.seen_minus != record.seen_plus:
        raise DiffError("unpaired ---/+++ file header")
    if record.seen_minus:
        old_path = _side_path(record.old_raw or "", "a/")
        new_path = _side_path(record.new_raw or "", "b/")
        if old_path is None and new_path is None:
            raise DiffError("file header has neither side as a path")
    else:
        # No content section (mode change, pure rename, binary): use the
        # diff --git header paths.
        old_path = record.header_old
        new_path = record.header_new
        if old_path is None and new_path is None:
            raise DiffError("diff section without file paths")
    out.append(FileDiff(old_path, new_path, record.added, record.removed))


def parse_file_diffs(text: str) -> tuple[FileDiff, ...]:
    """Parse unified diff ``text`` into per-file line counts, sorted by path.

    Raises :class:`TypeError` for non-``str`` input and :class:`DiffError` for
    malformed input, unsafe paths, truncated hunks or duplicate file paths.
    An empty string (or whitespace-only text) yields an empty tuple.
    """
    if not isinstance(text, str):
        raise TypeError("diff text must be a str")
    lines = text.split("\n")
    if lines and lines[-1] == "":
        lines.pop()
    lines = [line[:-1] if line.endswith("\r") else line for line in lines]

    records: list[_Record] = []
    current: _Record | None = None

    for line in lines:
        if current is not None and current.in_hunk:
            if current.old_left or current.new_left:
                if line.startswith("\\"):
                    continue
                if line.startswith("+"):
                    current.new_left -= 1
                    current.added += 1
                elif line.startswith("-"):
                    current.old_left -= 1
                    current.removed += 1
                elif line.startswith(" ") or line == "":
                    current.old_left -= 1
                    current.new_left -= 1
                else:
                    raise DiffError(f"unexpected line inside hunk: {line!r}")
                if current.old_left < 0 or current.new_left < 0:
                    raise DiffError("hunk body longer than declared counts")
                continue
            current.in_hunk = False
            if line.startswith("\\"):
                continue

        if line.startswith(_DIFF_GIT):
            old, new = _parse_git_header(line)
            current = _Record(header_old=old, header_new=new)
            records.append(current)
        elif line.startswith("@@"):
            if current is None or not current.seen_plus:
                raise DiffError("hunk header before file header")
            match = _HUNK_RE.match(line)
            if match is None:
                raise DiffError(f"malformed hunk header: {line!r}")
            old_count = match.group("old_count")
            new_count = match.group("new_count")
            current.old_left = int(old_count) if old_count is not None else 1
            current.new_left = int(new_count) if new_count is not None else 1
            current.in_hunk = True
        elif line.startswith("--- "):
            if current is None or current.seen_minus:
                current = _Record(header_old=None, header_new=None)
                records.append(current)
            current.old_raw = _strip_timestamp(line[4:])
            current.seen_minus = True
        elif line.startswith("+++ "):
            if current is None or not current.seen_minus or current.seen_plus:
                raise DiffError("+++ line without preceding --- line")
            current.new_raw = _strip_timestamp(line[4:])
            current.seen_plus = True
        elif line.strip() == "":
            continue
        elif line.startswith(_METADATA_PREFIXES):
            if current is None:
                raise DiffError(f"metadata before any diff section: {line!r}")
        else:
            raise DiffError(f"unrecognized diff line: {line!r}")

    out: list[FileDiff] = []
    for record in records:
        _finish(record, out)
    _check_unique(out)
    return tuple(sorted(out, key=lambda item: item.path))


def _check_unique(items: list[FileDiff]) -> None:
    seen: set[str] = set()
    for item in items:
        if item.path in seen:
            raise DiffError(f"duplicate file section for path: {item.path!r}")
        seen.add(item.path)


def diff_summary(text: str) -> DiffSummary:
    """Summarize unified diff ``text``: per-file rows and overall totals."""
    files = parse_file_diffs(text)
    return DiffSummary(
        files=files,
        added=sum(item.added for item in files),
        removed=sum(item.removed for item in files),
    )
