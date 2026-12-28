"""Per-file statistics for unified Git patches (variant d28c-244).

``parse_patch`` reads the output of ``git diff`` / ``git show`` and returns a
:class:`PatchStat` with one :class:`FileStat` per file: added and deleted line
counts, the change status, and rename/copy detection from Git's extended
headers.  Parsing is strict: hunk line counts must match their ``@@`` headers,
unknown header lines are rejected, and unsafe paths (absolute or containing
``..``) raise :class:`PatchStatError`.  Quoted (C-style escaped) paths are not
supported.  Files are returned sorted by path so output is deterministic.

``check_allowlist`` reports the changed paths that no allowlist entry covers.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass, field
from fnmatch import fnmatchcase

__all__ = [
    "FileStat",
    "PatchStat",
    "PatchStatError",
    "check_allowlist",
    "parse_patch",
]

_DIFF_GIT_PREFIX = "diff --git "
_DEV_NULL = "/dev/null"
_HUNK_RE = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")
_SIMILARITY_RE = re.compile(r"^(\d{1,3})%$")
_IGNORED_HEADERS = ("index ", "old mode ", "new mode ", "dissimilarity index ")
_STATUSES = ("added", "copied", "deleted", "modified", "renamed")


class PatchStatError(ValueError):
    """Raised when a patch or allowlist is malformed."""


@dataclass(frozen=True)
class FileStat:
    """Line statistics for one file in a patch.

    ``old_path`` is ``None`` for added files and ``new_path`` is ``None`` for
    deleted files.  ``similarity`` is Git's similarity percentage for renames
    and copies, when present.
    """

    old_path: str | None
    new_path: str | None
    status: str
    additions: int = 0
    deletions: int = 0
    similarity: int | None = None
    binary: bool = False

    def __post_init__(self) -> None:
        if self.status not in _STATUSES:
            raise PatchStatError(f"unknown status: {self.status!r}")
        if self.old_path is None and self.new_path is None:
            raise PatchStatError("a file needs an old or new path")
        for count in (self.additions, self.deletions):
            if isinstance(count, bool) or not isinstance(count, int) or count < 0:
                raise PatchStatError(f"line counts must be non-negative integers, got {count!r}")
        if self.similarity is not None and not 0 <= self.similarity <= 100:
            raise PatchStatError(f"similarity must be within 0..100, got {self.similarity!r}")

    @property
    def path(self) -> str:
        """The new path, or the old path for deleted files."""
        return self.new_path if self.new_path is not None else self.old_path  # type: ignore[return-value]

    @property
    def is_rename(self) -> bool:
        return self.status == "renamed"

    @property
    def paths(self) -> tuple[str, ...]:
        """Every distinct path this change touches, sorted."""
        return tuple(sorted({p for p in (self.old_path, self.new_path) if p is not None}))


@dataclass(frozen=True)
class PatchStat:
    """All file statistics of a patch, sorted by :attr:`FileStat.path`."""

    files: tuple[FileStat, ...] = ()

    @property
    def additions(self) -> int:
        return sum(f.additions for f in self.files)

    @property
    def deletions(self) -> int:
        return sum(f.deletions for f in self.files)

    @property
    def renames(self) -> tuple[FileStat, ...]:
        return tuple(f for f in self.files if f.is_rename)


@dataclass
class _Section:
    """Mutable state for the file section currently being parsed."""

    line_no: int
    header_old: str | None
    header_new: str | None
    minus: str | None = None
    plus: str | None = None
    rename_from: str | None = None
    rename_to: str | None = None
    copy_from: str | None = None
    copy_to: str | None = None
    new_file: bool = False
    deleted_file: bool = False
    similarity: int | None = None
    binary: bool = False
    additions: int = 0
    deletions: int = 0
    seen: set[str] = field(default_factory=set)


def _check_path(path: str, line_no: int) -> str:
    if not path or path.startswith('"'):
        raise PatchStatError(f"line {line_no}: empty or quoted path is not supported: {path!r}")
    if path.startswith("/") or ".." in path.split("/"):
        raise PatchStatError(f"line {line_no}: unsafe path: {path!r}")
    return path


def _strip_prefix(path: str, prefix: str, line_no: int) -> str:
    if not path.startswith(prefix):
        raise PatchStatError(f"line {line_no}: expected path starting with {prefix!r}, got {path!r}")
    return _check_path(path[len(prefix):], line_no)


def _split_diff_git(rest: str, line_no: int) -> tuple[str | None, str | None]:
    """Split ``a/X b/Y``; return ``(None, None)`` when spaces make it ambiguous."""
    if not rest.startswith("a/"):
        raise PatchStatError(f"line {line_no}: malformed diff header: {rest!r}")
    splits = [m.start() for m in re.finditer(" b/", rest)]
    if not splits:
        raise PatchStatError(f"line {line_no}: malformed diff header: {rest!r}")
    candidates = [(rest[2:i], rest[i + 3:]) for i in splits]
    for old, new in candidates:
        if old == new:
            return _check_path(old, line_no), _check_path(new, line_no)
    if len(candidates) == 1:
        old, new = candidates[0]
        return _check_path(old, line_no), _check_path(new, line_no)
    return None, None


def _header_path(value: str, prefix: str, line_no: int) -> str:
    """Path of a ``---``/``+++`` header, or ``/dev/null`` unchanged."""
    path = value.split("\t", 1)[0]
    return path if path == _DEV_NULL else _strip_prefix(path, prefix, line_no)


def _apply_header(section: _Section, line: str, line_no: int) -> None:
    """Record one extended header line of ``section``."""
    if line.startswith(_IGNORED_HEADERS):
        return
    single = {
        "new file mode ": "new_file",
        "deleted file mode ": "deleted_file",
        "similarity index ": "similarity",
        "rename from ": "rename_from",
        "rename to ": "rename_to",
        "copy from ": "copy_from",
        "copy to ": "copy_to",
        "--- ": "minus",
        "+++ ": "plus",
    }
    for prefix, attr in single.items():
        if not line.startswith(prefix):
            continue
        if attr in section.seen:
            raise PatchStatError(f"line {line_no}: duplicate header {prefix.strip()!r}")
        section.seen.add(attr)
        value = line[len(prefix):]
        if attr in ("new_file", "deleted_file"):
            setattr(section, attr, True)
        elif attr == "similarity":
            match = _SIMILARITY_RE.match(value)
            if not match or int(match.group(1)) > 100:
                raise PatchStatError(f"line {line_no}: invalid similarity: {value!r}")
            section.similarity = int(match.group(1))
        elif attr == "minus":
            section.minus = _header_path(value, "a/", line_no)
        elif attr == "plus":
            section.plus = _header_path(value, "b/", line_no)
        else:
            setattr(section, attr, _check_path(value, line_no))
        return
    if line.startswith("Binary files ") and line.endswith(" differ"):
        section.binary = True
        return
    raise PatchStatError(f"line {line_no}: unexpected header line: {line!r}")


def _finish(section: _Section) -> FileStat:
    """Resolve the final paths and status of a parsed section."""
    line_no = section.line_no
    if (section.rename_from is None) != (section.rename_to is None):
        raise PatchStatError(f"line {line_no}: incomplete rename headers")
    if (section.copy_from is None) != (section.copy_to is None):
        raise PatchStatError(f"line {line_no}: incomplete copy headers")
    if (section.minus is None) != (section.plus is None):
        raise PatchStatError(f"line {line_no}: '---' and '+++' headers must appear together")
    if section.new_file and section.deleted_file:
        raise PatchStatError(f"line {line_no}: file cannot be both new and deleted")

    old = section.rename_from or section.copy_from or section.minus or section.header_old
    new = section.rename_to or section.copy_to or section.plus or section.header_new
    added = section.new_file or section.minus == _DEV_NULL
    deleted = section.deleted_file or section.plus == _DEV_NULL
    if added and deleted:
        raise PatchStatError(f"line {line_no}: file cannot be both new and deleted")
    if old is None or new is None:
        raise PatchStatError(f"line {line_no}: cannot determine file paths")

    if added:
        status, old = "added", None
    elif deleted:
        status, new = "deleted", None
    elif section.copy_from is not None:
        status = "copied"
    elif section.rename_from is not None or old != new:
        status = "renamed"
    else:
        status = "modified"
    return FileStat(
        old_path=old,
        new_path=new,
        status=status,
        additions=section.additions,
        deletions=section.deletions,
        similarity=section.similarity,
        binary=section.binary,
    )


def parse_patch(text: str) -> PatchStat:
    """Parse a unified Git patch into sorted per-file statistics.

    Raises :class:`TypeError` for non-string input and :class:`PatchStatError`
    for malformed patches.  Empty or whitespace-only input yields no files.
    """
    if not isinstance(text, str):
        raise TypeError(f"patch must be a str, got {type(text).__name__}")

    sections: list[_Section] = []
    current: _Section | None = None
    old_left = new_left = 0
    in_hunks = False

    # Split on "\n" only: str.splitlines would also break on form feeds etc.
    lines = text.split("\n")
    if lines[-1] == "":
        lines.pop()
    for line_no, raw in enumerate(lines, start=1):
        line = raw.removesuffix("\r")
        if old_left or new_left:
            tag = line[:1]
            if tag in (" ", ""):
                old_left, new_left = old_left - 1, new_left - 1
            elif tag == "-":
                old_left -= 1
                current.deletions += 1  # type: ignore[union-attr]
            elif tag == "+":
                new_left -= 1
                current.additions += 1  # type: ignore[union-attr]
            elif tag == "\\":
                continue
            else:
                raise PatchStatError(f"line {line_no}: truncated hunk before {line!r}")
            if old_left < 0 or new_left < 0:
                raise PatchStatError(f"line {line_no}: hunk has more lines than its header declares")
            continue

        if line.startswith(_DIFF_GIT_PREFIX):
            old, new = _split_diff_git(line[len(_DIFF_GIT_PREFIX):], line_no)
            current = _Section(line_no=line_no, header_old=old, header_new=new)
            sections.append(current)
            in_hunks = False
        elif line.startswith("@@"):
            match = _HUNK_RE.match(line)
            if current is None or not match:
                raise PatchStatError(f"line {line_no}: malformed or misplaced hunk header: {line!r}")
            old_left = 1 if match.group(2) is None else int(match.group(2))
            new_left = 1 if match.group(4) is None else int(match.group(4))
            in_hunks = True
        elif in_hunks and line.startswith("\\"):
            continue
        elif current is None or in_hunks:
            if line.strip():
                raise PatchStatError(f"line {line_no}: unexpected line outside a file header: {line!r}")
        else:
            _apply_header(current, line, line_no)

    if old_left or new_left:
        raise PatchStatError("patch ends inside a hunk")

    files = sorted((_finish(s) for s in sections), key=lambda f: (f.path, f.old_path or ""))
    paths = [f.path for f in files]
    for previous, path in zip(paths, paths[1:]):
        if previous == path:
            raise PatchStatError(f"path appears more than once: {path!r}")
    return PatchStat(files=tuple(files))


def _validate_allowlist(allowlist: Iterable[str]) -> tuple[str, ...]:
    if isinstance(allowlist, str) or not isinstance(allowlist, Iterable):
        raise TypeError("allowlist must be an iterable of strings")
    entries = []
    for entry in allowlist:
        if not isinstance(entry, str):
            raise TypeError(f"allowlist entries must be str, got {type(entry).__name__}")
        if not entry.strip() or entry != entry.strip():
            raise PatchStatError(f"allowlist entry must be non-empty without surrounding spaces: {entry!r}")
        if entry.startswith("/") or ".." in entry.split("/"):
            raise PatchStatError(f"unsafe allowlist entry: {entry!r}")
        entries.append(entry)
    return tuple(entries)


def _allowed(path: str, entries: tuple[str, ...]) -> bool:
    for entry in entries:
        if entry.endswith("/"):
            if path.startswith(entry):
                return True
        elif fnmatchcase(path, entry):
            return True
    return False


def check_allowlist(stat: PatchStat, allowlist: Iterable[str]) -> tuple[str, ...]:
    """Return the sorted changed paths not covered by ``allowlist``.

    Entries ending in ``/`` allow everything beneath that directory; other
    entries are :func:`fnmatch.fnmatchcase` patterns (``*`` also matches
    ``/``).  Both sides of a rename or copy must be allowed.  An empty
    allowlist allows nothing.
    """
    if not isinstance(stat, PatchStat):
        raise TypeError(f"stat must be a PatchStat, got {type(stat).__name__}")
    entries = _validate_allowlist(allowlist)
    touched = {path for f in stat.files for path in f.paths}
    return tuple(sorted(path for path in touched if not _allowed(path, entries)))
