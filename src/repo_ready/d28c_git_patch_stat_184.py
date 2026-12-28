"""Per-file statistics for git unified diffs (variant d28c-184).

``parse_patch`` reads the unified diff emitted by ``git diff`` and reports, for
every file touched, its additions and deletions (counted from the hunk bodies,
so content such as ``+++ b`` inside a hunk is not mistaken for a header), its
status (``added``, ``deleted``, ``modified``, ``renamed`` or ``copied``) and
whether git reported it as binary.  Results are sorted by path so the output is
deterministic.

``is_allowed_path`` and ``disallowed_paths`` check paths against an allowlist.
An entry is either an exact repository path, a directory prefix ending in
``/``, or an :mod:`fnmatch` pattern (``*`` also matches ``/``).

The module uses only the standard library.  Wrong argument types raise
``TypeError``; malformed values raise :class:`PatchStatError` (a ``ValueError``),
and malformed diff text raises :class:`PatchParseError`.
"""

from __future__ import annotations

import fnmatch
import re
from collections.abc import Iterable
from dataclasses import dataclass

__all__ = [
    "ADDED",
    "COPIED",
    "DELETED",
    "MODIFIED",
    "RENAMED",
    "FileStat",
    "PatchParseError",
    "PatchStat",
    "PatchStatError",
    "disallowed_paths",
    "is_allowed_path",
    "parse_patch",
]

ADDED = "added"
DELETED = "deleted"
MODIFIED = "modified"
RENAMED = "renamed"
COPIED = "copied"
_STATUSES = frozenset({ADDED, DELETED, MODIFIED, RENAMED, COPIED})

_DIFF_PREFIX = "diff --git "
_DEV_NULL = "/dev/null"
_HUNK_RE = re.compile(r"^@@ -(\d{1,9})(?:,(\d{1,9}))? \+(\d{1,9})(?:,(\d{1,9}))? @@")
_C_ESCAPES = {
    "a": 0x07,
    "b": 0x08,
    "t": 0x09,
    "n": 0x0A,
    "v": 0x0B,
    "f": 0x0C,
    "r": 0x0D,
    '"': 0x22,
    "\\": 0x5C,
}


class PatchStatError(ValueError):
    """An argument or record has an invalid value."""


class PatchParseError(PatchStatError):
    """The diff text is not a well-formed unified git diff."""


@dataclass(frozen=True)
class FileStat:
    """Statistics for one file in a diff.

    ``path`` is the path after the change (the old path for deleted files).
    ``old_path`` is set only for renames and copies.
    """

    path: str
    status: str
    additions: int
    deletions: int
    binary: bool = False
    old_path: str | None = None

    def __post_init__(self) -> None:
        _check_repo_path(self.path, "path")
        if self.status not in _STATUSES:
            raise PatchStatError(f"unknown status: {self.status!r}")
        _check_count(self.additions, "additions")
        _check_count(self.deletions, "deletions")
        if not isinstance(self.binary, bool):
            raise TypeError("binary must be a bool")
        if self.old_path is None:
            if self.status in (RENAMED, COPIED):
                raise PatchStatError(f"{self.status} file needs old_path")
        else:
            if self.status not in (RENAMED, COPIED):
                raise PatchStatError("old_path is only valid for renamed or copied files")
            _check_repo_path(self.old_path, "old_path")

    @property
    def is_rename(self) -> bool:
        return self.status == RENAMED

    @property
    def paths(self) -> tuple[str, ...]:
        """Every path this entry touches (both sides of a rename)."""
        if self.old_path is None:
            return (self.path,)
        return (self.old_path, self.path)


@dataclass(frozen=True)
class PatchStat:
    """Statistics for a whole diff, with files sorted by path."""

    files: tuple[FileStat, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.files, tuple) or not all(isinstance(f, FileStat) for f in self.files):
            raise TypeError("files must be a tuple of FileStat")
        keys = [_sort_key(f) for f in self.files]
        if keys != sorted(keys):
            raise PatchStatError("files must be sorted by path")
        seen: set[str] = set()
        for f in self.files:
            if f.path in seen:
                raise PatchStatError(f"duplicate path: {f.path!r}")
            seen.add(f.path)

    @property
    def additions(self) -> int:
        return sum(f.additions for f in self.files)

    @property
    def deletions(self) -> int:
        return sum(f.deletions for f in self.files)

    @property
    def paths(self) -> tuple[str, ...]:
        """Every touched path, in file order, without duplicates."""
        out: list[str] = []
        for f in self.files:
            for p in f.paths:
                if p not in out:
                    out.append(p)
        return tuple(out)


@dataclass
class _Section:
    path: str
    old_path: str | None = None
    additions: int = 0
    deletions: int = 0
    binary: bool = False
    renamed: bool = False
    rename_from: str | None = None
    copy_from: str | None = None
    copy_to: str | None = None
    new_file: bool = False
    deleted_file: bool = False
    minus_path: str | None = None  # None means /dev/null
    plus_path: str | None = None
    has_minus: bool = False
    has_plus: bool = False
    binary_patch: bool = False


def parse_patch(text: str) -> PatchStat:
    """Parse a unified git diff into per-file statistics.

    Empty or whitespace-only text yields an empty :class:`PatchStat`.
    """
    if not isinstance(text, str):
        raise TypeError("text must be a str")
    if "\x00" in text:
        raise PatchParseError("diff text contains NUL")
    lines = text.split("\n")
    sections: list[_Section] = []
    cur: _Section | None = None
    i = 0
    n = len(lines)
    while i < n:
        line = lines[i]
        where = i + 1
        if line.startswith(_DIFF_PREFIX):
            cur = _parse_header(line[len(_DIFF_PREFIX):], where)
            sections.append(cur)
            i += 1
            continue
        if cur is None:
            if line.strip() == "":
                i += 1
                continue
            raise PatchParseError(f"line {where}: content before first 'diff --git' header")
        if cur.binary_patch:
            i += 1
            continue
        if line.startswith("@@"):
            m = _HUNK_RE.match(line)
            if m is None:
                raise PatchParseError(f"line {where}: malformed hunk header")
            old_left = int(m.group(2)) if m.group(2) is not None else 1
            new_left = int(m.group(4)) if m.group(4) is not None else 1
            i += 1
            while old_left > 0 or new_left > 0:
                if i >= n:
                    raise PatchParseError(f"line {where}: hunk ends before its counts are met")
                body = lines[i]
                if body.startswith("\\"):
                    i += 1
                    continue
                marker = body[:1]
                if marker in (" ", ""):
                    old_left -= 1
                    new_left -= 1
                elif marker == "-":
                    old_left -= 1
                    cur.deletions += 1
                elif marker == "+":
                    new_left -= 1
                    cur.additions += 1
                else:
                    raise PatchParseError(f"line {i + 1}: invalid hunk line")
                if old_left < 0 or new_left < 0:
                    raise PatchParseError(f"line {i + 1}: more lines than the hunk header allows")
                i += 1
            while i < n and lines[i].startswith("\\"):
                i += 1
            continue
        if line.startswith("--- "):
            cur.has_minus = True
            cur.minus_path = _header_path(line[4:], "a/", where)
        elif line.startswith("+++ "):
            cur.has_plus = True
            cur.plus_path = _header_path(line[4:], "b/", where)
        elif line.startswith("rename from "):
            cur.rename_from = _unquote_path(line[len("rename from "):], where)
        elif line.startswith("rename to "):
            cur.renamed = True
            cur.path = _unquote_path(line[len("rename to "):], where)
        elif line.startswith("copy from "):
            cur.copy_from = _unquote_path(line[len("copy from "):], where)
        elif line.startswith("copy to "):
            cur.copy_to = _unquote_path(line[len("copy to "):], where)
        elif line.startswith("new file mode "):
            cur.new_file = True
        elif line.startswith("deleted file mode "):
            cur.deleted_file = True
        elif line.startswith("Binary files ") and line.endswith(" differ"):
            cur.binary = True
        elif line == "GIT binary patch":
            cur.binary = True
            cur.binary_patch = True
        elif _is_known_metadata(line):
            pass
        elif line.strip() == "":
            pass
        else:
            raise PatchParseError(f"line {where}: unrecognized line")
        i += 1

    files = [_finish(s) for s in sections]
    files.sort(key=_sort_key)
    return PatchStat(tuple(files))


def is_allowed_path(path: str, allowlist: Iterable[str]) -> bool:
    """Return True when ``path`` matches at least one allowlist entry."""
    _check_repo_path(path, "path")
    entries = _check_allowlist(allowlist)
    return any(_matches(path, entry) for entry in entries)


def disallowed_paths(stat: PatchStat | Iterable[FileStat], allowlist: Iterable[str]) -> tuple[str, ...]:
    """Return the sorted touched paths that no allowlist entry matches.

    For renames and copies both the old and the new path must be allowed.
    """
    entries = _check_allowlist(allowlist)
    if isinstance(stat, PatchStat):
        files: Iterable[FileStat] = stat.files
    else:
        if isinstance(stat, (str, bytes)):
            raise TypeError("stat must be a PatchStat or an iterable of FileStat")
        files = list(stat)
        if not all(isinstance(f, FileStat) for f in files):
            raise TypeError("stat must be a PatchStat or an iterable of FileStat")
    bad: set[str] = set()
    for f in files:
        for p in f.paths:
            if not any(_matches(p, e) for e in entries):
                bad.add(p)
    return tuple(sorted(bad))


# ---------------------------------------------------------------- helpers


def _sort_key(f: FileStat) -> tuple[str, str, str]:
    return (f.path, f.old_path or "", f.status)


def _check_count(value: object, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int")
    if value < 0:
        raise PatchStatError(f"{name} must be non-negative")


def _check_repo_path(value: object, name: str) -> None:
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a str")
    if value == "":
        raise PatchStatError(f"{name} must not be empty")
    if "\x00" in value or "\n" in value:
        raise PatchStatError(f"{name} contains a control character")
    if value.startswith("/"):
        raise PatchStatError(f"{name} must be relative: {value!r}")
    parts = value.split("/")
    if any(p in ("", ".", "..") for p in parts):
        raise PatchStatError(f"{name} must be a normalized relative path: {value!r}")


def _check_allowlist(allowlist: object) -> tuple[str, ...]:
    if isinstance(allowlist, (str, bytes)) or not isinstance(allowlist, Iterable):
        raise TypeError("allowlist must be an iterable of str")
    entries = tuple(allowlist)
    for entry in entries:
        if not isinstance(entry, str):
            raise TypeError("allowlist entries must be str")
        if entry == "":
            raise PatchStatError("allowlist entries must not be empty")
        if "\x00" in entry or "\n" in entry:
            raise PatchStatError("allowlist entry contains a control character")
        if entry.startswith("/"):
            raise PatchStatError(f"allowlist entry must be relative: {entry!r}")
        if ".." in entry.split("/"):
            raise PatchStatError(f"allowlist entry must not contain '..': {entry!r}")
    return entries


def _matches(path: str, entry: str) -> bool:
    if entry.endswith("/"):
        return path.startswith(entry)
    if fnmatch.fnmatchcase(path, entry):
        return True
    return path == entry


def _parse_header(rest: str, where: int) -> _Section:
    if rest.startswith('"'):
        a_raw, end = _read_quoted(rest, where)
        if rest[end:end + 1] != " ":
            raise PatchParseError(f"line {where}: malformed 'diff --git' header")
        b_raw = rest[end + 1:]
        a_path = _strip_prefix(a_raw, "a/", where)
        b_path = _unquote_path(b_raw, where)
        b_path = _strip_prefix(b_path, "b/", where)
    else:
        if not rest.startswith("a/"):
            raise PatchParseError(f"line {where}: malformed 'diff --git' header")
        positions = [m.start() for m in re.finditer(" b/", rest)]
        if not positions:
            raise PatchParseError(f"line {where}: malformed 'diff --git' header")
        same = [p for p in positions if rest[2:p] == rest[p + 3:]]
        split = same[0] if same else positions[0]
        a_path = rest[2:split]
        b_path = rest[split + 3:]
    if a_path == "" or b_path == "":
        raise PatchParseError(f"line {where}: empty path in 'diff --git' header")
    try:
        _check_repo_path(a_path, "path")
        _check_repo_path(b_path, "path")
    except PatchStatError as exc:
        raise PatchParseError(f"line {where}: {exc}") from None
    return _Section(path=b_path, old_path=a_path)


def _header_path(raw: str, prefix: str, where: int) -> str | None:
    raw = raw.split("\t", 1)[0]
    if raw.startswith('"'):
        raw, _ = _read_quoted(raw, where)
    if raw == _DEV_NULL:
        return None
    return _strip_prefix(raw, prefix, where)


def _strip_prefix(raw: str, prefix: str, where: int) -> str:
    if not raw.startswith(prefix):
        raise PatchParseError(f"line {where}: path lacks {prefix!r} prefix")
    return raw[len(prefix):]


def _unquote_path(raw: str, where: int) -> str:
    if raw.startswith('"'):
        value, end = _read_quoted(raw, where)
        if end != len(raw):
            raise PatchParseError(f"line {where}: trailing text after quoted path")
        raw = value
    try:
        _check_repo_path(raw, "path")
    except PatchStatError as exc:
        raise PatchParseError(f"line {where}: {exc}") from None
    return raw


def _read_quoted(raw: str, where: int) -> tuple[str, int]:
    """Decode a C-style quoted path at the start of ``raw``.

    Returns the decoded text and the index just past the closing quote.
    """
    out = bytearray()
    i = 1
    n = len(raw)
    while i < n:
        ch = raw[i]
        if ch == '"':
            try:
                return out.decode("utf-8"), i + 1
            except UnicodeDecodeError:
                raise PatchParseError(f"line {where}: quoted path is not UTF-8") from None
        if ch == "\\":
            nxt = raw[i + 1:i + 2]
            if nxt in _C_ESCAPES:
                out.append(_C_ESCAPES[nxt])
                i += 2
                continue
            octal = raw[i + 1:i + 4]
            if len(octal) == 3 and all(c in "01234567" for c in octal):
                out.append(int(octal, 8) & 0xFF)
                i += 4
                continue
            raise PatchParseError(f"line {where}: invalid escape in quoted path")
        out.extend(ch.encode("utf-8"))
        i += 1
    raise PatchParseError(f"line {where}: unterminated quoted path")


def _is_known_metadata(line: str) -> bool:
    return line.startswith(
        (
            "index ",
            "old mode ",
            "new mode ",
            "similarity index ",
            "dissimilarity index ",
        )
    )


def _finish(s: _Section) -> FileStat:
    if s.new_file or (s.has_minus and s.minus_path is None):
        status, path, old_path = ADDED, s.plus_path or s.path, None
    elif s.deleted_file or (s.has_plus and s.plus_path is None):
        status, path, old_path = DELETED, s.minus_path or s.old_path or s.path, None
    elif s.copy_from is not None:
        status, path, old_path = COPIED, s.copy_to or s.path, s.copy_from
    elif s.rename_from is not None or s.renamed:
        status, path = RENAMED, s.path
        old_path = s.rename_from or s.old_path
    else:
        status, path, old_path = MODIFIED, s.plus_path or s.path, None
    if old_path == path:
        status, old_path = MODIFIED, None
    return FileStat(
        path=path,
        status=status,
        additions=s.additions,
        deletions=s.deletions,
        binary=s.binary,
        old_path=old_path,
    )
