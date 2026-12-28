"""Per-file statistics for unified git diffs (variant d28c-104).

The parser is stdlib-only and deterministic.  It understands the subset of the
unified-diff format emitted by ``git diff`` / ``git format-patch``:

* ``diff --git`` headers, ``---``/``+++`` file headers and ``/dev/null`` markers;
* ``new file mode`` / ``deleted file mode`` / ``old mode`` / ``new mode``;
* ``rename from``/``rename to``, ``copy from``/``copy to`` and ``similarity index``;
* ``Binary files ... differ`` and ``GIT binary patch`` records;
* C-style quoted paths (``"a\\tb"``) as Git writes them for unusual names;
* hunk bodies, whose ``+`` and ``-`` lines are counted as additions and deletions.

Hunk bodies are checked against the line counts announced in their ``@@``
header, so a truncated or corrupted patch raises :class:`PatchFormatError`
instead of silently under-counting.

Public API
----------
``parse_git_patch(text)``      -> :class:`PatchStat` (files sorted by path)
``disallowed_paths(stat, allowlist)`` -> sorted tuple of offending paths
``is_path_allowed(path, allowlist)``  -> bool
"""

from __future__ import annotations

import fnmatch
import re
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Literal

__all__ = [
    "FileStat",
    "PatchFormatError",
    "PatchStat",
    "STATUSES",
    "disallowed_paths",
    "is_path_allowed",
    "parse_git_patch",
]

Status = Literal["added", "deleted", "modified", "renamed", "copied"]
STATUSES: tuple[str, ...] = ("added", "deleted", "modified", "renamed", "copied")

_DEV_NULL = "/dev/null"
_DIFF_GIT = "diff --git "
_HUNK_RE = re.compile(
    r"^@@ -(?P<old_start>\d+)(?:,(?P<old_count>\d+))? "
    r"\+(?P<new_start>\d+)(?:,(?P<new_count>\d+))? @@"
)
_SIMILARITY_RE = re.compile(r"^(?:dis)?similarity index (?P<pct>\d+)%$")
_OCTAL_RE = re.compile(r"[0-7]{3}")
_ESCAPES = {"a": 0x07, "b": 0x08, "t": 0x09, "n": 0x0A, "v": 0x0B, "f": 0x0C, "r": 0x0D, '"': 0x22, "\\": 0x5C}


class PatchFormatError(ValueError):
    """Raised when a unified diff is malformed or contains an unsafe path."""


@dataclass(frozen=True, slots=True)
class FileStat:
    """Statistics for one file record of a diff.

    ``path`` is the file's path on the new side (the old side for deletions).
    ``old_path`` is set only for renames and copies, where it differs from ``path``.
    """

    path: str
    status: Status
    additions: int = 0
    deletions: int = 0
    old_path: str | None = None
    similarity: int | None = None
    binary: bool = False

    def __post_init__(self) -> None:
        _check_safe_path(self.path, "path")
        if self.status not in STATUSES:
            raise ValueError(f"unknown status {self.status!r}")
        _check_count(self.additions, "additions")
        _check_count(self.deletions, "deletions")
        if self.old_path is not None:
            _check_safe_path(self.old_path, "old_path")
        if self.status in ("renamed", "copied"):
            if self.old_path is None:
                raise ValueError(f"{self.status} record requires old_path")
        elif self.old_path is not None and self.old_path != self.path:
            raise ValueError(f"{self.status} record cannot have a different old_path")
        if self.similarity is not None:
            if isinstance(self.similarity, bool) or not isinstance(self.similarity, int):
                raise TypeError("similarity must be an int or None")
            if not 0 <= self.similarity <= 100:
                raise ValueError("similarity must be between 0 and 100")
        if not isinstance(self.binary, bool):
            raise TypeError("binary must be a bool")

    @property
    def is_rename(self) -> bool:
        """True when the record is a rename (not a copy)."""
        return self.status == "renamed"

    @property
    def touched_paths(self) -> tuple[str, ...]:
        """Every repository path this record reads or writes, sorted and unique."""
        if self.old_path is None or self.old_path == self.path:
            return (self.path,)
        return tuple(sorted({self.path, self.old_path}))


@dataclass(frozen=True, slots=True)
class PatchStat:
    """Parsed diff: file records in deterministic order plus totals."""

    files: tuple[FileStat, ...] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        if not isinstance(self.files, tuple):
            raise TypeError("files must be a tuple of FileStat")
        for item in self.files:
            if not isinstance(item, FileStat):
                raise TypeError("files must contain only FileStat records")

    @property
    def total_additions(self) -> int:
        return sum(item.additions for item in self.files)

    @property
    def total_deletions(self) -> int:
        return sum(item.deletions for item in self.files)

    @property
    def paths(self) -> tuple[str, ...]:
        """Sorted unique new-side paths of every record."""
        return tuple(sorted({item.path for item in self.files}))


# ---------------------------------------------------------------------------
# validation helpers
# ---------------------------------------------------------------------------


def _check_count(value: object, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int")
    if value < 0:
        raise ValueError(f"{name} must be non-negative")


def _check_safe_path(value: object, name: str) -> None:
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a str")
    if not value:
        raise PatchFormatError(f"{name} must not be empty")
    if "\x00" in value or "\n" in value:
        raise PatchFormatError(f"{name} contains an invalid character: {value!r}")
    if value.startswith("/") or re.match(r"^[A-Za-z]:", value):
        raise PatchFormatError(f"{name} must be relative: {value!r}")
    if any(part in ("", "..", ".") for part in value.split("/")):
        raise PatchFormatError(f"{name} is not a normalised relative path: {value!r}")


def _check_text(text: object) -> str:
    if not isinstance(text, str):
        raise TypeError(f"patch text must be a str, not {type(text).__name__}")
    return text


def _unquote(token: str) -> str:
    """Decode a Git C-style quoted path (the token includes both quotes)."""
    body = token[1:-1]
    out = bytearray()
    i = 0
    while i < len(body):
        ch = body[i]
        if ch != "\\":
            out.extend(ch.encode("utf-8"))
            i += 1
            continue
        i += 1
        if i >= len(body):
            raise PatchFormatError(f"dangling escape in quoted path: {token!r}")
        nxt = body[i]
        if nxt in _ESCAPES:
            out.append(_ESCAPES[nxt])
            i += 1
        elif _OCTAL_RE.fullmatch(body[i : i + 3]):
            value = int(body[i : i + 3], 8)
            if value > 0xFF:
                raise PatchFormatError(f"octal escape out of range: {token!r}")
            out.append(value)
            i += 3
        else:
            raise PatchFormatError(f"invalid escape in quoted path: {token!r}")
    try:
        return out.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise PatchFormatError(f"quoted path is not UTF-8: {token!r}") from exc


def _strip_side(raw: str, prefix: str) -> str:
    """Turn a ``---``/``+++``/``diff --git`` path token into a repo path."""
    token = raw
    if token.startswith('"'):
        if len(token) < 2 or not token.endswith('"'):
            raise PatchFormatError(f"unterminated quoted path: {raw!r}")
        token = _unquote(token)
    elif "\t" in token:
        # Non-Git diffs append a timestamp after a tab.
        token = token.split("\t", 1)[0]
    if token.startswith(prefix):
        token = token[len(prefix) :]
    return token


def _split_git_header(rest: str) -> tuple[str, str]:
    """Split ``a/X b/Y`` (possibly quoted) into the two raw path tokens."""
    if rest.startswith('"'):
        end = _closing_quote(rest)
        old_raw = rest[: end + 1]
        remainder = rest[end + 1 :]
        if not remainder.startswith(" "):
            raise PatchFormatError(f"malformed diff header: {rest!r}")
        return old_raw, remainder[1:]
    if rest.count(" ") == 0:
        raise PatchFormatError(f"malformed diff header: {rest!r}")
    # Unquoted paths: when both sides are equal the header is "a/P b/P".
    if len(rest) % 2 == 1:
        half = (len(rest) - 1) // 2
        if rest[half] == " " and rest[:half] == rest[half + 1 :]:
            return rest[:half], rest[half + 1 :]
    idx = rest.find(" b/")
    if idx < 0:
        raise PatchFormatError(f"malformed diff header: {rest!r}")
    return rest[:idx], rest[idx + 1 :]


def _closing_quote(text: str) -> int:
    i = 1
    while i < len(text):
        if text[i] == "\\":
            i += 2
            continue
        if text[i] == '"':
            return i
        i += 1
    raise PatchFormatError(f"unterminated quoted path: {text!r}")


# ---------------------------------------------------------------------------
# parser
# ---------------------------------------------------------------------------


@dataclass
class _Record:
    old_raw: str | None = None
    new_raw: str | None = None
    minus_path: str | None = None
    plus_path: str | None = None
    new_file: bool = False
    deleted_file: bool = False
    rename_from: str | None = None
    rename_to: str | None = None
    copy_from: str | None = None
    copy_to: str | None = None
    similarity: int | None = None
    binary: bool = False
    additions: int = 0
    deletions: int = 0
    has_hunk: bool = False
    saw_plus_header: bool = False

    def finish(self) -> FileStat:
        old_path = self.rename_from or self.copy_from
        new_path = self.rename_to or self.copy_to
        if old_path is None:
            old_path = self._side_path("minus")
        if new_path is None:
            new_path = self._side_path("plus")
        if self.deleted_file or (self.plus_path == _DEV_NULL):
            status: Status = "deleted"
            path = old_path or self._required(self.minus_path, "deleted")
        elif self.new_file or (self.minus_path == _DEV_NULL):
            status = "added"
            path = new_path or self._required(self.plus_path, "added")
        elif self.copy_from is not None:
            status = "copied"
            path = new_path or self._required(self.plus_path, "copied")
        elif self.rename_from is not None:
            status = "renamed"
            path = new_path or self._required(self.plus_path, "renamed")
        else:
            status = "modified"
            path = new_path or self._required(self.plus_path, "modified")
        if status in ("renamed", "copied"):
            source = old_path
        else:
            source = None
        return FileStat(
            path=path,
            status=status,
            additions=self.additions,
            deletions=self.deletions,
            old_path=source,
            similarity=self.similarity,
            binary=self.binary,
        )

    def _side_path(self, side: str) -> str | None:
        if side == "minus":
            return self.minus_path if self.minus_path not in (None, _DEV_NULL) else None
        return self.plus_path if self.plus_path not in (None, _DEV_NULL) else None

    @staticmethod
    def _required(value: str | None, status: str) -> str:
        if value is None or value == _DEV_NULL:
            raise PatchFormatError(f"{status} record has no usable path")
        return value


def parse_git_patch(text: str) -> PatchStat:
    """Parse a unified git diff into per-file statistics.

    Empty text yields an empty :class:`PatchStat`.  Raises :class:`TypeError`
    for non-``str`` input and :class:`PatchFormatError` (a ``ValueError``) for
    malformed headers, unsafe paths, or hunks whose bodies disagree with their
    ``@@`` line counts.
    """
    text = _check_text(text)
    records: list[FileStat] = []
    current: _Record | None = None
    remaining_old = 0
    remaining_new = 0
    in_hunk = False

    def close() -> None:
        nonlocal current
        if current is not None:
            records.append(current.finish())
        current = None

    lines = text.split("\n")
    if lines and lines[-1] == "":
        lines.pop()

    for lineno, line in enumerate(lines, start=1):
        if in_hunk and remaining_old <= 0 and remaining_new <= 0:
            in_hunk = False
        if in_hunk:
            if line.startswith("\\"):
                continue  # "\ No newline at end of file"
            if line.startswith("+"):
                current.additions += 1
                remaining_new -= 1
            elif line.startswith("-"):
                current.deletions += 1
                remaining_old -= 1
            elif line.startswith(" ") or line == "":
                remaining_old -= 1
                remaining_new -= 1
            else:
                raise PatchFormatError(f"line {lineno}: unexpected hunk line {line!r}")
            if remaining_old < 0 or remaining_new < 0:
                raise PatchFormatError(f"line {lineno}: hunk has more lines than its header announces")
            continue

        if line.startswith(_DIFF_GIT):
            close()
            old_raw, new_raw = _split_git_header(line[len(_DIFF_GIT) :])
            current = _Record(old_raw=old_raw, new_raw=new_raw)
            current.minus_path = _strip_side(old_raw, "a/")
            current.plus_path = _strip_side(new_raw, "b/")
            continue

        if line.startswith("@@"):
            if current is None:
                # Plain unified diff without a ``diff --git`` header.
                raise PatchFormatError(f"line {lineno}: hunk header before any file header")
            match = _HUNK_RE.match(line)
            if match is None:
                raise PatchFormatError(f"line {lineno}: malformed hunk header {line!r}")
            try:
                remaining_old = int(match.group("old_count") or "1")
                remaining_new = int(match.group("new_count") or "1")
            except ValueError as exc:
                raise PatchFormatError(f"line {lineno}: hunk count too large") from exc
            current.has_hunk = True
            in_hunk = remaining_old > 0 or remaining_new > 0
            continue

        if (
            current is not None
            and current.has_hunk
            and line[:1] in ("+", " ", "-")
            and not line.startswith(("--- ", "+++ "))
        ):
            raise PatchFormatError(f"line {lineno}: hunk line outside any hunk: {line!r}")

        if line.startswith("--- ") and (current is None or current.has_hunk or current.saw_plus_header):
            # A bare ``---`` header starts a new record in a non-git diff.
            close()
            current = _Record()
        if current is None:
            continue  # preamble such as commit message text

        if line.startswith("--- "):
            current.minus_path = _strip_side(line[4:], "a/")
            current.old_raw = line[4:]
        elif line.startswith("+++ "):
            current.plus_path = _strip_side(line[4:], "b/")
            current.new_raw = line[4:]
            current.saw_plus_header = True
        elif line.startswith("new file mode"):
            current.new_file = True
        elif line.startswith("deleted file mode"):
            current.deleted_file = True
        elif line.startswith("rename from "):
            current.rename_from = _strip_side(line[len("rename from ") :], "")
        elif line.startswith("rename to "):
            current.rename_to = _strip_side(line[len("rename to ") :], "")
        elif line.startswith("copy from "):
            current.copy_from = _strip_side(line[len("copy from ") :], "")
        elif line.startswith("copy to "):
            current.copy_to = _strip_side(line[len("copy to ") :], "")
        elif line.startswith("similarity index") or line.startswith("dissimilarity index"):
            match = _SIMILARITY_RE.match(line)
            if match is None:
                raise PatchFormatError(f"line {lineno}: malformed similarity line {line!r}")
            if line.startswith("similarity index"):
                pct = int(match.group("pct"))
                if pct > 100:
                    raise PatchFormatError(f"line {lineno}: similarity above 100%")
                current.similarity = pct
        elif line.startswith("Binary files ") or line == "GIT binary patch":
            current.binary = True
        # Other extended headers (index, old/new mode, etc.) carry no counts.

    if remaining_old > 0 or remaining_new > 0:
        raise PatchFormatError("patch ends inside a hunk; its body is shorter than the header announces")
    close()
    return PatchStat(files=tuple(sorted(records, key=lambda r: (r.path, r.old_path or ""))))


# ---------------------------------------------------------------------------
# allowlist checks
# ---------------------------------------------------------------------------


def _validate_allowlist(allowlist: object) -> tuple[str, ...]:
    if isinstance(allowlist, (str, bytes)) or not isinstance(allowlist, Iterable):
        raise TypeError("allowlist must be an iterable of str patterns")
    entries = tuple(allowlist)
    for entry in entries:
        if not isinstance(entry, str):
            raise TypeError(f"allowlist entries must be str, not {type(entry).__name__}")
        if not entry.strip():
            raise ValueError("allowlist entries must not be empty")
        normalised = entry[:-1] if entry.endswith("/") else entry
        if normalised.startswith("/") or any(part in ("", "..") for part in normalised.split("/")):
            raise ValueError(f"allowlist entry must be a relative pattern: {entry!r}")
    return entries


def is_path_allowed(path: str, allowlist: Iterable[str]) -> bool:
    """Return True when ``path`` matches an allowlist entry.

    An entry matches when it equals the path, when it is a glob pattern that
    matches the whole path (``fnmatch`` semantics, case-sensitive), or when it
    names a directory (with or without a trailing ``/``) containing the path.
    """
    _check_safe_path(path, "path")
    for entry in _validate_allowlist(allowlist):
        if path == entry or path == entry.rstrip("/"):
            return True
        if entry.endswith("/") and path.startswith(entry):
            return True
        if not entry.endswith("/") and path.startswith(entry + "/"):
            return True
        if fnmatch.fnmatchcase(path, entry):
            return True
    return False


def disallowed_paths(stat: PatchStat, allowlist: Iterable[str]) -> tuple[str, ...]:
    """Return sorted unique paths touched by ``stat`` that the allowlist rejects.

    Both sides of a rename or copy are checked, so moving a file out of an
    allowed directory is reported.
    """
    if not isinstance(stat, PatchStat):
        raise TypeError("stat must be a PatchStat")
    entries = _validate_allowlist(allowlist)
    bad: set[str] = set()
    for item in stat.files:
        for path in item.touched_paths:
            if not is_path_allowed(path, entries):
                bad.add(path)
    return tuple(sorted(bad))
