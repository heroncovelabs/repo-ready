"""Per-file statistics for a unified ``git diff`` (variant d28c-134).

``parse_patch_stat`` reads the text of a git patch produced with the default
``a/`` and ``b/`` prefixes and reports, for every file record, its additions,
deletions, status (added, deleted, modified, renamed, copied), similarity for
renames and copies, and whether it is binary.  ``check_allowlist`` reports the
paths of a parsed patch that match none of a set of glob patterns.

Results are deterministic: files are sorted by ``(path, old_path)`` and every
invalid input raises an exception instead of being guessed at.

Standard library only.  Errors:

- ``TypeError`` for arguments of the wrong type;
- ``PatchParseError`` (a ``ValueError``) for malformed patch text;
- ``ValueError`` for invalid constructor arguments of the records below.
"""

from __future__ import annotations

import fnmatch
import re
from collections.abc import Iterable
from dataclasses import dataclass

__all__ = [
    "FileStat",
    "PatchParseError",
    "PatchStat",
    "STATUSES",
    "check_allowlist",
    "parse_patch_stat",
]

STATUSES = ("added", "deleted", "modified", "renamed", "copied")

_DIFF_GIT = "diff --git "
_DEV_NULL = "/dev/null"
_HUNK_RE = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@(?: .*)?$")
_INDEX_RE = re.compile(r"^index [0-9a-fA-F]+\.\.[0-9a-fA-F]+(?: \d{6})?$")
_MODE_RE = re.compile(r"^(?:old mode|new mode|new file mode|deleted file mode) \d{6}$")
_SIMILARITY_RE = re.compile(r"^(?:dis)?similarity index (\d{1,3})%$")
_QUOTE_ESCAPES = {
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
_OCTAL = frozenset("01234567")


class PatchParseError(ValueError):
    """Raised when patch text is malformed; the message names the line number."""


def _check_repo_path(value: object, field: str) -> str:
    """Validate a repository-relative POSIX path and return it."""
    if type(value) is not str:
        raise TypeError(f"{field} must be a str, not {type(value).__name__}")
    if value == "":
        raise ValueError(f"{field} must not be empty")
    if "\x00" in value or "\n" in value:
        raise ValueError(f"{field} must not contain NUL or newline characters")
    if value.startswith("/"):
        raise ValueError(f"{field} must be relative, got {value!r}")
    for segment in value.split("/"):
        if segment in ("", ".", ".."):
            raise ValueError(f"{field} has an invalid segment: {value!r}")
    return value


def _check_count(value: object, field: str) -> int:
    if type(value) is not int:
        raise TypeError(f"{field} must be an int, not {type(value).__name__}")
    if value < 0:
        raise ValueError(f"{field} must be >= 0, got {value}")
    return value


@dataclass(frozen=True)
class FileStat:
    """Statistics for one file record of a patch.

    ``new_path`` is the path after the change (``None`` for a deletion) and
    ``old_path`` the path before it (``None`` for an addition, and set only for
    renames and copies).  ``path`` is the new path, or the old path for a
    deletion.  ``similarity`` is the 0-100 score git reports for renames and
    copies and ``None`` otherwise.
    """

    old_path: str | None
    new_path: str | None
    status: str
    additions: int
    deletions: int
    similarity: int | None = None
    binary: bool = False

    def __post_init__(self) -> None:
        if type(self.status) is not str:
            raise TypeError("status must be a str")
        if self.status not in STATUSES:
            raise ValueError(f"status must be one of {STATUSES}, got {self.status!r}")
        if self.old_path is not None:
            _check_repo_path(self.old_path, "old_path")
        if self.new_path is not None:
            _check_repo_path(self.new_path, "new_path")
        if self.old_path is None and self.new_path is None:
            raise ValueError("a file record needs at least one path")
        if type(self.binary) is not bool:
            raise TypeError("binary must be a bool")
        _check_count(self.additions, "additions")
        _check_count(self.deletions, "deletions")

        if self.status in ("renamed", "copied"):
            if self.old_path is None or self.new_path is None:
                raise ValueError(f"{self.status} records need old_path and new_path")
            if self.old_path == self.new_path:
                raise ValueError(f"{self.status} records need different paths")
            if self.similarity is None:
                raise ValueError(f"{self.status} records need a similarity")
        else:
            if self.similarity is not None:
                raise ValueError(f"{self.status} records must not set similarity")
            if self.status == "added" and (self.old_path is not None or self.new_path is None):
                raise ValueError("added records need new_path only")
            if self.status == "deleted" and (self.old_path is None or self.new_path is not None):
                raise ValueError("deleted records need old_path only")
            if self.status == "modified" and (self.old_path is None or self.old_path != self.new_path):
                raise ValueError("modified records need the same old_path and new_path")
        if self.similarity is not None:
            if type(self.similarity) is not int:
                raise TypeError("similarity must be an int or None")
            if not 0 <= self.similarity <= 100:
                raise ValueError(f"similarity must be within 0..100, got {self.similarity}")

    @property
    def path(self) -> str:
        """The path this record is about: the new path, or the old one for a deletion."""
        return self.new_path if self.new_path is not None else str(self.old_path)

    @property
    def paths(self) -> tuple[str, ...]:
        """Every path the record touches, old side first."""
        return tuple(p for p in (self.old_path, self.new_path) if p is not None)


@dataclass(frozen=True)
class PatchStat:
    """Parsed statistics for a whole patch; ``files`` is sorted by ``(path, old_path)``."""

    files: tuple[FileStat, ...] = ()

    def __post_init__(self) -> None:
        if type(self.files) is not tuple:
            raise TypeError("files must be a tuple of FileStat")
        for record in self.files:
            if type(record) is not FileStat:
                raise TypeError("files must contain only FileStat records")
        ordered = tuple(sorted(self.files, key=_sort_key))
        seen: set[str] = set()
        for record in ordered:
            if record.path in seen:
                raise ValueError(f"duplicate file record for {record.path!r}")
            seen.add(record.path)
        object.__setattr__(self, "files", ordered)

    @property
    def total_additions(self) -> int:
        return sum(record.additions for record in self.files)

    @property
    def total_deletions(self) -> int:
        return sum(record.deletions for record in self.files)


def _sort_key(record: FileStat) -> tuple[str, str]:
    return (record.path, record.old_path or "")


def _unquote(text: str, lineno: int) -> tuple[str, int]:
    """Decode a C-quoted git path starting at ``text[0] == '"'``.

    Returns the decoded path and the index just past the closing quote.
    """
    raw = bytearray()
    index = 1
    while index < len(text):
        char = text[index]
        if char == '"':
            try:
                return raw.decode("utf-8"), index + 1
            except UnicodeDecodeError as exc:
                raise PatchParseError(f"line {lineno}: quoted path is not UTF-8") from exc
        if char == "\\":
            nxt = text[index + 1 : index + 2]
            if nxt in _QUOTE_ESCAPES:
                raw.append(_QUOTE_ESCAPES[nxt])
                index += 2
                continue
            digits = text[index + 1 : index + 4]
            if len(digits) == 3 and all(d in _OCTAL for d in digits):
                value = int(digits, 8)
                if value > 0xFF:
                    raise PatchParseError(f"line {lineno}: octal escape out of range")
                raw.append(value)
                index += 4
                continue
            raise PatchParseError(f"line {lineno}: invalid escape in quoted path")
        raw.extend(char.encode("utf-8"))
        index += 1
    raise PatchParseError(f"line {lineno}: unterminated quoted path")


def _strip_side(value: str, prefix: str, lineno: int) -> str:
    if not value.startswith(prefix):
        raise PatchParseError(f"line {lineno}: path must start with {prefix!r}")
    return value[len(prefix) :]


def _parse_header(rest: str, lineno: int) -> tuple[str, str]:
    """Parse the ``a/<old> b/<new>`` part of a ``diff --git`` line."""
    candidates: list[tuple[str, str]] = []
    for index, char in enumerate(rest):
        if char != " ":
            continue
        try:
            first = _parse_token(rest[:index], lineno, allow_timestamp=False)
            second = _parse_token(rest[index + 1 :], lineno, allow_timestamp=False)
        except PatchParseError:
            continue
        if first is None or second is None:
            continue
        if first.startswith("a/") and second.startswith("b/"):
            candidates.append((first[2:], second[2:]))
    if not candidates:
        raise PatchParseError(f"line {lineno}: cannot parse diff --git paths")
    same = [pair for pair in candidates if pair[0] == pair[1]]
    chosen = same if same else candidates
    if len(chosen) != 1:
        raise PatchParseError(f"line {lineno}: ambiguous diff --git paths")
    old, new = chosen[0]
    for label, value in (("old", old), ("new", new)):
        try:
            _check_repo_path(value, label)
        except (TypeError, ValueError) as exc:
            raise PatchParseError(f"line {lineno}: {exc}") from exc
    return old, new


def _parse_token(text: str, lineno: int, *, allow_timestamp: bool) -> str | None:
    """Parse one file token of a ``---``/``+++`` line or a header.

    Returns ``None`` for ``/dev/null``.  Quoted tokens are decoded; a trailing
    tab-separated timestamp is accepted only when ``allow_timestamp`` is set.
    """
    if text.startswith('"'):
        value, end = _unquote(text, lineno)
        tail = text[end:]
        if tail and not (allow_timestamp and tail.startswith("\t")):
            raise PatchParseError(f"line {lineno}: unexpected text after quoted path")
    else:
        value = text.split("\t", 1)[0] if allow_timestamp else text
    if value == _DEV_NULL:
        return None
    if value == "":
        raise PatchParseError(f"line {lineno}: empty path")
    return value


@dataclass
class _Section:
    """Accumulates the lines of one ``diff --git`` record."""

    header_old: str
    header_new: str
    lineno: int
    minus_seen: bool = False
    minus: str | None = None
    plus_seen: bool = False
    plus: str | None = None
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

    def finish(self) -> FileStat:
        where = f"line {self.lineno}"
        if (self.rename_from is None) != (self.rename_to is None):
            raise PatchParseError(f"{where}: rename record needs both from and to")
        if (self.copy_from is None) != (self.copy_to is None):
            raise PatchParseError(f"{where}: copy record needs both from and to")
        if self.rename_from is not None and self.copy_from is not None:
            raise PatchParseError(f"{where}: record is both rename and copy")
        if self.minus_seen != self.plus_seen:
            raise PatchParseError(f"{where}: '---' and '+++' must come together")
        if self.new_file and self.deleted_file:
            raise PatchParseError(f"{where}: record is both new and deleted")

        paired_from = self.rename_from if self.rename_from is not None else self.copy_from
        paired_to = self.rename_to if self.rename_to is not None else self.copy_to
        status: str
        if paired_from is not None:
            status = "renamed" if self.rename_from is not None else "copied"
            old_path: str | None = paired_from
            new_path: str | None = paired_to
            if self.similarity is None:
                raise PatchParseError(f"{where}: {status} record needs a similarity index")
        else:
            if self.minus_seen:
                old_path, new_path = self.minus, self.plus
                if old_path is not None and old_path != self.header_old:
                    raise PatchParseError(f"{where}: '---' path disagrees with diff --git")
                if new_path is not None and new_path != self.header_new:
                    raise PatchParseError(f"{where}: '+++' path disagrees with diff --git")
            else:
                old_path, new_path = self.header_old, self.header_new
                if old_path != new_path:
                    raise PatchParseError(f"{where}: diff --git paths differ without rename")
            if self.new_file or old_path is None:
                old_path = None
            if self.deleted_file or new_path is None:
                new_path = None
            if old_path is not None and new_path is not None and old_path != new_path:
                raise PatchParseError(f"{where}: path changed without rename metadata")
            if old_path is None and new_path is None:
                raise PatchParseError(f"{where}: record has no path")
            if old_path is None:
                status = "added"
            elif new_path is None:
                status = "deleted"
            else:
                status = "modified"

        try:
            return FileStat(
                old_path=old_path,
                new_path=new_path,
                status=status,
                additions=self.additions,
                deletions=self.deletions,
                similarity=self.similarity if status in ("renamed", "copied") else None,
                binary=self.binary,
            )
        except (TypeError, ValueError) as exc:
            raise PatchParseError(f"{where}: {exc}") from exc


def _consume_hunk(lines: list[str], index: int, section: _Section) -> int:
    """Count the body of the hunk whose header is ``lines[index]``.

    Returns the index of the first line after the hunk.
    """
    lineno = index + 1
    match = _HUNK_RE.match(lines[index])
    if match is None:
        raise PatchParseError(f"line {lineno}: malformed hunk header")
    old_left = int(match.group(2)) if match.group(2) is not None else 1
    new_left = int(match.group(4)) if match.group(4) is not None else 1
    index += 1
    additions = 0
    deletions = 0
    while old_left > 0 or new_left > 0:
        if index >= len(lines):
            raise PatchParseError(f"line {lineno}: hunk ends before its counts are met")
        line = lines[index]
        tag = line[:1]
        if tag == " ":
            old_left -= 1
            new_left -= 1
        elif tag == "-":
            old_left -= 1
            deletions += 1
        elif tag == "+":
            new_left -= 1
            additions += 1
        elif tag == "\\":
            index += 1
            continue
        else:
            raise PatchParseError(f"line {index + 1}: unexpected line inside hunk")
        if old_left < 0 or new_left < 0:
            raise PatchParseError(f"line {index + 1}: more lines than the hunk header allows")
        index += 1
    while index < len(lines) and lines[index].startswith("\\"):
        index += 1
    section.additions += additions
    section.deletions += deletions
    return index


def _apply_extended_line(line: str, lineno: int, section: _Section) -> None:
    """Handle one non-hunk header line inside a file record."""
    if line.startswith("--- "):
        if section.minus_seen:
            raise PatchParseError(f"line {lineno}: duplicate '---' line")
        section.minus_seen = True
        section.minus = _parse_side(line[4:], "a/", lineno)
    elif line.startswith("+++ "):
        if section.plus_seen:
            raise PatchParseError(f"line {lineno}: duplicate '+++' line")
        section.plus_seen = True
        section.plus = _parse_side(line[4:], "b/", lineno)
    elif line.startswith("rename from "):
        section.rename_from = _plain_path(line[len("rename from ") :], lineno)
    elif line.startswith("rename to "):
        section.rename_to = _plain_path(line[len("rename to ") :], lineno)
    elif line.startswith("copy from "):
        section.copy_from = _plain_path(line[len("copy from ") :], lineno)
    elif line.startswith("copy to "):
        section.copy_to = _plain_path(line[len("copy to ") :], lineno)
    elif (similarity := _SIMILARITY_RE.match(line)) is not None:
        section.similarity = int(similarity.group(1))
        if section.similarity > 100:
            raise PatchParseError(f"line {lineno}: similarity above 100")
    elif line.startswith("new file mode "):
        if not _MODE_RE.match(line):
            raise PatchParseError(f"line {lineno}: malformed mode line")
        section.new_file = True
    elif line.startswith("deleted file mode "):
        if not _MODE_RE.match(line):
            raise PatchParseError(f"line {lineno}: malformed mode line")
        section.deleted_file = True
    elif _MODE_RE.match(line) or _INDEX_RE.match(line):
        return
    elif line.startswith("Binary files ") and line.endswith(" differ"):
        section.binary = True
    else:
        raise PatchParseError(f"line {lineno}: unrecognised line in diff record")


def _parse_side(text: str, prefix: str, lineno: int) -> str | None:
    value = _parse_token(text, lineno, allow_timestamp=True)
    if value is None:
        return None
    try:
        return _check_repo_path(_strip_side(value, prefix, lineno), "path")
    except (TypeError, ValueError) as exc:
        raise PatchParseError(f"line {lineno}: {exc}") from exc


def _plain_path(text: str, lineno: int) -> str:
    value = _parse_token(text, lineno, allow_timestamp=False)
    if value is None:
        raise PatchParseError(f"line {lineno}: rename path cannot be /dev/null")
    try:
        return _check_repo_path(value, "path")
    except (TypeError, ValueError) as exc:
        raise PatchParseError(f"line {lineno}: {exc}") from exc


def parse_patch_stat(diff_text: str) -> PatchStat:
    """Parse a git unified diff into a :class:`PatchStat`.

    Blank lines between records are ignored.  Each record must start with a
    ``diff --git a/... b/...`` line.  Hunk headers are checked against their
    bodies, so truncated or over-long hunks are errors.  Binary files and
    ``GIT binary patch`` records count as zero additions and deletions.
    """
    if type(diff_text) is not str:
        raise TypeError(f"diff_text must be a str, not {type(diff_text).__name__}")

    lines = diff_text.split("\n")
    if lines and lines[-1] == "":
        lines.pop()

    records: list[FileStat] = []
    index = 0
    while index < len(lines):
        line = lines[index]
        if line == "":
            index += 1
            continue
        if not line.startswith(_DIFF_GIT):
            raise PatchParseError(f"line {index + 1}: expected a 'diff --git' header")
        old, new = _parse_header(line[len(_DIFF_GIT) :], index + 1)
        section = _Section(header_old=old, header_new=new, lineno=index + 1)
        index += 1
        while index < len(lines) and not lines[index].startswith(_DIFF_GIT):
            line = lines[index]
            if line.startswith("@@"):
                index = _consume_hunk(lines, index, section)
                continue
            if line == "":
                index += 1
                continue
            if line == "GIT binary patch":
                section.binary = True
                index += 1
                while index < len(lines) and not lines[index].startswith(_DIFF_GIT):
                    index += 1
                break
            _apply_extended_line(line, index + 1, section)
            index += 1
        records.append(section.finish())

    try:
        return PatchStat(files=tuple(records))
    except ValueError as exc:
        raise PatchParseError(str(exc)) from exc


def check_allowlist(stat: PatchStat, patterns: Iterable[str]) -> tuple[str, ...]:
    """Return the sorted paths of ``stat`` that match none of ``patterns``.

    ``patterns`` are shell-style globs (``fnmatch`` syntax, where ``*`` also
    matches ``/``) matched against every path a record touches, so a rename
    is allowed only if both its old and new paths are allowed.  An empty
    pattern collection allows nothing.
    """
    if type(stat) is not PatchStat:
        raise TypeError(f"stat must be a PatchStat, not {type(stat).__name__}")
    if isinstance(patterns, (str, bytes)) or not isinstance(patterns, Iterable):
        raise TypeError("patterns must be an iterable of str, not a single string")
    compiled: list[str] = []
    for pattern in patterns:
        if type(pattern) is not str:
            raise TypeError("every pattern must be a str")
        if pattern == "" or "\x00" in pattern or pattern.startswith("/"):
            raise ValueError(f"invalid allowlist pattern: {pattern!r}")
        compiled.append(pattern)

    violations: set[str] = set()
    for record in stat.files:
        for path in record.paths:
            if not any(fnmatch.fnmatchcase(path, pattern) for pattern in compiled):
                violations.add(path)
    return tuple(sorted(violations))
