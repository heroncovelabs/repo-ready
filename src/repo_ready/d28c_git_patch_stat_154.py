"""Per-file statistics for unified git diffs (variant d28c-154).

The module parses the subset of unified-diff syntax emitted by ``git diff``:
``diff --git`` headers, mode / index / similarity metadata, ``rename`` and
``copy`` records, ``---``/``+++`` file headers with ``/dev/null`` markers,
C-style quoted paths, binary markers and ``@@`` hunks.

For every file it reports the status, the repository-relative paths, the
number of added and deleted lines and the rename similarity.  Malformed input
is rejected with :class:`PatchParseError` instead of being skipped.

The module is standard-library only and deterministic: files are returned
sorted by ``(path, old_path, status)``.

:func:`check_allowlist` classifies files against glob patterns.  ``*`` and
``?`` never cross a ``/``; a ``**`` segment matches any number of directories.
A file is allowed only when every path it touches (both sides of a rename or
copy) matches at least one pattern.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Literal

__all__ = [
    "AllowlistResult",
    "FileStat",
    "PatchParseError",
    "PatchStat",
    "PatchStatError",
    "Status",
    "check_allowlist",
    "parse_patch",
]

Status = Literal["added", "deleted", "modified", "renamed", "copied"]

_STATUSES: frozenset[str] = frozenset({"added", "deleted", "modified", "renamed", "copied"})
_RENAME_STATUSES: frozenset[str] = frozenset({"renamed", "copied"})
_MAX_SIMILARITY = 100

_DIFF_GIT = "diff --git "
_DEV_NULL = "/dev/null"
_HUNK_RE = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@(?: .*)?$")
_MODE_RE = re.compile(r"^(?:old mode|new mode|deleted file mode|new file mode) [0-7]{6}$")
_INDEX_RE = re.compile(r"^index [0-9a-fA-F]+\.\.[0-9a-fA-F]+(?: [0-7]{6})?$")
_SIMILARITY_RE = re.compile(r"^(dis)?similarity index (\d{1,3})%$")

_ESCAPES: dict[str, int] = {
    "a": 0x07,
    "b": 0x08,
    "t": 0x09,
    "n": 0x0A,
    "v": 0x0B,
    "f": 0x0C,
    "r": 0x0D,
    "\\": 0x5C,
    '"': 0x22,
}


class PatchStatError(ValueError):
    """Raised for invalid arguments: bad paths, counts, statuses or patterns."""


class PatchParseError(PatchStatError):
    """Raised when diff text is malformed. Includes the 1-based line number."""


def _check_repo_path(path: object, what: str) -> str:
    if not isinstance(path, str):
        raise TypeError(f"{what} must be a string, not {type(path).__name__}")
    if not path:
        raise PatchStatError(f"{what} must not be empty")
    if "\x00" in path or "\n" in path:
        raise PatchStatError(f"{what} contains NUL or newline: {path!r}")
    if path.startswith("/"):
        raise PatchStatError(f"{what} must be repository-relative: {path!r}")
    for segment in path.split("/"):
        if segment in ("", ".", ".."):
            raise PatchStatError(f"{what} has an invalid segment: {path!r}")
    return path


def _check_int(value: object, what: str, *, low: int, high: int | None = None) -> int:
    if not isinstance(value, int) or isinstance(value, bool):
        raise TypeError(f"{what} must be an int, not {type(value).__name__}")
    if value < low or (high is not None and value > high):
        raise PatchStatError(f"{what} is out of range: {value}")
    return value


@dataclass(frozen=True)
class FileStat:
    """Change statistics for one file.

    ``path`` is the destination path (the new side); ``old_path`` is set only
    for renames and copies.  ``similarity`` is the git similarity percentage
    for renames and copies, otherwise ``None``.
    """

    path: str
    status: Status
    additions: int = 0
    deletions: int = 0
    old_path: str | None = None
    similarity: int | None = None

    def __post_init__(self) -> None:
        _check_repo_path(self.path, "path")
        if not isinstance(self.status, str) or self.status not in _STATUSES:
            raise PatchStatError(f"unknown status: {self.status!r}")
        _check_int(self.additions, "additions", low=0)
        _check_int(self.deletions, "deletions", low=0)
        if self.status in _RENAME_STATUSES:
            if self.old_path is None:
                raise PatchStatError(f"{self.status} file needs old_path")
            _check_repo_path(self.old_path, "old_path")
            if self.old_path == self.path:
                raise PatchStatError(f"{self.status} file must change its path")
            if self.similarity is not None:
                _check_int(self.similarity, "similarity", low=0, high=_MAX_SIMILARITY)
        else:
            if self.old_path is not None:
                raise PatchStatError(f"{self.status} file must not have old_path")
            if self.similarity is not None:
                raise PatchStatError(f"{self.status} file must not have similarity")
        if self.status == "added" and self.deletions:
            raise PatchStatError("added file cannot have deletions")
        if self.status == "deleted" and self.additions:
            raise PatchStatError("deleted file cannot have additions")

    @property
    def is_rename(self) -> bool:
        return self.status == "renamed"

    @property
    def touched_paths(self) -> tuple[str, ...]:
        """Every repository path this record touches, both sides included."""
        if self.old_path is None:
            return (self.path,)
        return (self.old_path, self.path)


def _sort_key(item: FileStat) -> tuple[str, str, str]:
    return (item.path, item.old_path or "", item.status)


@dataclass(frozen=True)
class PatchStat:
    """Parsed diff: files sorted by ``(path, old_path, status)``."""

    files: tuple[FileStat, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.files, tuple):
            raise TypeError("files must be a tuple of FileStat")
        for item in self.files:
            if not isinstance(item, FileStat):
                raise TypeError("files must contain only FileStat items")
        if tuple(sorted(self.files, key=_sort_key)) != self.files:
            raise PatchStatError("files must be sorted by (path, old_path, status)")
        seen: set[str] = set()
        for item in self.files:
            if item.path in seen:
                raise PatchStatError(f"duplicate path: {item.path!r}")
            seen.add(item.path)

    @property
    def total_additions(self) -> int:
        return sum(item.additions for item in self.files)

    @property
    def total_deletions(self) -> int:
        return sum(item.deletions for item in self.files)

    @property
    def paths(self) -> tuple[str, ...]:
        return tuple(item.path for item in self.files)


@dataclass
class _Section:
    """Mutable state for one file while its diff lines are being read."""

    git_a: str | None = None
    git_b: str | None = None
    has_old: bool = False
    old: str | None = None
    has_new: bool = False
    new: str | None = None
    rename_from: str | None = None
    rename_to: str | None = None
    copy_from: str | None = None
    copy_to: str | None = None
    similarity: int | None = None
    new_file: bool = False
    deleted_file: bool = False
    binary: bool = False
    seen_hunk: bool = False
    additions: int = 0
    deletions: int = 0
    old_left: int = 0
    new_left: int = 0


def parse_patch(text: str) -> PatchStat:
    """Parse ``git diff`` output into per-file statistics.

    Empty text (or text with only blank lines) yields an empty ``PatchStat``.
    Raises ``TypeError`` for non-string input and :class:`PatchParseError` for
    malformed diff text.
    """
    if not isinstance(text, str):
        raise TypeError(f"text must be a string, not {type(text).__name__}")

    lines = text.split("\n")
    sections: list[_Section] = []
    current: _Section | None = None
    index = 0
    while index < len(lines):
        line = lines[index]
        lineno = index + 1
        index += 1
        if current is not None and (current.old_left > 0 or current.new_left > 0):
            _consume_hunk_line(current, line, lineno)
            continue
        if current is not None and current.binary and not line.startswith(_DIFF_GIT):
            continue
        if line == "":
            continue
        try:
            if line.startswith(_DIFF_GIT):
                current = _Section()
                sections.append(current)
                current.git_a, current.git_b = _split_git_header(line[len(_DIFF_GIT) :])
            elif line.startswith("@@ "):
                if current is None or not (current.has_old and current.has_new):
                    raise PatchParseError("hunk before file header")
                _start_hunk(current, line)
            elif line.startswith("\\"):
                if current is None or not current.seen_hunk:
                    raise PatchParseError("misplaced '\\' marker")
            elif line.startswith("--- "):
                if current is None or current.has_old:
                    current = _Section()
                    sections.append(current)
                current.has_old = True
                current.old = _parse_side(line[4:], "a/")
            elif line.startswith("+++ "):
                if current is None or not current.has_old or current.has_new or current.seen_hunk:
                    raise PatchParseError("'+++' without preceding '---'")
                current.has_new = True
                current.new = _parse_side(line[4:], "b/")
            elif current is None or current.has_old:
                raise PatchParseError(f"unexpected line: {line[:60]!r}")
            elif line.startswith("rename from "):
                current.rename_from = _parse_bare_path(line[len("rename from ") :])
            elif line.startswith("rename to "):
                current.rename_to = _parse_bare_path(line[len("rename to ") :])
            elif line.startswith("copy from "):
                current.copy_from = _parse_bare_path(line[len("copy from ") :])
            elif line.startswith("copy to "):
                current.copy_to = _parse_bare_path(line[len("copy to ") :])
            elif line.startswith("new file mode "):
                _check_mode(line)
                current.new_file = True
            elif line.startswith("deleted file mode "):
                _check_mode(line)
                current.deleted_file = True
            elif line.startswith(("old mode ", "new mode ")):
                _check_mode(line)
            elif _INDEX_RE.match(line):
                pass
            elif (similarity := _SIMILARITY_RE.match(line)) is not None:
                if similarity.group(1) is None:
                    current.similarity = _check_int(
                        int(similarity.group(2)), "similarity", low=0, high=_MAX_SIMILARITY
                    )
            elif line.startswith("Binary files ") or line == "GIT binary patch":
                current.binary = True
            else:
                raise PatchParseError(f"unexpected line: {line[:60]!r}")
        except PatchStatError as exc:
            raise PatchParseError(f"line {lineno}: {exc}") from None

    for section in sections:
        if section.old_left > 0 or section.new_left > 0:
            raise PatchParseError("diff ends inside a hunk")

    stats = [_finish_section(section) for section in sections]
    seen: set[str] = set()
    for item in stats:
        if item.path in seen:
            raise PatchParseError(f"duplicate file record for path {item.path!r}")
        seen.add(item.path)
    return PatchStat(files=tuple(sorted(stats, key=_sort_key)))


def _consume_hunk_line(section: _Section, line: str, lineno: int) -> None:
    marker = line[:1]
    try:
        if marker == "+":
            section.additions += 1
            section.new_left -= 1
        elif marker == "-":
            section.deletions += 1
            section.old_left -= 1
        elif marker == " " or line == "":
            section.old_left -= 1
            section.new_left -= 1
        elif marker == "\\":
            return
        else:
            raise PatchParseError("hunk line has an invalid prefix")
        if section.old_left < 0 or section.new_left < 0:
            raise PatchParseError("hunk has more lines than its header declares")
    except PatchStatError as exc:
        raise PatchParseError(f"line {lineno}: {exc}") from None


def _start_hunk(section: _Section, line: str) -> None:
    match = _HUNK_RE.match(line)
    if match is None:
        raise PatchParseError(f"malformed hunk header: {line[:60]!r}")
    old_count = int(match.group(2)) if match.group(2) is not None else 1
    new_count = int(match.group(4)) if match.group(4) is not None else 1
    section.seen_hunk = True
    section.old_left = old_count
    section.new_left = new_count


def _check_mode(line: str) -> None:
    if not _MODE_RE.match(line):
        raise PatchParseError(f"malformed mode line: {line[:60]!r}")


def _split_git_header(rest: str) -> tuple[str, str]:
    """Split the ``a/<old> b/<new>`` part of a ``diff --git`` line."""
    if rest.startswith('"'):
        old_raw, after = _unquote(rest)
        if not after.startswith(" "):
            raise PatchParseError("malformed diff --git header")
        after = after[1:]
        new_raw = _unquote(after)[0] if after.startswith('"') else after
    else:
        old_raw, new_raw = _split_plain_header(rest)
    if not old_raw.startswith("a/") or not new_raw.startswith("b/"):
        raise PatchParseError("diff --git paths need a/ and b/ prefixes")
    return (
        _check_repo_path(old_raw[2:], "path"),
        _check_repo_path(new_raw[2:], "path"),
    )


def _split_plain_header(rest: str) -> tuple[str, str]:
    if not rest.startswith("a/"):
        raise PatchParseError("diff --git paths need a/ and b/ prefixes")
    splits = [pos for pos in range(len(rest)) if rest.startswith(" b/", pos)]
    if len(splits) == 1:
        pos = splits[0]
        return rest[:pos], rest[pos + 1 :]
    # Both names may contain " b/"; the unchanged-name case has equal halves.
    for pos in splits:
        left, right = rest[:pos], rest[pos + 1 :]
        if left[2:] == right[2:]:
            return left, right
    raise PatchParseError("ambiguous diff --git header")


def _parse_side(raw: str, prefix: str) -> str | None:
    """Parse the path part of a ``---``/``+++`` line; ``None`` for /dev/null."""
    token = raw.split("\t", 1)[0]
    if token == _DEV_NULL:
        return None
    if token.startswith('"'):
        token = _unquote(token)[0]
    if not token.startswith(prefix):
        raise PatchParseError(f"file header needs a {prefix} prefix: {token[:60]!r}")
    return _check_repo_path(token[len(prefix) :], "path")


def _parse_bare_path(raw: str) -> str:
    token = raw
    if token.startswith('"'):
        token = _unquote(token)[0]
    return _check_repo_path(token, "path")


def _unquote(text: str) -> tuple[str, str]:
    """Decode a C-style quoted path at the start of ``text``.

    Returns ``(decoded, remainder)``.  Octal escapes are UTF-8 bytes.
    """
    if not text.startswith('"'):
        raise PatchParseError("expected a quoted path")
    out = bytearray()
    pos = 1
    while pos < len(text):
        ch = text[pos]
        if ch == '"':
            try:
                return out.decode("utf-8"), text[pos + 1 :]
            except UnicodeDecodeError:
                raise PatchParseError("quoted path is not valid UTF-8") from None
        if ch == "\\":
            pos += 1
            if pos >= len(text):
                break
            esc = text[pos]
            if esc in "01234567":
                digits = text[pos : pos + 3]
                if len(digits) != 3 or any(d not in "01234567" for d in digits):
                    raise PatchParseError("malformed octal escape in quoted path")
                value = int(digits, 8)
                if value > 0xFF:
                    raise PatchParseError("octal escape out of range")
                out.append(value)
                pos += 3
                continue
            if esc not in _ESCAPES:
                raise PatchParseError(f"unknown escape in quoted path: \\{esc}")
            out.append(_ESCAPES[esc])
            pos += 1
            continue
        out.extend(ch.encode("utf-8"))
        pos += 1
    raise PatchParseError("unterminated quoted path")


def _finish_section(section: _Section) -> FileStat:
    if section.new_file and section.deleted_file:
        raise PatchParseError("file cannot be both new and deleted")
    if section.rename_from is not None or section.rename_to is not None:
        if section.rename_from is None or section.rename_to is None:
            raise PatchParseError("rename needs both 'from' and 'to' records")
        return _build(section, "renamed", section.rename_from, section.rename_to)
    if section.copy_from is not None or section.copy_to is not None:
        if section.copy_from is None or section.copy_to is None:
            raise PatchParseError("copy needs both 'from' and 'to' records")
        return _build(section, "copied", section.copy_from, section.copy_to)

    if section.has_old or section.has_new:
        if not (section.has_old and section.has_new):
            raise PatchParseError("file header needs both '---' and '+++'")
        if section.old is None and section.new is None:
            raise PatchParseError("file header has no path")
        if section.old is None:
            status: Status = "added"
            path = section.new
            old_path = None
        elif section.new is None:
            status = "deleted"
            path = section.old
            old_path = None
        else:
            if section.old != section.new:
                raise PatchParseError("paths differ without rename or copy records")
            status = "modified"
            path = section.new
            old_path = None
        if (
            (status == "added" and section.deleted_file)
            or (status == "deleted" and section.new_file)
            or (status == "modified" and (section.new_file or section.deleted_file))
        ):
            raise PatchParseError("file mode record disagrees with file header")
        assert path is not None
        return _make(section, status, path, old_path)

    if section.git_a is None or section.git_b is None:
        raise PatchParseError("file section has no path")
    if section.git_a != section.git_b:
        raise PatchParseError("diff --git paths differ without rename or copy records")
    if section.new_file:
        status = "added"
    elif section.deleted_file:
        status = "deleted"
    else:
        status = "modified"
    return _make(section, status, section.git_b, None)


def _build(section: _Section, status: Literal["renamed", "copied"], old: str, new: str) -> FileStat:
    if section.new_file or section.deleted_file:
        raise PatchParseError("rename or copy cannot carry new/deleted file mode")
    return _make(section, status, new, old)


def _make(section: _Section, status: Status, path: str, old_path: str | None) -> FileStat:
    similarity = section.similarity if status in _RENAME_STATUSES else None
    try:
        return FileStat(
            path=path,
            status=status,
            additions=section.additions,
            deletions=section.deletions,
            old_path=old_path,
            similarity=similarity,
        )
    except PatchStatError as exc:
        raise PatchParseError(str(exc)) from None


# ---------------------------------------------------------------- allowlist


@dataclass(frozen=True)
class AllowlistResult:
    """Files split by whether every touched path matches an allowlist pattern."""

    allowed: tuple[FileStat, ...]
    disallowed: tuple[FileStat, ...]

    @property
    def ok(self) -> bool:
        return not self.disallowed


def _compile_pattern(pattern: object) -> re.Pattern[str]:
    if not isinstance(pattern, str):
        raise TypeError(f"allowlist pattern must be a string, not {type(pattern).__name__}")
    if not pattern:
        raise PatchStatError("allowlist pattern must not be empty")
    if "\x00" in pattern or "\n" in pattern:
        raise PatchStatError(f"allowlist pattern contains NUL or newline: {pattern!r}")
    if pattern.startswith("/"):
        raise PatchStatError(f"allowlist pattern must be repository-relative: {pattern!r}")
    segments = pattern.split("/")
    parts: list[str] = []
    for position, segment in enumerate(segments):
        last = position == len(segments) - 1
        if segment in ("", ".", ".."):
            raise PatchStatError(f"allowlist pattern has an invalid segment: {pattern!r}")
        if segment == "**":
            parts.append(".*" if last else "(?:[^/]+/)*")
            continue
        body = "".join(
            "[^/]*" if ch == "*" else "[^/]" if ch == "?" else re.escape(ch) for ch in segment
        )
        parts.append(body if last else body + "/")
    return re.compile("".join(parts))


def check_allowlist(
    files: PatchStat | Iterable[FileStat],
    patterns: Sequence[str],
) -> AllowlistResult:
    """Split ``files`` into allowed and disallowed records.

    ``patterns`` must be a list or tuple of glob strings.  An empty list
    allows nothing.  Results keep the deterministic ``PatchStat`` ordering.
    """
    if isinstance(patterns, str) or not isinstance(patterns, (list, tuple)):
        raise TypeError("patterns must be a list or tuple of strings")
    compiled = [_compile_pattern(pattern) for pattern in patterns]

    if isinstance(files, PatchStat):
        items: tuple[FileStat, ...] = files.files
    elif isinstance(files, (str, bytes)):
        raise TypeError("files must be a PatchStat or an iterable of FileStat")
    else:
        items = tuple(files)
    for item in items:
        if not isinstance(item, FileStat):
            raise TypeError("files must contain only FileStat items")

    allowed: list[FileStat] = []
    disallowed: list[FileStat] = []
    for item in sorted(items, key=_sort_key):
        if all(any(rx.fullmatch(path) for rx in compiled) for path in item.touched_paths):
            allowed.append(item)
        else:
            disallowed.append(item)
    return AllowlistResult(allowed=tuple(allowed), disallowed=tuple(disallowed))
