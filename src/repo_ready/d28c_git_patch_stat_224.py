"""Per-file statistics for Git unified diffs (variant d28c-224).

``parse_git_patch`` reads the unified-diff output of ``git diff`` and returns
a :class:`GitPatchStat` holding one :class:`FileStat` per file entry:

- additions and deletions, counted from the hunk bodies (the hunk headers
  drive the count, so ``---``/``+++`` text inside content is not miscounted);
- status: ``added``, ``deleted``, ``modified``, ``renamed`` or ``copied``;
- rename/copy detection from ``rename from``/``rename to`` metadata, with the
  similarity index when Git reports one;
- binary entries (``Binary files ... differ`` or ``GIT binary patch``), which
  count as zero lines.

``check_path_allowlist`` reports changed paths that match none of a list of
glob patterns. Paths are repository-relative POSIX paths; absolute paths,
empty components, ``.``/``..`` components and NUL bytes are rejected with
:class:`MalformedPatchError` (or :class:`ValueError` for direct path checks).

The module uses only the standard library. All output is deterministic: file
entries are sorted by ``(path, old_path)`` and violations are sorted.
"""

from __future__ import annotations

import fnmatch
import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

__all__ = [
    "ADDED",
    "COPIED",
    "DELETED",
    "MODIFIED",
    "RENAMED",
    "FileStat",
    "GitPatchStat",
    "GitPatchStatError",
    "MalformedPatchError",
    "check_path_allowlist",
    "is_allowed_path",
    "parse_git_patch",
]

ADDED = "added"
DELETED = "deleted"
MODIFIED = "modified"
RENAMED = "renamed"
COPIED = "copied"
_STATUSES = frozenset({ADDED, DELETED, MODIFIED, RENAMED, COPIED})

_DEV_NULL = "/dev/null"
_DIFF_GIT = "diff --git "
_HUNK_RE = re.compile(
    r"^@@ -(?P<old_start>\d+)(?:,(?P<old_count>\d+))? "
    r"\+(?P<new_start>\d+)(?:,(?P<new_count>\d+))? @@"
)
_SIMILARITY_RE = re.compile(r"^(?:dis)?similarity index (?P<pct>\d{1,3})%$")
_ESCAPES = {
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


class GitPatchStatError(ValueError):
    """Base class for errors raised by this module."""


class MalformedPatchError(GitPatchStatError):
    """Raised when patch text cannot be parsed or holds an invalid path."""


def _check_str(value: object, name: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a str, not {type(value).__name__}")
    return value


def _check_count(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, not {type(value).__name__}")
    if value < 0:
        raise ValueError(f"{name} must be >= 0, got {value}")
    return value


def _validate_repo_path(path: object, name: str = "path") -> str:
    """Return ``path`` if it is a safe repo-relative POSIX path, else raise."""
    if not isinstance(path, str):
        raise TypeError(f"{name} must be a str, not {type(path).__name__}")
    if not path:
        raise ValueError(f"{name} must not be empty")
    if "\x00" in path:
        raise ValueError(f"{name} must not contain NUL bytes")
    if path.startswith("/"):
        raise ValueError(f"{name} must be repository-relative: {path!r}")
    parts = path.split("/")
    if any(part in ("", ".", "..") for part in parts):
        raise ValueError(f"{name} has an empty or dot component: {path!r}")
    return path


@dataclass(frozen=True)
class FileStat:
    """Change statistics for one file entry of a patch.

    ``path`` is the post-change path (the pre-change path for deletions).
    ``old_path`` is the pre-change path; it differs from ``path`` only for
    renames and copies. ``similarity`` is the 0-100 index Git reports for
    renames/copies, or ``None``.
    """

    path: str
    status: str = MODIFIED
    old_path: str | None = None
    additions: int = 0
    deletions: int = 0
    binary: bool = False
    similarity: int | None = None

    def __post_init__(self) -> None:
        _validate_repo_path(self.path)
        if not isinstance(self.status, str) or self.status not in _STATUSES:
            raise ValueError(f"status must be one of {sorted(_STATUSES)}, got {self.status!r}")
        if self.old_path is not None:
            _validate_repo_path(self.old_path, "old_path")
        if self.status in (RENAMED, COPIED) and self.old_path is None:
            raise ValueError(f"{self.status} entries need old_path")
        if self.status not in (RENAMED, COPIED) and self.old_path not in (None, self.path):
            raise ValueError(f"{self.status} entries cannot differ from path")
        _check_count(self.additions, "additions")
        _check_count(self.deletions, "deletions")
        if not isinstance(self.binary, bool):
            raise TypeError("binary must be a bool")
        if self.similarity is not None:
            _check_count(self.similarity, "similarity")
            if self.similarity > 100:
                raise ValueError("similarity must be <= 100")
        if self.binary and (self.additions or self.deletions):
            raise ValueError("binary entries cannot have line counts")


@dataclass(frozen=True)
class GitPatchStat:
    """Parsed statistics for a whole patch, files sorted deterministically."""

    files: tuple[FileStat, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.files, tuple):
            raise TypeError("files must be a tuple of FileStat")
        for item in self.files:
            if not isinstance(item, FileStat):
                raise TypeError("files must contain only FileStat items")

    @property
    def paths(self) -> tuple[str, ...]:
        """Sorted post-change paths of all entries."""
        return tuple(item.path for item in self.files)

    @property
    def total_additions(self) -> int:
        return sum(item.additions for item in self.files)

    @property
    def total_deletions(self) -> int:
        return sum(item.deletions for item in self.files)


@dataclass
class _Section:
    """Mutable state for one file entry while its lines are read."""

    header_old: str | None = None
    header_new: str | None = None
    old_seen: bool = False
    new_seen: bool = False
    status: str | None = None
    rename_from: str | None = None
    rename_to: str | None = None
    copy_from: str | None = None
    copy_to: str | None = None
    similarity: int | None = None
    binary: bool = False
    additions: int = 0
    deletions: int = 0
    hunks: int = 0
    lineno: int = 0


def _fail(lineno: int, message: str) -> MalformedPatchError:
    return MalformedPatchError(f"line {lineno}: {message}")


def _decode_quoted(text: str, pos: int, lineno: int) -> tuple[str, int]:
    """Decode a C-style quoted path starting at ``text[pos] == '"'``."""
    raw = bytearray()
    i = pos + 1
    while i < len(text):
        ch = text[i]
        if ch == '"':
            try:
                return raw.decode("utf-8"), i + 1
            except UnicodeDecodeError as exc:
                raise _fail(lineno, "quoted path is not valid UTF-8") from exc
        if ch == "\\":
            if i + 1 >= len(text):
                break
            nxt = text[i + 1]
            if nxt in "01234567":
                digits = text[i + 1 : i + 4]
                if len(digits) != 3 or any(d not in "01234567" for d in digits):
                    raise _fail(lineno, "bad octal escape in quoted path")
                value = int(digits, 8)
                if value > 0xFF:
                    raise _fail(lineno, "octal escape out of range")
                raw.append(value)
                i += 4
                continue
            if nxt not in _ESCAPES:
                raise _fail(lineno, f"unknown escape \\{nxt} in quoted path")
            raw.append(_ESCAPES[nxt])
            i += 2
            continue
        raw.extend(ch.encode("utf-8"))
        i += 1
    raise _fail(lineno, "unterminated quoted path")


def _strip_prefix(path: str, prefix: str, lineno: int) -> str:
    if not path.startswith(prefix):
        raise _fail(lineno, f"expected {prefix!r} prefix in path {path!r}")
    return path[len(prefix) :]


def _parse_file_token(value: str, lineno: int) -> tuple[str, str]:
    """Parse a ``---``/``+++`` value; return (path-with-prefix, rest)."""
    if value.startswith('"'):
        path, end = _decode_quoted(value, 0, lineno)
        return path, value[end:]
    cut = value.find("\t")
    if cut >= 0:
        return value[:cut], value[cut:]
    return value, ""


def _split_diff_git(rest: str, lineno: int) -> tuple[str, str]:
    """Split the operand text of ``diff --git`` into (a-path, b-path)."""
    if rest.startswith('"'):
        a_path, pos = _decode_quoted(rest, 0, lineno)
        if rest[pos : pos + 1] != " ":
            raise _fail(lineno, "malformed diff --git header")
        b_raw = rest[pos + 1 :]
        if b_raw.startswith('"'):
            b_path, end = _decode_quoted(b_raw, 0, lineno)
            if end != len(b_raw):
                raise _fail(lineno, "trailing text in diff --git header")
        else:
            b_path = b_raw
        return _strip_prefix(a_path, "a/", lineno), _strip_prefix(b_path, "b/", lineno)

    if not rest.startswith("a/"):
        raise _fail(lineno, "diff --git header must start with a/")
    candidates = [m.start() for m in re.finditer(" b/", rest)]
    if not candidates:
        raise _fail(lineno, "diff --git header has no b/ path")
    # Prefer the split where both halves are equal (an unchanged path),
    # because paths with spaces make the separator ambiguous.
    for idx in candidates:
        if rest[2:idx] == rest[idx + 3 :]:
            return rest[2:idx], rest[idx + 3 :]
    idx = candidates[0]
    return rest[2:idx], rest[idx + 3 :]


def _finish_section(section: _Section, out: list[FileStat]) -> None:
    """Turn a completed section into a :class:`FileStat`."""
    lineno = section.lineno
    old_path = None if section.header_old == _DEV_NULL else section.header_old
    new_path = None if section.header_new == _DEV_NULL else section.header_new

    # Renames/copies carry explicit from/to metadata that wins over headers.
    if section.rename_from is not None or section.rename_to is not None:
        if section.rename_from is None or section.rename_to is None:
            raise _fail(lineno, "rename metadata needs both from and to")
        old_path, new_path = section.rename_from, section.rename_to
        status = RENAMED
    elif section.copy_from is not None or section.copy_to is not None:
        if section.copy_from is None or section.copy_to is None:
            raise _fail(lineno, "copy metadata needs both from and to")
        old_path, new_path = section.copy_from, section.copy_to
        status = COPIED
    elif section.status is not None:
        status = section.status
    elif section.header_old == _DEV_NULL:
        status = ADDED
    elif section.header_new == _DEV_NULL:
        status = DELETED
    else:
        status = MODIFIED

    if status == ADDED:
        old_path = None
    if status == DELETED:
        new_path = None

    if status == DELETED:
        path = old_path
    else:
        path = new_path
    if path is None:
        raise _fail(lineno, "file entry has no path")
    if status in (RENAMED, COPIED):
        if old_path is None:
            raise _fail(lineno, "rename/copy entry has no source path")
    elif old_path is not None and old_path != path:
        raise _fail(lineno, "paths disagree for a non-renamed entry")

    try:
        _validate_repo_path(path)
        if old_path is not None:
            _validate_repo_path(old_path, "old path")
    except (TypeError, ValueError) as exc:
        raise _fail(lineno, str(exc)) from exc

    if section.binary:
        if section.additions or section.deletions:
            raise _fail(lineno, "binary entry has hunk lines")

    out.append(
        FileStat(
            path=path,
            status=status,
            old_path=old_path if status in (RENAMED, COPIED) else None,
            additions=section.additions,
            deletions=section.deletions,
            binary=section.binary,
            similarity=section.similarity,
        )
    )


def parse_git_patch(text: str) -> GitPatchStat:
    """Parse ``git diff`` output and return per-file statistics.

    Empty text (or text with only blank lines) yields an empty
    :class:`GitPatchStat`. Raises :class:`TypeError` for non-``str`` input and
    :class:`MalformedPatchError` for text that cannot be parsed, including
    hunks whose body disagrees with their header counts.
    """
    _check_str(text, "text")
    lines = text.split("\n")
    if lines and lines[-1] == "":
        lines.pop()
    lines = [line[:-1] if line.endswith("\r") else line for line in lines]

    files: list[FileStat] = []
    current: _Section | None = None
    binary_skip = False
    index = 0
    total = len(lines)

    def start(lineno: int) -> _Section:
        nonlocal current
        if current is not None:
            _finish_section(current, files)
        current = _Section(lineno=lineno)
        return current

    while index < total:
        line = lines[index]
        lineno = index + 1
        index += 1

        if line.startswith(_DIFF_GIT):
            binary_skip = False
            section = start(lineno)
            a_path, b_path = _split_diff_git(line[len(_DIFF_GIT) :], lineno)
            section.header_old = a_path
            section.header_new = b_path
            continue

        if binary_skip:
            continue

        if current is None:
            if line == "":
                continue
            if not line.startswith("--- "):
                raise _fail(lineno, "unexpected line before file header")
            current = _Section(lineno=lineno)

        section = current

        if section.hunks and line.startswith(("@@", "--- ", "+++ ")):
            # After hunks, a new file header without "diff --git" starts a
            # plain unified-diff entry.
            if line.startswith("--- "):
                section = start(lineno)

        if line.startswith("@@ "):
            match = _HUNK_RE.match(line)
            if match is None:
                raise _fail(lineno, "malformed hunk header")
            old_left = int(match.group("old_count") or 1)
            new_left = int(match.group("new_count") or 1)
            section.hunks += 1
            while old_left > 0 or new_left > 0:
                if index >= total:
                    raise _fail(lineno, "hunk ends before its header counts are satisfied")
                body = lines[index]
                body_lineno = index + 1
                index += 1
                if body.startswith("\\"):
                    continue
                if body.startswith("+"):
                    new_left -= 1
                    section.additions += 1
                elif body.startswith("-"):
                    old_left -= 1
                    section.deletions += 1
                elif body.startswith(" ") or body == "":
                    old_left -= 1
                    new_left -= 1
                else:
                    raise _fail(body_lineno, "unexpected line inside hunk")
                if old_left < 0 or new_left < 0:
                    raise _fail(body_lineno, "hunk body exceeds its header counts")
            # Trailing "\ No newline at end of file" markers.
            while index < total and lines[index].startswith("\\"):
                index += 1
            continue

        if line == "":
            continue
        if section.hunks and not line.startswith(
            ("index ", "rename ", "copy ", "old mode", "new mode", "similarity ")
        ):
            # Once hunks have started, only a new header may follow.
            if line.startswith("--- ") or line.startswith("+++ "):
                pass
            else:
                raise _fail(lineno, f"unexpected line after hunks: {line[:40]!r}")

        if line.startswith("--- "):
            if section.old_seen:
                raise _fail(lineno, "duplicate --- header")
            value, _ = _parse_file_token(line[4:], lineno)
            section.old_seen = True
            if value == _DEV_NULL:
                section.header_old = _DEV_NULL
            else:
                section.header_old = _strip_prefix(value, "a/", lineno)
            continue

        if line.startswith("+++ "):
            if section.new_seen:
                raise _fail(lineno, "duplicate +++ header")
            value, _ = _parse_file_token(line[4:], lineno)
            section.new_seen = True
            if value == _DEV_NULL:
                section.header_new = _DEV_NULL
            else:
                section.header_new = _strip_prefix(value, "b/", lineno)
            continue

        if line.startswith("new file mode"):
            section.status = ADDED
            continue
        if line.startswith("deleted file mode"):
            section.status = DELETED
            continue
        if line.startswith("rename from "):
            section.rename_from = _meta_path(line[len("rename from ") :], lineno)
            continue
        if line.startswith("rename to "):
            section.rename_to = _meta_path(line[len("rename to ") :], lineno)
            continue
        if line.startswith("copy from "):
            section.copy_from = _meta_path(line[len("copy from ") :], lineno)
            continue
        if line.startswith("copy to "):
            section.copy_to = _meta_path(line[len("copy to ") :], lineno)
            continue
        match = _SIMILARITY_RE.match(line)
        if match is not None:
            section.similarity = int(match.group("pct"))
            if section.similarity > 100:
                raise _fail(lineno, "similarity index above 100")
            continue
        if line.startswith("Binary files ") and line.endswith(" differ"):
            section.binary = True
            continue
        if line == "GIT binary patch":
            section.binary = True
            binary_skip = True
            continue
        if line.startswith(("index ", "old mode ", "new mode ")):
            continue
        raise _fail(lineno, f"unrecognised patch line: {line[:40]!r}")

    if current is not None:
        _finish_section(current, files)

    files.sort(key=lambda item: (item.path, item.old_path or ""))
    return GitPatchStat(files=tuple(files))


def _meta_path(value: str, lineno: int) -> str:
    """Parse the path operand of ``rename``/``copy`` metadata lines."""
    if value.startswith('"'):
        path, end = _decode_quoted(value, 0, lineno)
        if end != len(value):
            raise _fail(lineno, "trailing text after quoted path")
    else:
        path = value
    try:
        return _validate_repo_path(path)
    except (TypeError, ValueError) as exc:
        raise _fail(lineno, str(exc)) from exc


def is_allowed_path(path: str, patterns: Sequence[str]) -> bool:
    """Return True if ``path`` matches at least one glob in ``patterns``.

    Patterns use :mod:`fnmatch` syntax, matched case-sensitively against the
    whole POSIX path; ``*`` also matches ``/``. An empty ``patterns`` sequence
    allows nothing.
    """
    _validate_repo_path(path)
    checked = _check_patterns(patterns)
    return any(fnmatch.fnmatchcase(path, pattern) for pattern in checked)


def _check_patterns(patterns: object) -> tuple[str, ...]:
    if isinstance(patterns, (str, bytes)) or not isinstance(patterns, Iterable):
        raise TypeError("patterns must be a sequence of str")
    result: list[str] = []
    for pattern in patterns:
        if not isinstance(pattern, str):
            raise TypeError("patterns must contain only str")
        if not pattern.strip():
            raise ValueError("patterns must not be empty")
        if "\x00" in pattern:
            raise ValueError("patterns must not contain NUL bytes")
        result.append(pattern)
    return tuple(result)


def check_path_allowlist(
    stat: GitPatchStat | Iterable[str],
    patterns: Sequence[str],
) -> tuple[str, ...]:
    """Return the sorted, unique changed paths that match no allowed pattern.

    ``stat`` is a :class:`GitPatchStat` or an iterable of repo-relative paths.
    For renames and copies both the source and destination must be allowed,
    since both sides change. Raises :class:`TypeError`/:class:`ValueError` on
    invalid paths or patterns.
    """
    checked = _check_patterns(patterns)
    if isinstance(stat, GitPatchStat):
        candidates: list[str] = []
        for item in stat.files:
            candidates.append(item.path)
            if item.old_path is not None:
                candidates.append(item.old_path)
    elif isinstance(stat, (str, bytes)) or not isinstance(stat, Iterable):
        raise TypeError("stat must be a GitPatchStat or an iterable of paths")
    else:
        candidates = [_validate_repo_path(p) for p in stat]

    violations = {
        path
        for path in candidates
        if not any(fnmatch.fnmatchcase(path, pattern) for pattern in checked)
    }
    return tuple(sorted(violations))
