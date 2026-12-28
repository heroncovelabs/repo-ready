"""Per-file statistics for unified diffs produced by ``git diff`` (variant d28c-054).

:func:`parse_patch_stat` reads Git-style unified diff text and returns one
:class:`FileStat` per file section with its added/deleted line counts, change
status (added, deleted, modified, renamed, copied) and binary flag.  Parsing is
strict: hunk line counts must match their ``@@`` headers, unknown lines inside
a file section are rejected, and unsafe paths (absolute or escaping the
repository) raise :class:`PatchStatError` with the offending line number.
Any preamble before the first ``diff --git`` header (for example the commit
message printed by ``git show``) is ignored.  C-style quoted paths are not
supported and are rejected.

:func:`find_disallowed_paths` checks the touched paths against an allowlist of
exact paths, directory prefixes (ending in ``/``) or :mod:`fnmatch` patterns.

Results are always sorted by path so output is deterministic.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass
from fnmatch import fnmatchcase

__all__ = [
    "FileStat",
    "PatchStat",
    "PatchStatError",
    "find_disallowed_paths",
    "is_path_allowed",
    "parse_patch_stat",
]

_DIFF_GIT_PREFIX = "diff --git "
_DEV_NULL = "/dev/null"
_HUNK_RE = re.compile(
    r"^@@ -(?P<old_start>\d+)(?:,(?P<old_count>\d+))? "
    r"\+(?P<new_start>\d+)(?:,(?P<new_count>\d+))? @@(?: .*)?$"
)
_IGNORED_HEADER_PREFIXES = (
    "index ",
    "old mode ",
    "new mode ",
    "similarity index ",
    "dissimilarity index ",
)


class PatchStatError(ValueError):
    """Raised when diff text or an allowlist is malformed."""


@dataclass(frozen=True)
class FileStat:
    """Line statistics for one file in a patch.

    ``path`` is the new-side path, or the old path for deletions.
    ``old_path`` is set only for renames and copies.
    """

    path: str
    additions: int
    deletions: int
    status: str
    old_path: str | None = None
    binary: bool = False

    @property
    def is_rename(self) -> bool:
        return self.status == "renamed"

    @property
    def changes(self) -> int:
        return self.additions + self.deletions


@dataclass(frozen=True)
class PatchStat:
    """All file statistics for a patch, sorted by path."""

    files: tuple[FileStat, ...] = ()

    @property
    def total_additions(self) -> int:
        return sum(item.additions for item in self.files)

    @property
    def total_deletions(self) -> int:
        return sum(item.deletions for item in self.files)

    @property
    def renames(self) -> tuple[FileStat, ...]:
        return tuple(item for item in self.files if item.is_rename)

    def touched_paths(self) -> tuple[str, ...]:
        """Return every path read or written by the patch, sorted and unique."""
        paths = {item.path for item in self.files}
        paths.update(item.old_path for item in self.files if item.old_path is not None)
        return tuple(sorted(paths))


@dataclass
class _Section:
    """Mutable parse state for one ``diff --git`` section."""

    line_no: int
    header_old: str
    header_new: str
    old: str | None = None
    new: str | None = None
    rename_from: str | None = None
    rename_to: str | None = None
    copy_from: str | None = None
    copy_to: str | None = None
    new_file: bool = False
    deleted_file: bool = False
    binary: bool = False
    saw_old_header: bool = False
    saw_new_header: bool = False
    hunks: int = 0
    additions: int = 0
    deletions: int = 0


def parse_patch_stat(diff_text: str) -> PatchStat:
    """Parse Git unified diff text into a :class:`PatchStat`.

    Raises ``TypeError`` for non-string input and :class:`PatchStatError` for
    malformed headers, hunk count mismatches, unsafe or duplicate paths.
    """
    if not isinstance(diff_text, str):
        raise TypeError("diff_text must be a string")

    sections: list[_Section] = []
    current: _Section | None = None
    old_remaining = new_remaining = 0
    in_binary_patch = False

    for line_no, line in enumerate(diff_text.splitlines(), start=1):
        if current is not None and (old_remaining or new_remaining):
            if line.startswith(_DIFF_GIT_PREFIX):
                raise PatchStatError(f"line {line_no}: hunk ended early")
            old_remaining, new_remaining = _consume_hunk_line(
                current, line, line_no, old_remaining, new_remaining
            )
            continue

        if line.startswith(_DIFF_GIT_PREFIX):
            current = _start_section(line, line_no)
            sections.append(current)
            in_binary_patch = False
            continue

        if current is None:
            continue  # preamble before the first file section
        if in_binary_patch:
            continue
        if line.startswith("\\"):
            continue  # "\ No newline at end of file"

        hunk = _HUNK_RE.match(line)
        if hunk is not None:
            if not (current.saw_old_header and current.saw_new_header):
                raise PatchStatError(f"line {line_no}: hunk before ---/+++ headers")
            current.hunks += 1
            old_remaining = _hunk_count(hunk.group("old_count"))
            new_remaining = _hunk_count(hunk.group("new_count"))
            continue

        if current.hunks:
            raise PatchStatError(f"line {line_no}: unexpected line after hunk")

        if line == "GIT binary patch":
            current.binary = True
            in_binary_patch = True
        else:
            _apply_header(current, line, line_no)

    if old_remaining or new_remaining:
        raise PatchStatError("unexpected end of input inside hunk")

    files = [_finish_section(section) for section in sections]
    seen: set[str] = set()
    for item in files:
        if item.path in seen:
            raise PatchStatError(f"duplicate file entry: {item.path}")
        seen.add(item.path)
    return PatchStat(tuple(sorted(files, key=lambda item: item.path)))


def is_path_allowed(path: str, allowlist: Iterable[str]) -> bool:
    """Return whether ``path`` matches any allowlist entry.

    Entries ending in ``/`` match everything under that directory; other
    entries match exactly or as case-sensitive :mod:`fnmatch` patterns.
    """
    if not isinstance(path, str):
        raise TypeError("path must be a string")
    return _matches(path, _validate_allowlist(allowlist))


def find_disallowed_paths(stat: PatchStat, allowlist: Iterable[str]) -> tuple[str, ...]:
    """Return sorted touched paths of ``stat`` not covered by ``allowlist``.

    Both sides of a rename or copy must be allowed.
    """
    if not isinstance(stat, PatchStat):
        raise TypeError("stat must be a PatchStat")
    patterns = _validate_allowlist(allowlist)
    return tuple(path for path in stat.touched_paths() if not _matches(path, patterns))


def _consume_hunk_line(
    section: _Section,
    line: str,
    line_no: int,
    old_remaining: int,
    new_remaining: int,
) -> tuple[int, int]:
    if line.startswith("\\"):
        return old_remaining, new_remaining
    if line.startswith("+"):
        section.additions += 1
        new_remaining -= 1
    elif line.startswith("-"):
        section.deletions += 1
        old_remaining -= 1
    elif line.startswith(" ") or line == "":
        old_remaining -= 1
        new_remaining -= 1
    else:
        raise PatchStatError(f"line {line_no}: invalid hunk line")
    if old_remaining < 0 or new_remaining < 0:
        raise PatchStatError(f"line {line_no}: hunk exceeds header line counts")
    return old_remaining, new_remaining


def _hunk_count(raw: str | None) -> int:
    return 1 if raw is None else int(raw)


def _start_section(line: str, line_no: int) -> _Section:
    rest = line[len(_DIFF_GIT_PREFIX) :]
    if '"' in rest:
        raise PatchStatError(f"line {line_no}: quoted paths are not supported")
    splits = [match.start() for match in re.finditer(" b/", rest)]
    if not rest.startswith("a/") or not splits:
        raise PatchStatError(f"line {line_no}: malformed diff --git header")
    # Paths may contain " b/"; prefer the split where both sides agree.
    position = next(
        (pos for pos in splits if rest[2:pos] == rest[pos + 3 :]), splits[0]
    )
    return _Section(
        line_no=line_no,
        header_old=_safe_path(rest[2:position], line_no),
        header_new=_safe_path(rest[position + 3 :], line_no),
    )


def _apply_header(section: _Section, line: str, line_no: int) -> None:
    if line.startswith("--- "):
        if section.saw_old_header:
            raise PatchStatError(f"line {line_no}: duplicate --- header")
        section.saw_old_header = True
        section.old = _header_path(line[4:], "a/", line_no)
    elif line.startswith("+++ "):
        if not section.saw_old_header or section.saw_new_header:
            raise PatchStatError(f"line {line_no}: unexpected +++ header")
        section.saw_new_header = True
        section.new = _header_path(line[4:], "b/", line_no)
    elif line.startswith("rename from "):
        section.rename_from = _safe_path(line[len("rename from ") :], line_no)
    elif line.startswith("rename to "):
        section.rename_to = _safe_path(line[len("rename to ") :], line_no)
    elif line.startswith("copy from "):
        section.copy_from = _safe_path(line[len("copy from ") :], line_no)
    elif line.startswith("copy to "):
        section.copy_to = _safe_path(line[len("copy to ") :], line_no)
    elif line.startswith("new file mode "):
        section.new_file = True
    elif line.startswith("deleted file mode "):
        section.deleted_file = True
    elif line.startswith("Binary files ") and line.endswith(" differ"):
        section.binary = True
    elif not line.startswith(_IGNORED_HEADER_PREFIXES):
        raise PatchStatError(f"line {line_no}: unrecognized header line")


def _header_path(raw: str, prefix: str, line_no: int) -> str | None:
    """Parse a ---/+++ path; ``None`` means ``/dev/null``."""
    token = raw.split("\t", 1)[0].rstrip()
    if token == _DEV_NULL:
        return None
    if token.startswith('"'):
        raise PatchStatError(f"line {line_no}: quoted paths are not supported")
    if not token.startswith(prefix):
        raise PatchStatError(f"line {line_no}: expected path prefixed with {prefix!r}")
    return _safe_path(token[len(prefix) :], line_no)


def _safe_path(raw: str, line_no: int) -> str:
    parts = raw.split("/")
    if not raw or raw.startswith("/") or any(part in ("", ".", "..") for part in parts):
        raise PatchStatError(f"line {line_no}: unsafe or empty path {raw!r}")
    return raw


def _finish_section(section: _Section) -> FileStat:
    if (section.rename_from is None) != (section.rename_to is None):
        raise PatchStatError(f"line {section.line_no}: incomplete rename metadata")
    if (section.copy_from is None) != (section.copy_to is None):
        raise PatchStatError(f"line {section.line_no}: incomplete copy metadata")

    old_missing = section.saw_old_header and section.old is None
    new_missing = section.saw_new_header and section.new is None
    if old_missing and new_missing:
        raise PatchStatError(f"line {section.line_no}: both sides are /dev/null")

    common = {
        "additions": section.additions,
        "deletions": section.deletions,
        "binary": section.binary,
    }
    if section.new_file or old_missing:
        return FileStat(section.new or section.header_new, status="added", **common)
    if section.deleted_file or new_missing:
        return FileStat(section.old or section.header_old, status="deleted", **common)
    if section.rename_to is not None:
        return FileStat(
            section.rename_to, status="renamed", old_path=section.rename_from, **common
        )
    if section.copy_to is not None:
        return FileStat(
            section.copy_to, status="copied", old_path=section.copy_from, **common
        )
    return FileStat(section.new or section.header_new, status="modified", **common)


def _validate_allowlist(allowlist: Iterable[str]) -> tuple[str, ...]:
    if isinstance(allowlist, str) or not isinstance(allowlist, Iterable):
        raise TypeError("allowlist must be an iterable of strings")
    patterns = tuple(allowlist)
    for pattern in patterns:
        if not isinstance(pattern, str):
            raise TypeError("allowlist entries must be strings")
        if not pattern.strip() or pattern.startswith("/"):
            raise PatchStatError(f"invalid allowlist entry {pattern!r}")
    return patterns


def _matches(path: str, patterns: tuple[str, ...]) -> bool:
    for pattern in patterns:
        if pattern.endswith("/"):
            if path.startswith(pattern):
                return True
        elif path == pattern or fnmatchcase(path, pattern):
            return True
    return False
