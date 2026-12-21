"""Parse unified git-diff headers and check a patch against a path scope.

A Graded job contract names the paths a delivery may change
(``allowed_paths``) and the paths it must never touch (``immutable_paths``).
Before a delivery is merged into the private repo or published to the public
repo, :func:`validate_patch_scope` parses the patch and reports every touched
path that falls outside ``allowed_paths`` or inside ``immutable_paths``.

The parser understands the header subset Git emits: ``diff --git`` lines,
``---``/``+++`` file headers, ``new file mode``/``deleted file mode``,
``rename from/to`` and ``copy from/to`` metadata, C-style quoted paths and
``/dev/null`` markers.  Plain ``---``/``+++`` unified diffs without a
``diff --git`` line are accepted too.  Hunk bodies are skipped using their
line counts so content lines are never mistaken for headers.

Malformed input (unterminated quotes, unparseable headers, hunks outside a
file section, combined diffs) and unsafe paths (absolute, ``..``, empty or
``.`` components, backslashes, NUL bytes) raise :class:`PatchScopeError`.

Scope entries cover the exact path and, when it is a directory, everything
below it: ``src/pkg`` covers ``src/pkg/a.py`` but not ``src/pkg_extra.py``.
The repository root is not a valid entry, so every path must sit strictly
inside a named entry.  All results are sorted, so output is deterministic.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass, field

ADDED = "added"
DELETED = "deleted"
MODIFIED = "modified"
RENAMED = "renamed"
COPIED = "copied"

OUTSIDE_ALLOWED = "outside_allowed"
IMMUTABLE = "immutable"

_DIFF_GIT_PREFIX = "diff --git "
_DEV_NULL = "/dev/null"
_HUNK_RE = re.compile(r"^@@ -\d+(?:,(?P<old>\d+))? \+\d+(?:,(?P<new>\d+))? @@")
_DRIVE_RE = re.compile(r"^[A-Za-z]:")
_ESCAPES = {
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


class PatchScopeError(ValueError):
    """Raised for malformed patches, unsafe paths or invalid scope entries."""


@dataclass(frozen=True, order=True)
class FileChange:
    """One file section of a patch.

    ``old_path`` is ``None`` for added files and ``new_path`` is ``None`` for
    deleted files; both are repository-relative POSIX paths otherwise.
    """

    old_path: str | None
    new_path: str | None
    status: str

    @property
    def touched_paths(self) -> tuple[str, ...]:
        """Paths whose content this change creates, modifies or removes.

        A copy leaves its source untouched, so only the destination counts;
        a rename removes its source, so both sides count.
        """
        paths = {self.new_path}
        if self.status != COPIED:
            paths.add(self.old_path)
        return tuple(sorted(path for path in paths if path is not None))


@dataclass(frozen=True, order=True)
class ScopeViolation:
    """A touched path that breaks the scope, with the rule it breaks."""

    path: str
    reason: str

    def describe(self) -> str:
        if self.reason == IMMUTABLE:
            return f"{self.path}: touches an immutable path"
        return f"{self.path}: outside allowed_paths"


@dataclass(frozen=True)
class ScopeReport:
    """Result of :func:`validate_patch_scope`."""

    changes: tuple[FileChange, ...]
    touched_paths: tuple[str, ...]
    violations: tuple[ScopeViolation, ...] = field(default=())

    @property
    def ok(self) -> bool:
        return not self.violations

    def render(self) -> str:
        """Return a plain-text summary suitable for a Graded review log."""
        verdict = "PASS" if self.ok else "FAIL"
        lines = [
            f"Graded patch scope check: {verdict} "
            f"({len(self.touched_paths)} path(s) touched, "
            f"{len(self.violations)} violation(s))"
        ]
        lines.extend(f"  {violation.describe()}" for violation in self.violations)
        return "\n".join(lines)


@dataclass
class _Section:
    """Mutable header state collected while parsing one file section."""

    old: str | None = None
    new: str | None = None
    has_old: bool = False
    has_new: bool = False
    plus_seen: bool = False
    status: str = MODIFIED


def normalize_repo_path(path: str) -> str:
    """Return ``path`` as a strict repository-relative POSIX path.

    A single trailing ``/`` is tolerated so directory entries may be written
    as ``src/pkg/``.  Raises :class:`PatchScopeError` for anything else that
    is not a plain relative path.
    """
    if not isinstance(path, str):
        raise PatchScopeError(f"path must be a string, got {type(path).__name__}")
    text = path[:-1] if path.endswith("/") else path
    if not text:
        raise PatchScopeError("path must be a non-empty string")
    if "\x00" in text:
        raise PatchScopeError(f"path must not contain NUL bytes: {path!r}")
    if "\\" in text:
        raise PatchScopeError(f"path must use '/' separators: {path!r}")
    if text.startswith("/") or _DRIVE_RE.match(text):
        raise PatchScopeError(f"path must be repository-relative: {path!r}")
    parts = text.split("/")
    if ".." in parts:
        raise PatchScopeError(f"path must not escape the repository: {path!r}")
    if any(part in ("", ".") for part in parts):
        raise PatchScopeError(f"path has empty or '.' components: {path!r}")
    return text


def parse_git_diff_headers(diff_text: str) -> tuple[FileChange, ...]:
    """Return the file changes described by ``diff_text``, sorted.

    Raises :class:`TypeError` for non-string input and
    :class:`PatchScopeError` for malformed headers or unsafe paths.
    """
    if not isinstance(diff_text, str):
        raise TypeError("diff_text must be a string")

    sections: list[_Section] = []
    current: _Section | None = None
    lines = diff_text.splitlines()
    index = 0
    while index < len(lines):
        line = lines[index]
        number = index + 1
        index += 1

        if line.startswith(_DIFF_GIT_PREFIX):
            current = _Section()
            old, new = _parse_diff_git(line[len(_DIFF_GIT_PREFIX) :], number)
            if old is not None and new is not None:
                current.old, current.new = old, new
                current.has_old = current.has_new = True
            sections.append(current)
        elif line.startswith("@@"):
            match = _HUNK_RE.match(line)
            if match is None:
                raise PatchScopeError(f"line {number}: unsupported hunk header")
            if current is None or not (current.has_old and current.has_new):
                raise PatchScopeError(f"line {number}: hunk outside a file section")
            index = _skip_hunk(lines, index, match, number)
        elif line.startswith("--- "):
            if current is None or current.plus_seen:
                current = _Section()
                sections.append(current)
            current.old = _parse_file_header(line[4:], "a/", number)
            current.has_old = True
        elif line.startswith("+++ "):
            if current is None or not current.has_old:
                raise PatchScopeError(f"line {number}: '+++' without '---'")
            current.new = _parse_file_header(line[4:], "b/", number)
            current.has_new = True
            current.plus_seen = True
        elif current is not None:
            _apply_extended_header(current, line, number)

    changes = {_finish(section, position) for position, section in enumerate(sections)}
    return tuple(sorted(changes, key=_change_sort_key))


def check_paths_scope(
    paths: Iterable[str],
    allowed_paths: Iterable[str],
    immutable_paths: Iterable[str] = (),
) -> tuple[ScopeViolation, ...]:
    """Return sorted violations for ``paths`` against the given scope.

    A path inside ``immutable_paths`` is always a violation, even when it is
    also covered by ``allowed_paths``; both reasons are reported then.
    """
    allowed = _normalize_entries(allowed_paths, "allowed_paths")
    immutable = _normalize_entries(immutable_paths, "immutable_paths")
    violations: set[ScopeViolation] = set()
    for path in _normalize_entries(paths, "paths"):
        if not _covered(path, allowed):
            violations.add(ScopeViolation(path, OUTSIDE_ALLOWED))
        if _covered(path, immutable):
            violations.add(ScopeViolation(path, IMMUTABLE))
    return tuple(sorted(violations))


def validate_patch_scope(
    diff_text: str,
    allowed_paths: Iterable[str],
    immutable_paths: Iterable[str] = (),
) -> ScopeReport:
    """Parse ``diff_text`` and check every touched path against the scope."""
    changes = parse_git_diff_headers(diff_text)
    touched = tuple(
        sorted({path for change in changes for path in change.touched_paths})
    )
    violations = check_paths_scope(touched, allowed_paths, immutable_paths)
    return ScopeReport(changes=changes, touched_paths=touched, violations=violations)


def _apply_extended_header(section: _Section, line: str, number: int) -> None:
    if line.startswith("new file mode"):
        section.status = ADDED
    elif line.startswith("deleted file mode"):
        section.status = DELETED
    elif line.startswith("rename from "):
        section.status = RENAMED
        section.old = _parse_metadata_path(line[len("rename from ") :], number)
        section.has_old = True
    elif line.startswith("rename to "):
        section.status = RENAMED
        section.new = _parse_metadata_path(line[len("rename to ") :], number)
        section.has_new = True
    elif line.startswith("copy from "):
        section.status = COPIED
        section.old = _parse_metadata_path(line[len("copy from ") :], number)
        section.has_old = True
    elif line.startswith("copy to "):
        section.status = COPIED
        section.new = _parse_metadata_path(line[len("copy to ") :], number)
        section.has_new = True


def _finish(section: _Section, position: int) -> FileChange:
    label = f"file section {position + 1}"
    if not (section.has_old and section.has_new):
        raise PatchScopeError(f"{label}: could not determine the file paths")
    old, new = section.old, section.new
    status = section.status
    if status == ADDED or old is None:
        old, status = None, ADDED
    if status == DELETED or new is None:
        new, status = None, DELETED
    if old is None and new is None:
        raise PatchScopeError(f"{label}: both sides are /dev/null")
    if status == MODIFIED and old != new:
        status = RENAMED
    return FileChange(old_path=old, new_path=new, status=status)


def _change_sort_key(change: FileChange) -> tuple[str, str, str]:
    primary = change.new_path or change.old_path or ""
    return (primary, change.old_path or "", change.status)


def _skip_hunk(lines: list[str], index: int, match: re.Match[str], number: int) -> int:
    """Return the index just past the hunk body starting at ``index``."""
    old_remaining = int(match.group("old") or 1)
    new_remaining = int(match.group("new") or 1)
    while old_remaining > 0 or new_remaining > 0:
        if index >= len(lines):
            raise PatchScopeError(f"line {number}: hunk body is truncated")
        line = lines[index]
        if line.startswith("\\"):
            # "\ No newline at end of file" marker.
            index += 1
            continue
        if line.startswith("+"):
            new_remaining -= 1
        elif line.startswith("-"):
            old_remaining -= 1
        elif line.startswith(" ") or line == "":
            old_remaining -= 1
            new_remaining -= 1
        else:
            raise PatchScopeError(f"line {index + 1}: unexpected line in hunk body")
        if old_remaining < 0 or new_remaining < 0:
            raise PatchScopeError(f"line {number}: hunk line counts do not match")
        index += 1
    while index < len(lines) and lines[index].startswith("\\"):
        index += 1
    return index


def _parse_diff_git(rest: str, number: int) -> tuple[str | None, str | None]:
    """Return the a/ and b/ paths of a ``diff --git`` line, if unambiguous.

    Unquoted paths containing spaces are only split when the line is
    symmetric (``a/P b/P``); otherwise ``(None, None)`` is returned and the
    paths must come from ``---``/``+++`` or rename/copy headers.
    """
    if not rest:
        raise PatchScopeError(f"line {number}: 'diff --git' without paths")
    if rest.startswith('"'):
        raw_old, remainder = _consume_quoted(rest, number)
        if not remainder.startswith(" "):
            raise PatchScopeError(f"line {number}: malformed 'diff --git' header")
        remainder = remainder[1:]
        if remainder.startswith('"'):
            raw_new, trailing = _consume_quoted(remainder, number)
            if trailing:
                raise PatchScopeError(f"line {number}: malformed 'diff --git' header")
        else:
            raw_new = remainder
        return _strip_pair(raw_old, raw_new)
    if rest.endswith('"'):
        quote = rest.rfind(' "')
        if quote < 0:
            raise PatchScopeError(f"line {number}: malformed 'diff --git' header")
        raw_new, trailing = _consume_quoted(rest[quote + 1 :], number)
        if trailing:
            raise PatchScopeError(f"line {number}: malformed 'diff --git' header")
        return _strip_pair(rest[:quote], raw_new)
    if len(rest) % 2 == 1:
        half = len(rest) // 2
        raw_old, raw_new = rest[:half], rest[half + 1 :]
        if rest[half] == " " and _strip(raw_old, "a/") == _strip(raw_new, "b/"):
            return _strip_pair(raw_old, raw_new)
    return None, None


def _strip_pair(raw_old: str, raw_new: str) -> tuple[str, str]:
    if raw_old.startswith("a/") and raw_new.startswith("b/"):
        raw_old, raw_new = raw_old[2:], raw_new[2:]
    return normalize_repo_path(raw_old), normalize_repo_path(raw_new)


def _strip(path: str, prefix: str) -> str:
    return path[len(prefix) :] if path.startswith(prefix) else path


def _parse_file_header(raw: str, prefix: str, number: int) -> str | None:
    token = _header_token(raw, number)
    if token == _DEV_NULL:
        return None
    return normalize_repo_path(_strip(token, prefix))


def _parse_metadata_path(raw: str, number: int) -> str:
    return normalize_repo_path(_header_token(raw, number))


def _header_token(raw: str, number: int) -> str:
    """Extract the path from a header value, dropping any trailing timestamp."""
    if raw.startswith('"'):
        token, _ = _consume_quoted(raw, number)
        return token
    # Git quotes tabs inside paths, so a literal tab starts a timestamp.
    token = raw.split("\t", 1)[0]
    if not token:
        raise PatchScopeError(f"line {number}: header without a path")
    return token


def _consume_quoted(text: str, number: int) -> tuple[str, str]:
    """Consume one C-style quoted string, returning ``(value, rest)``."""
    out = bytearray()
    index = 1
    while index < len(text):
        char = text[index]
        if char == '"':
            try:
                value = bytes(out).decode("utf-8")
            except UnicodeDecodeError:
                raise PatchScopeError(
                    f"line {number}: quoted path is not valid UTF-8"
                ) from None
            return value, text[index + 1 :]
        if char != "\\":
            out.extend(char.encode("utf-8"))
            index += 1
            continue
        escape = text[index + 1 : index + 2]
        if escape in _ESCAPES:
            out.append(_ESCAPES[escape])
            index += 2
        elif len(text[index + 1 : index + 4]) == 3 and all(
            digit in "01234567" for digit in text[index + 1 : index + 4]
        ):
            out.append(int(text[index + 1 : index + 4], 8) & 0xFF)
            index += 4
        else:
            raise PatchScopeError(f"line {number}: invalid escape in quoted path")
    raise PatchScopeError(f"line {number}: unterminated quoted path")


def _normalize_entries(entries: Iterable[str], name: str) -> frozenset[str]:
    if isinstance(entries, (str, bytes)):
        raise PatchScopeError(f"{name} must be an iterable of strings, not a string")
    try:
        items = tuple(entries)
    except TypeError:
        raise PatchScopeError(f"{name} must be an iterable of strings") from None
    return frozenset(normalize_repo_path(item) for item in items)


def _covered(path: str, entries: frozenset[str]) -> bool:
    return any(path == entry or path.startswith(entry + "/") for entry in entries)
