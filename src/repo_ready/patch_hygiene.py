"""Deterministic hygiene audit for unified diffs before they are applied.

``audit_unified_diff`` parses the same Git-flavoured unified-diff subset as
:mod:`repo_ready.diff_scope` and reports violations for:

- ``binary``: a ``GIT binary patch`` or ``Binary files ... differ`` entry;
- ``path_traversal``: a path that is empty, absolute, contains NUL or escapes
  the repository with ``..``;
- ``disallowed_path``: a path outside ``allowed_paths`` (when given);
- ``immutable_path``: a path matching ``immutable_paths``;
- ``too_many_files``: more distinct paths than ``max_files``;
- ``too_large``: more UTF-8 bytes than ``max_bytes``;
- ``malformed``: text that holds no file entry, or an entry with no path.

Both sides of every entry are checked, so deleting or renaming away from an
immutable file is reported just like editing it.  Messages only ever quote
paths, never hunk content, so secrets inside a patch are not echoed back.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass, field

from .diff_scope import _header_token, _parse_diff_git, _skip_hunk
from .models import repo_path

BINARY = "binary"
PATH_TRAVERSAL = "path_traversal"
DISALLOWED_PATH = "disallowed_path"
IMMUTABLE_PATH = "immutable_path"
TOO_MANY_FILES = "too_many_files"
TOO_LARGE = "too_large"
MALFORMED = "malformed"

_HUNK_RE = re.compile(r"^@@ -\d+(?:,\d+)? \+\d+(?:,\d+)? @@")
_DIFF_GIT_PREFIX = "diff --git "
_DEV_NULL = "/dev/null"
_METADATA_PREFIXES = ("rename from ", "rename to ", "copy from ", "copy to ")


@dataclass(frozen=True, order=True)
class PatchViolation:
    """A single hygiene problem; ``path`` is empty for patch-wide problems."""

    code: str
    path: str
    message: str


@dataclass(frozen=True)
class PatchAudit:
    """Result of :func:`audit_unified_diff`.

    ``paths`` holds the sorted, normalized repository paths touched on either
    side of the diff (unsafe paths are excluded and reported as violations).
    ``file_count`` is the number of distinct paths, safe or not, and
    ``byte_count`` the UTF-8 size of the diff text.  ``violations`` is sorted
    and free of duplicates.
    """

    paths: tuple[str, ...]
    file_count: int
    byte_count: int
    violations: tuple[PatchViolation, ...]

    @property
    def ok(self) -> bool:
        """True when the patch has no violations."""
        return not self.violations


@dataclass
class _Section:
    """Raw path tokens and flags collected for one file entry."""

    from_git: bool = False
    has_old: bool = False
    has_new: bool = False
    binary: bool = False
    header_tokens: list[str] = field(default_factory=list)
    metadata_tokens: list[str] = field(default_factory=list)


def audit_unified_diff(
    diff_text: str,
    *,
    allowed_paths: Sequence[str] | None = None,
    immutable_paths: Sequence[str] = (),
    max_files: int = 20,
    max_bytes: int = 262144,
) -> PatchAudit:
    """Audit ``diff_text`` and return a deterministic :class:`PatchAudit`.

    ``allowed_paths`` and ``immutable_paths`` entries are repository-relative
    files or directories; a directory entry covers everything beneath it and
    ``"."`` covers the whole repository.  ``allowed_paths=None`` allows every
    path.  Raises ``TypeError``/``ValueError`` for invalid arguments; malformed
    diff text never raises and is reported as violations instead.
    """
    if not isinstance(diff_text, str):
        raise TypeError("diff_text must be a string")
    _check_limit("max_files", max_files)
    _check_limit("max_bytes", max_bytes)
    allowed = None if allowed_paths is None else _normalize_entries("allowed_paths", allowed_paths)
    immutable = _normalize_entries("immutable_paths", immutable_paths)

    violations: set[PatchViolation] = set()
    sections = _parse_sections(diff_text)
    if not sections and diff_text.strip():
        violations.add(PatchViolation(MALFORMED, "", "diff text contains no file entries"))

    safe_paths: set[str] = set()
    unsafe_paths: set[str] = set()
    for section in sections:
        section_paths = _section_tokens(section)
        if not section_paths:
            violations.add(PatchViolation(MALFORMED, "", "file entry has no usable path"))
        for token in section_paths:
            normalized = _safe_path(token)
            if normalized is None:
                unsafe_paths.add(token)
                violations.add(
                    PatchViolation(PATH_TRAVERSAL, token, f"unsafe path {token!r}")
                )
                continue
            safe_paths.add(normalized)
            if section.binary:
                violations.add(
                    PatchViolation(BINARY, normalized, f"binary patch for {normalized}")
                )
        if section.binary and not section_paths:
            violations.add(PatchViolation(BINARY, "", "binary patch without a path"))

    for path in safe_paths:
        if allowed is not None and not _matches(path, allowed):
            violations.add(
                PatchViolation(DISALLOWED_PATH, path, f"{path} is not in allowed_paths")
            )
        if _matches(path, immutable):
            violations.add(
                PatchViolation(IMMUTABLE_PATH, path, f"{path} is immutable")
            )

    file_count = len(safe_paths) + len(unsafe_paths)
    if file_count > max_files:
        violations.add(
            PatchViolation(
                TOO_MANY_FILES, "", f"patch touches {file_count} files (max {max_files})"
            )
        )
    byte_count = len(diff_text.encode("utf-8", errors="surrogatepass"))
    if byte_count > max_bytes:
        violations.add(
            PatchViolation(
                TOO_LARGE, "", f"patch is {byte_count} bytes (max {max_bytes})"
            )
        )

    return PatchAudit(
        paths=tuple(sorted(safe_paths)),
        file_count=file_count,
        byte_count=byte_count,
        violations=tuple(sorted(violations)),
    )


def _check_limit(name: str, value: int) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int")
    if value < 0:
        raise ValueError(f"{name} must be non-negative")


def _normalize_entries(name: str, entries: Sequence[str]) -> frozenset[str]:
    if isinstance(entries, str):
        raise TypeError(f"{name} must be a sequence of paths, not a string")
    normalized: set[str] = set()
    for entry in entries:
        if not isinstance(entry, str):
            raise TypeError(f"{name} entries must be strings")
        normalized.add(repo_path(entry))
    return frozenset(normalized)


def _matches(path: str, entries: frozenset[str]) -> bool:
    return any(
        entry == "." or path == entry or path.startswith(entry + "/")
        for entry in entries
    )


def _safe_path(token: str) -> str | None:
    """Return the normalized repo path for ``token`` or None if it is unsafe."""
    if not token or "\x00" in token:
        return None
    try:
        normalized = repo_path(token)
    except ValueError:
        return None
    return None if normalized == "." else normalized


def _section_tokens(section: _Section) -> list[str]:
    """Return every distinct path token in ``section``, a/ b/ prefixes removed."""
    tokens: list[str] = []
    for token in section.header_tokens:
        if token == _DEV_NULL:
            continue
        tokens.append(token[2:] if token.startswith(("a/", "b/")) else token)
    tokens.extend(section.metadata_tokens)
    return sorted(set(tokens))


def _parse_sections(diff_text: str) -> list[_Section]:
    """Split ``diff_text`` into file entries, skipping hunk bodies."""
    sections: list[_Section] = []
    current: _Section | None = None
    lines = diff_text.splitlines()
    index = 0
    while index < len(lines):
        line = lines[index]

        if line.startswith(_DIFF_GIT_PREFIX):
            current = _Section(from_git=True)
            sections.append(current)
            raw_a, raw_b = _parse_diff_git(line[len(_DIFF_GIT_PREFIX) :])
            current.header_tokens.extend(raw for raw in (raw_a, raw_b) if raw is not None)
        elif _HUNK_RE.match(line):
            index = _skip_hunk(lines, index)
            continue
        elif line.startswith("@@"):
            # Unknown hunk shape: skip to the next entry so body lines cannot
            # be mistaken for headers.
            index += 1
            while index < len(lines) and not lines[index].startswith(_DIFF_GIT_PREFIX):
                index += 1
            current = None
            continue
        elif line.startswith("--- "):
            if current is None or not current.from_git or current.has_old:
                current = _Section()
                sections.append(current)
            current.has_old = True
            _append_token(current.header_tokens, line[4:])
        elif line.startswith("+++ "):
            if current is None or current.has_new:
                current = _Section()
                sections.append(current)
            current.has_new = True
            _append_token(current.header_tokens, line[4:])
        elif line.startswith(_METADATA_PREFIXES) and current is not None:
            _append_token(current.metadata_tokens, line.split(" ", 2)[2])
        elif line.startswith("GIT binary patch") or (
            line.startswith("Binary files ") and line.rstrip().endswith(" differ")
        ):
            if current is None:
                current = _Section()
                sections.append(current)
            current.binary = True

        index += 1
    return sections


def _append_token(tokens: list[str], raw: str) -> None:
    token = _header_token(raw)
    # An empty or unterminated quoted path is kept as "" so it is reported.
    tokens.append(token if token is not None else "")
