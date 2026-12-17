"""Deterministic scoping of findings to files changed in a unified diff.

The parser understands the subset of unified-diff syntax emitted by Git:
``diff --git`` headers, ``---``/``+++`` file headers, ``rename``/``copy``
metadata, C-style quoted paths, and ``/dev/null`` markers.  It returns sorted
repository-relative POSIX paths for the *new* side of the diff; deleted files
are skipped and unsafe paths (absolute or escaping the repository) are ignored.

``filter_findings_to_paths`` keeps findings whose evidence touches one of those
changed paths.  Evidence entries may be plain paths or ``path:line`` /
``path:line:column`` references as produced by :mod:`repo_ready.scan`.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass

from .models import Finding, repo_path

_MISSING = object()
_DELETED = object()

_HUNK_RE = re.compile(
    r"^@@ -\d+(?:,\d+)? \+\d+(?:,\d+)? @@"
)
_HUNK_COUNT_RE = re.compile(
    r"^@@ -\d+(?:,(?P<old_count>\d+))? "
    r"\+\d+(?:,(?P<new_count>\d+))? @@"
)
_LINE_SUFFIX_RE = re.compile(r"^(?P<path>.*?)(?::\d+)+$")
_DIFF_GIT_PREFIX = "diff --git "
_DEV_NULL = "/dev/null"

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


@dataclass
class _Section:
    """One file's worth of diff metadata."""

    from_git: bool = False
    header_b: object = None
    old: object = _MISSING
    plus: object = _MISSING
    rename_to: object = _MISSING
    copy_to: object = _MISSING
    deleted_mode: bool = False


def parse_unified_diff_paths(diff_text: str) -> tuple[str, ...]:
    """Return sorted repo-relative POSIX paths changed by ``diff_text``.

    Only the new side of each file is reported, so a rename/copy contributes
    its destination and a deletion contributes nothing.  Paths that are
    absolute or escape the repository are ignored rather than raised.
    """
    if not isinstance(diff_text, str):
        raise TypeError("diff_text must be a string")

    sections: list[_Section] = []
    current: _Section | None = None
    lines = diff_text.splitlines()
    index = 0
    while index < len(lines):
        line = lines[index]

        if line.startswith(_DIFF_GIT_PREFIX):
            _, raw_b = _parse_diff_git(line[len(_DIFF_GIT_PREFIX) :])
            current = _Section(
                from_git=True,
                header_b=_normalize_header_path(raw_b) if raw_b is not None else None,
            )
            sections.append(current)
            index += 1
            continue

        if _HUNK_RE.match(line):
            index = _skip_hunk(lines, index)
            continue

        if line.startswith("@@"):
            # Unknown hunk shape (for example a combined diff).  Skip its body
            # so header-looking content cannot be mistaken for a file header.
            index += 1
            while index < len(lines) and not lines[index].startswith(_DIFF_GIT_PREFIX):
                index += 1
            current = None
            continue

        if line.startswith("--- "):
            old = _parse_header_path(line[4:])
            if current is None or not current.from_git or current.old is not _MISSING:
                current = _Section()
                sections.append(current)
            current.old = old
            index += 1
            continue

        if line.startswith("+++ "):
            plus = _parse_header_path(line[4:])
            if current is None or current.plus is not _MISSING:
                current = _Section()
                sections.append(current)
            current.plus = plus
            index += 1
            continue

        if line.startswith("rename to "):
            if current is not None:
                current.rename_to = _parse_metadata_path(line[len("rename to ") :])
            index += 1
            continue

        if line.startswith("copy to "):
            if current is not None:
                current.copy_to = _parse_metadata_path(line[len("copy to ") :])
            index += 1
            continue

        if line.startswith("deleted file mode"):
            if current is not None:
                current.deleted_mode = True
            index += 1
            continue

        index += 1

    paths = {path for path in (_section_path(section) for section in sections) if path}
    return tuple(sorted(paths))


def filter_findings_to_paths(
    findings: Iterable[Finding],
    changed_paths: Iterable[str],
    include_repo_level: bool = True,
) -> tuple[Finding, ...]:
    """Return findings whose evidence intersects ``changed_paths``.

    Evidence entries may be plain repo-relative paths or ``path:line`` /
    ``path:line:column`` references.  Findings without evidence are
    repository-level: they are kept when ``include_repo_level`` is true.
    Results are sorted with :meth:`Finding.sort_key` for deterministic output.
    """
    changed = _normalize_changed_paths(changed_paths)
    kept = [
        finding
        for finding in findings
        if _finding_in_scope(finding, changed, include_repo_level)
    ]
    return tuple(sorted(kept, key=_finding_sort_key))


def _skip_hunk(lines: list[str], index: int) -> int:
    """Return the index just past the hunk starting at ``index``."""
    match = _HUNK_COUNT_RE.match(lines[index])
    old_remaining = int(match.group("old_count") or 1) if match else 1
    new_remaining = int(match.group("new_count") or 1) if match else 1
    index += 1
    while index < len(lines) and (old_remaining > 0 or new_remaining > 0):
        line = lines[index]
        if line.startswith(_DIFF_GIT_PREFIX):
            break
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
            break
        index += 1
    return index


def _parse_header_path(raw: str) -> object:
    token = _header_token(raw)
    if token is None:
        return None
    return _normalize_header_path(token)


def _parse_metadata_path(raw: str) -> object:
    token = _header_token(raw)
    if token is None:
        return None
    return _normalize_repo_path(token)


def _header_token(raw: str) -> str | None:
    """Extract a path token from a ---/+++ header or rename/copy line."""
    raw = raw.rstrip()
    if not raw:
        return None
    if raw.startswith('"'):
        consumed = _consume_quoted(raw)
        return consumed[0] if consumed is not None else None
    # Git quotes tabs in paths, so a literal tab separates a traditional
    # unified-diff timestamp.
    return raw.split("\t", 1)[0].rstrip()


def _normalize_header_path(token: str) -> object:
    if token == _DEV_NULL:
        return _DELETED
    path = token[2:] if token.startswith(("a/", "b/")) else token
    return _normalize_repo_path(path)


def _normalize_repo_path(path: str) -> str | None:
    if not path:
        return None
    try:
        normalized = repo_path(path)
    except (TypeError, ValueError):
        return None
    return None if normalized in ("", ".") else normalized


def _normalize_changed_paths(changed_paths: Iterable[str]) -> frozenset[str]:
    if isinstance(changed_paths, str):
        changed_paths = (changed_paths,)
    normalized: set[str] = set()
    for path in changed_paths:
        if not isinstance(path, str):
            continue
        safe = _normalize_repo_path(path)
        if safe is not None:
            normalized.add(safe)
    return frozenset(normalized)


def _finding_in_scope(
    finding: Finding, changed: frozenset[str], include_repo_level: bool
) -> bool:
    evidence = getattr(finding, "evidence", ()) or ()
    if isinstance(evidence, str):
        evidence = (evidence,)
    if not evidence:
        return include_repo_level
    return any(_evidence_matches(item, changed) for item in evidence)


def _evidence_matches(evidence: object, changed: frozenset[str]) -> bool:
    if not isinstance(evidence, str):
        return False
    candidates = [evidence]
    line_suffix = _LINE_SUFFIX_RE.match(evidence)
    if line_suffix is not None:
        candidates.append(line_suffix.group("path"))
    for candidate in candidates:
        normalized = _normalize_repo_path(candidate)
        if normalized is not None and normalized in changed:
            return True
    return False


def _finding_sort_key(finding: Finding) -> tuple[str, tuple[str, ...], str]:
    sort_key = getattr(finding, "sort_key", None)
    if callable(sort_key):
        return sort_key()
    evidence = getattr(finding, "evidence", ()) or ()
    if isinstance(evidence, str):
        evidence = (evidence,)
    return (
        str(getattr(finding, "id", "")),
        tuple(evidence),
        str(getattr(finding, "message", "")),
    )


def _section_path(section: _Section) -> str | None:
    if section.plus is not _MISSING:
        return section.plus if isinstance(section.plus, str) else None
    if section.deleted_mode:
        return None
    # Rename/copy metadata names the destination unambiguously; the
    # ``diff --git`` b/ path is the fallback for mode-only/binary changes.
    if section.rename_to is not _MISSING:
        return _metadata_path(section.rename_to, section.header_b)
    if section.copy_to is not _MISSING:
        return _metadata_path(section.copy_to, section.header_b)
    return section.header_b if isinstance(section.header_b, str) else None


def _metadata_path(metadata: object, header_b: object) -> str | None:
    if not isinstance(metadata, str):
        return None
    if isinstance(header_b, str) and metadata.startswith(("a/", "b/")):
        # Some producers repeat the a/ b/ prefix in rename/copy metadata.
        # Prefer the header path when stripping that prefix agrees with it.
        stripped = _normalize_repo_path(metadata[2:])
        if stripped == header_b:
            return header_b
    return metadata


def _parse_diff_git(rest: str) -> tuple[str | None, str | None]:
    """Split the text after ``diff --git`` into its a/ and b/ paths."""
    rest = rest.rstrip()
    if not rest:
        return None, None

    if rest.startswith('"'):
        first = _consume_quoted(rest)
        if first is None:
            return None, None
        raw_a, remainder = first
        remainder = remainder.strip()
        if remainder.startswith('"'):
            second = _consume_quoted(remainder)
            if second is None:
                return raw_a, None
            return raw_a, second[0]
        return raw_a, _unquoted_token(remainder)

    candidates = [
        match.start()
        for match in re.finditer(r'[ \t](?:b/|"b/)', rest)
    ]
    fallback: tuple[str, str] | None = None
    for position in candidates:
        raw_a = rest[:position]
        raw_b_with_prefix = rest[position + 1 :]
        if raw_b_with_prefix.startswith('"'):
            consumed = _consume_quoted(raw_b_with_prefix)
            if consumed is None:
                continue
            raw_b = consumed[0]
        else:
            raw_b = _unquoted_token(raw_b_with_prefix)
        if raw_b is None:
            continue
        if fallback is None:
            fallback = (raw_a, raw_b)
        if _strip_ab(raw_a) == _strip_ab(raw_b):
            return raw_a, raw_b
    if fallback is not None:
        return fallback

    parts = rest.split()
    if len(parts) >= 2:
        return parts[0], parts[-1]
    return (parts[0] if parts else None), None


def _unquoted_token(raw: str) -> str | None:
    token = raw.split("\t", 1)[0].rstrip()
    return token or None


def _strip_ab(path: str) -> str:
    return path[2:] if path.startswith(("a/", "b/")) else path


def _consume_quoted(text: str) -> tuple[str, str] | None:
    """Consume one C-style double-quoted string, returning (value, rest)."""
    if not text.startswith('"'):
        return None
    out = bytearray()
    index = 1
    while index < len(text):
        char = text[index]
        if char == '"':
            return _decode_quoted(out), text[index + 1 :]
        if char != "\\":
            out.extend(char.encode("utf-8"))
            index += 1
            continue
        index += 1
        if index >= len(text):
            break
        escape = text[index]
        if escape in _ESCAPES:
            out.append(_ESCAPES[escape])
            index += 1
        elif escape in "01234567":
            end = index
            while end < len(text) and end < index + 3 and text[end] in "01234567":
                end += 1
            out.append(int(text[index:end], 8) & 0xFF)
            index = end
        elif escape == "x":
            end = index + 1
            while (
                end < len(text)
                and end < index + 3
                and text[end] in "0123456789abcdefABCDEF"
            ):
                end += 1
            if end == index + 1:
                out.extend(b"x")
            else:
                out.append(int(text[index + 1 : end], 16) & 0xFF)
            index = end
        else:
            out.extend(escape.encode("utf-8"))
            index += 1
    return None


def _decode_quoted(data: bytearray) -> str:
    return bytes(data).decode("utf-8", errors="replace")