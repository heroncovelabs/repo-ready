"""Parse ``sha256sum`` manifest text and audit it.

Each non-blank line must look like ``<digest><space><mode><path>`` where mode is
a space (text) or ``*`` (binary).  Blank lines and lines starting with ``#`` are
ignored.  Any other structurally malformed line raises :class:`ManifestError`.

:func:`audit_manifest` reports findings (sorted deterministically) for:

* ``bad-digest``: digest is not exactly 64 lowercase hex characters.
* ``duplicate-path``: the same normalised path appears more than once.
* ``path-traversal``: absolute path, drive path, backslash, NUL, or ``..``
  component escaping the manifest root.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

__all__ = [
    "ManifestEntry",
    "Finding",
    "ManifestError",
    "parse_manifest",
    "audit_manifest",
    "audit_manifest_text",
]

_DIGEST_RE = re.compile(r"[0-9a-f]{64}")
_DRIVE_RE = re.compile(r"[A-Za-z]:")


class ManifestError(ValueError):
    """Raised for invalid input or a malformed manifest line."""


@dataclass(frozen=True)
class ManifestEntry:
    line: int
    digest: str
    path: str
    binary: bool


@dataclass(frozen=True)
class Finding:
    line: int
    code: str
    path: str
    message: str


def parse_manifest(text: str) -> list[ManifestEntry]:
    """Parse manifest text into entries in file order."""
    if not isinstance(text, str):
        raise ManifestError("manifest text must be a string")
    entries: list[ManifestEntry] = []
    for number, raw in enumerate(text.splitlines(), start=1):
        if not raw.strip() or raw.startswith("#"):
            continue
        digest, sep, rest = raw.partition(" ")
        if not sep or not digest or len(rest) < 2 or rest[0] not in " *":
            raise ManifestError(f"line {number}: malformed manifest line")
        path = rest[1:]
        if not path.strip():
            raise ManifestError(f"line {number}: empty path")
        entries.append(ManifestEntry(number, digest, path, rest[0] == "*"))
    return entries


def _normalise(path: str) -> str | None:
    """Return the normalised relative path, or None if unsafe."""
    if "\x00" in path or "\\" in path or path.startswith("/") or _DRIVE_RE.match(path):
        return None
    parts: list[str] = []
    for part in path.split("/"):
        if part in ("", "."):
            continue
        if part == "..":
            if not parts:
                return None
            parts.pop()
        else:
            parts.append(part)
    if not parts:
        return None
    return "/".join(parts)


def audit_manifest(entries: list[ManifestEntry]) -> list[Finding]:
    """Audit parsed entries; findings are sorted by line, code, path."""
    findings: list[Finding] = []
    seen: dict[str, int] = {}
    for e in entries:
        if not _DIGEST_RE.fullmatch(e.digest):
            findings.append(Finding(e.line, "bad-digest", e.path,
                                    "digest must be 64 lowercase hex characters"))
        norm = _normalise(e.path)
        if norm is None:
            findings.append(Finding(e.line, "path-traversal", e.path,
                                    "path is absolute, escapes the root or is unsafe"))
            continue
        if norm in seen:
            findings.append(Finding(e.line, "duplicate-path", e.path,
                                    f"duplicate of line {seen[norm]}"))
        else:
            seen[norm] = e.line
    return sorted(findings, key=lambda f: (f.line, f.code, f.path))


def audit_manifest_text(text: str) -> list[Finding]:
    """Parse and audit manifest text."""
    return audit_manifest(parse_manifest(text))
