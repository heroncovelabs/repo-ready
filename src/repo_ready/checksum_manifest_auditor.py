"""Audit ``sha256sum`` manifest text for malformed, duplicate or unsafe entries.

:func:`auditChecksumManifest` parses the output format of GNU ``sha256sum``:
one entry per line made of a digest, a space, a mode character (a space for
text mode, ``*`` for binary mode) and the file path. A line starting with a
backslash holds an escaped path in which ``\\\\``, ``\\n`` and ``\\r`` stand
for a backslash, a newline and a carriage return. Blank lines are ignored and
``\\r\\n`` line endings are accepted.

Every problem is reported as a finding with one rule:

- ``malformed_line`` (error): the line does not have the
  ``<digest> <mode><path>`` shape or holds an invalid escape sequence; no
  other rule is checked for it;
- ``invalid_digest`` (error): the digest is not 64 hexadecimal digits;
- ``uppercase_digest`` (warning): the digest is valid but not lowercase, the
  form ``sha256sum`` itself writes;
- ``empty_path`` (error): the entry names no file;
- ``absolute_path`` (error): the path starts with ``/`` or ``\\`` or a drive
  letter such as ``C:``;
- ``path_traversal`` (error): a path component is ``..``; both ``/`` and
  ``\\`` count as separators so Windows-style paths are caught too;
- ``duplicate_path`` (error): the path names the same file as an earlier
  entry once ``.`` components and repeated separators are removed.

Only the Python standard library is used. Entries keep manifest order and
findings are sorted by line and rule, so results are fully deterministic.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass

__all__ = [
    "RULES",
    "ChecksumManifestReport",
    "ManifestEntry",
    "ManifestFinding",
    "auditChecksumManifest",
]

ERROR = "error"
WARNING = "warning"

# Rule identifiers in the order findings on the same line are reported.
RULES = (
    "malformed_line",
    "invalid_digest",
    "uppercase_digest",
    "empty_path",
    "absolute_path",
    "path_traversal",
    "duplicate_path",
)

_RULE_ORDER = {rule: index for index, rule in enumerate(RULES)}

_LINE = re.compile(r"(?P<digest>[^ ]+) (?P<mode>[ *])(?P<path>.*)", re.DOTALL)
_HEX_DIGEST = re.compile(r"[0-9a-fA-F]{64}")
_ESCAPE = re.compile(r"\\(.?)", re.DOTALL)
_ESCAPES = {"\\": "\\", "n": "\n", "r": "\r"}
_DRIVE = re.compile(r"[A-Za-z]:")
_SEPARATOR = re.compile(r"[/\\]")


@dataclass(frozen=True)
class ManifestEntry:
    """One parsed manifest line: ``line`` is 1-based, ``binary`` is ``*`` mode."""

    line: int
    digest: str
    path: str
    binary: bool

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class ManifestFinding:
    """One problem found on manifest line ``line``."""

    line: int
    path: str
    rule: str
    severity: str
    message: str

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class ChecksumManifestReport:
    """Parsed entries and findings for one manifest."""

    entries: tuple[ManifestEntry, ...]
    findings: tuple[ManifestFinding, ...]

    @property
    def ok(self) -> bool:
        """True when no finding has error severity."""
        return all(finding.severity != ERROR for finding in self.findings)

    def to_dict(self) -> dict:
        return {
            "ok": self.ok,
            "entries": [entry.to_dict() for entry in self.entries],
            "findings": [finding.to_dict() for finding in self.findings],
        }


def _unescape(path: str) -> str | None:
    """Undo ``sha256sum`` path escaping; return ``None`` on an invalid escape."""
    invalid = False

    def replace(match: re.Match[str]) -> str:
        nonlocal invalid
        if match.group(1) not in _ESCAPES:
            invalid = True
            return ""
        return _ESCAPES[match.group(1)]

    result = _ESCAPE.sub(replace, path)
    return None if invalid else result


def _components(path: str) -> list[str]:
    return [part for part in _SEPARATOR.split(path) if part not in ("", ".")]


def _is_absolute(path: str) -> bool:
    return path[:1] in ("/", "\\") or bool(_DRIVE.match(path))


def _check_digest(line: int, path: str, digest: str) -> list[ManifestFinding]:
    if not _HEX_DIGEST.fullmatch(digest):
        message = f"digest {digest!r} is not 64 hexadecimal digits"
        return [ManifestFinding(line, path, "invalid_digest", ERROR, message)]
    if digest != digest.lower():
        message = "digest is not lowercase hexadecimal"
        return [ManifestFinding(line, path, "uppercase_digest", WARNING, message)]
    return []


def _check_path(line: int, path: str) -> list[ManifestFinding]:
    if not path:
        return [ManifestFinding(line, path, "empty_path", ERROR, "entry has no file path")]
    findings = []
    if _is_absolute(path):
        findings.append(ManifestFinding(line, path, "absolute_path", ERROR, f"path {path!r} is absolute"))
    if ".." in _SEPARATOR.split(path):
        message = f"path {path!r} escapes the manifest directory"
        findings.append(ManifestFinding(line, path, "path_traversal", ERROR, message))
    return findings


def auditChecksumManifest(text: str) -> ChecksumManifestReport:
    """Parse ``sha256sum`` manifest ``text`` and report every problem found.

    Raises :class:`TypeError` when ``text`` is not a string.
    """
    if not isinstance(text, str):
        raise TypeError(f"manifest text must be a str, not {type(text).__name__}")
    entries: list[ManifestEntry] = []
    findings: list[ManifestFinding] = []
    first_seen: dict[tuple[str, ...], ManifestEntry] = {}
    for number, raw in enumerate(text.split("\n"), start=1):
        line = raw.removesuffix("\r")
        if not line.strip():
            continue
        escaped = line.startswith("\\")
        match = _LINE.fullmatch(line[1:] if escaped else line)
        path = None
        if match is not None:
            path = _unescape(match.group("path")) if escaped else match.group("path")
        if match is None or path is None:
            message = "line is not '<digest> <mode><path>' with valid escapes"
            findings.append(ManifestFinding(number, line, "malformed_line", ERROR, message))
            continue
        entry = ManifestEntry(number, match.group("digest"), path, match.group("mode") == "*")
        entries.append(entry)
        findings.extend(_check_digest(number, path, entry.digest))
        findings.extend(_check_path(number, path))
        key = tuple(_components(path))
        if not key:
            continue
        if key in first_seen:
            original = first_seen[key]
            detail = "same" if original.digest.lower() == entry.digest.lower() else "a different"
            message = f"path {path!r} repeats line {original.line} with {detail} digest"
            findings.append(ManifestFinding(number, path, "duplicate_path", ERROR, message))
        else:
            first_seen[key] = entry
    findings.sort(key=lambda finding: (finding.line, _RULE_ORDER[finding.rule]))
    return ChecksumManifestReport(tuple(entries), tuple(findings))
