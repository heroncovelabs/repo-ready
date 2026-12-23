"""Deterministic, offline audit of ``sha256sum`` manifest text.

``audit_checksum_manifest`` parses the GNU coreutils line format, either
``<digest>  <path>`` (text mode) or ``<digest> *<path>`` (binary mode),
including the escaped form in which a leading backslash marks ``\\\\``, ``\\n``
and ``\\r`` sequences in the path.  Blank lines and lines starting with ``#``
are ignored, and CRLF line endings are accepted.  BSD ``--tag`` output is not
supported.  It reports:

- ``CSUM001``: a line that is not in the manifest format (``error``);
- ``CSUM002``: a digest that is not exactly 64 hexadecimal characters (``error``);
- ``CSUM003``: a digest written with uppercase hexadecimal characters (``warn``);
- ``CSUM004``: a path listed again without a conflicting digest (``warn``);
- ``CSUM005``: a path listed again with a different digest (``error``);
- ``CSUM006``: a path that is unsafe to verify: absolute, drive-qualified,
  containing ``..``, a backslash or a control character, naming no file, or
  ``-`` (standard input) (``error``);
- ``CSUM007``: a manifest with no checksum lines at all (``error``).

Paths are compared for duplicates after dropping empty and ``.`` components,
so ``a``, ``./a`` and ``.//a`` are the same file.  The check is purely textual:
no listed file is opened and symlinks are not resolved.  Messages show paths
with control characters escaped and never echo other manifest content.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

WARN = "warn"
ERROR = "error"

CSUM001 = "CSUM001"
CSUM002 = "CSUM002"
CSUM003 = "CSUM003"
CSUM004 = "CSUM004"
CSUM005 = "CSUM005"
CSUM006 = "CSUM006"
CSUM007 = "CSUM007"

_LINE_RE = re.compile(r"(?P<digest>[^ \t]+) [ *](?P<path>.+)", re.DOTALL)
_DIGEST_RE = re.compile(r"[0-9A-Fa-f]{64}")
_ESCAPED_PATH_RE = re.compile(r"(?:[^\\]|\\[\\nr])+", re.DOTALL)
_ESCAPE_RE = re.compile(r"\\([\\nr])")
_ESCAPES = {"\\": "\\", "n": "\n", "r": "\r"}
_DRIVE_RE = re.compile(r"[A-Za-z]:")


@dataclass(frozen=True)
class ChecksumEntry:
    """One well-formed manifest line; ``digest`` is normalised to lowercase."""

    line: int
    digest: str
    path: str
    binary: bool


@dataclass(frozen=True)
class ChecksumFinding:
    """One manifest problem located by 1-based line.

    ``line`` is ``0`` when the finding applies to the whole manifest.
    """

    rule_id: str
    severity: str
    line: int
    message: str


@dataclass(frozen=True)
class ChecksumAudit:
    """Parsed entries in manifest order and findings sorted by line and rule.

    An entry is listed whenever its line and digest are well formed, even if
    its path was reported; use ``ok`` before trusting any of the paths.
    """

    entries: tuple[ChecksumEntry, ...]
    findings: tuple[ChecksumFinding, ...]

    @property
    def ok(self) -> bool:
        """True when there is no ``error`` finding (warnings are allowed)."""
        return all(finding.severity != ERROR for finding in self.findings)


def audit_checksum_manifest(text: str) -> ChecksumAudit:
    """Parse ``sha256sum`` manifest text and audit digests and paths."""
    entries: list[ChecksumEntry] = []
    findings: list[ChecksumFinding] = []
    # Normalised path -> (first line, digest or None when that digest is invalid).
    seen: dict[str, tuple[int, str | None]] = {}
    checksum_lines = 0

    # Split on "\n" only: str.splitlines would also split inside some file names.
    for lineno, raw in enumerate(text.split("\n"), start=1):
        line = raw.removesuffix("\r")
        if not line or line.startswith("#"):
            continue
        checksum_lines += 1
        parsed = _parse_line(line)
        if parsed is None:
            findings.append(
                ChecksumFinding(CSUM001, ERROR, lineno, "line is not a sha256sum checksum line")
            )
            continue
        raw_digest, path, binary = parsed

        digest = None
        if _DIGEST_RE.fullmatch(raw_digest) is None:
            findings.append(
                ChecksumFinding(CSUM002, ERROR, lineno, "digest is not 64 hexadecimal characters")
            )
        else:
            digest = raw_digest.lower()
            if digest != raw_digest:
                findings.append(
                    ChecksumFinding(CSUM003, WARN, lineno, "digest is not lowercase")
                )
            entries.append(ChecksumEntry(lineno, digest, path, binary))

        problem = _path_problem(path)
        if problem is not None:
            findings.append(
                ChecksumFinding(CSUM006, ERROR, lineno, f"unsafe path {path!r}: {problem}")
            )

        key = _normalize_path(path)
        if key not in seen:
            seen[key] = (lineno, digest)
            continue
        first_line, first_digest = seen[key]
        if digest is not None and first_digest is None:
            seen[key] = (first_line, digest)
        if digest is not None and first_digest is not None and digest != first_digest:
            rule_id, severity, detail = CSUM005, ERROR, "with a different digest"
        else:
            rule_id, severity, detail = CSUM004, WARN, "again"
        findings.append(
            ChecksumFinding(
                rule_id,
                severity,
                lineno,
                f"path {path!r} from line {first_line} is listed {detail}",
            )
        )

    if not checksum_lines:
        findings.append(ChecksumFinding(CSUM007, ERROR, 0, "manifest has no checksum lines"))

    findings.sort(key=lambda f: (f.line, f.rule_id, f.message))
    return ChecksumAudit(tuple(entries), tuple(findings))


def _parse_line(line: str) -> tuple[str, str, bool] | None:
    """Return ``(digest, path, binary)``, or ``None`` when the line is malformed."""
    escaped = line.startswith("\\")
    match = _LINE_RE.fullmatch(line[1:] if escaped else line)
    if match is None:
        return None
    path = match.group("path")
    if escaped:
        if _ESCAPED_PATH_RE.fullmatch(path) is None:
            return None
        path = _ESCAPE_RE.sub(lambda m: _ESCAPES[m.group(1)], path)
    return match.group("digest"), path, match.string[match.start("path") - 1] == "*"


def _normalize_path(path: str) -> str:
    """Drop empty and ``.`` components, keeping ``..`` and any leading ``/``."""
    root = "/" if path.startswith("/") else ""
    return root + "/".join(part for part in path.split("/") if part not in ("", "."))


def _path_problem(path: str) -> str | None:
    """Return why ``path`` is unsafe to verify, or ``None`` when it is safe."""
    if any(ord(char) < 32 or 127 <= ord(char) < 160 for char in path):
        return "contains a control character"
    if path == "-":
        return "refers to standard input"
    if path.startswith("/"):
        return "is absolute"
    if "\\" in path:
        return "contains a backslash"
    normalized = _normalize_path(path)
    if _DRIVE_RE.match(normalized):
        return "is drive-qualified"
    if ".." in normalized.split("/"):
        return "contains a '..' component"
    if not normalized or path.endswith(("/", "/.")):
        return "does not name a file"
    return None
