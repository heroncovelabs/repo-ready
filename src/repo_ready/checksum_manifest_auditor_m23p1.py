"""Audit ``sha256sum`` manifest text for digest, duplicate-path and path-safety problems.

:func:`auditChecksumManifest` parses the text written by ``sha256sum`` (one
``<digest>  <path>`` line for text mode or ``<digest> *<path>`` for binary
mode) and reports each problem with one rule:

- ``malformed_line`` (error): the line is neither ``<digest>  <path>`` nor
  ``<digest> *<path>``, or it has no path;
- ``invalid_digest`` (error): the digest is not exactly 64 hexadecimal
  characters;
- ``unsafe_path`` (error): the path is absolute (``/``, ``\\`` or a drive
  letter such as ``C:``), contains a NUL character, or has a ``..`` component
  after splitting on ``/`` and ``\\``;
- ``duplicate_path`` (error): the path was already listed on an earlier line.

A line can produce several findings. Blank lines are skipped and are not
counted. Digests are normalised to lowercase in the returned entries. Only
the Python standard library is used and findings are sorted by line and
``RULES`` order, so results are fully deterministic.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass

__all__ = ["RULES", "ManifestEntry", "ManifestFinding", "auditChecksumManifest"]

ERROR = "error"

# Rule identifiers in the order findings on one line are reported.
RULES = ("malformed_line", "invalid_digest", "unsafe_path", "duplicate_path")

_RULE_ORDER = {rule: index for index, rule in enumerate(RULES)}

_LINE = re.compile(r"(?P<digest>\S+) (?P<mode>[ *])(?P<path>.*)")
_DIGEST = re.compile(r"[0-9a-fA-F]{64}")
_DRIVE = re.compile(r"[A-Za-z]:")
_SEPARATORS = re.compile(r"[/\\]")


@dataclass(frozen=True)
class ManifestEntry:
    """One valid manifest line: ``line`` is 1-based and ``digest`` is lowercase."""

    line: int
    digest: str
    path: str
    binary: bool

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class ManifestFinding:
    """One problem on manifest ``line`` (1-based); ``path`` is empty when unparsed."""

    line: int
    path: str
    rule: str
    severity: str
    message: str

    def to_dict(self) -> dict:
        return asdict(self)


def _unsafe_reason(path: str) -> str | None:
    """Return why ``path`` is unsafe to extract under a root, or ``None`` when it is safe."""
    if "\x00" in path:
        return "contains a NUL character"
    if path.startswith(("/", "\\")) or _DRIVE.match(path):
        return "is an absolute path"
    if ".." in _SEPARATORS.split(path):
        return "escapes the manifest root with '..'"
    return None


def auditChecksumManifest(manifestText: str) -> dict:
    """Audit the ``sha256sum`` manifest ``manifestText``.

    Returns a dict with ``entries`` (:class:`ManifestEntry` records for lines
    with no problem, in file order), ``findings`` (:class:`ManifestFinding`
    records sorted by line and ``RULES`` order) and ``summary`` with ``lines``
    (non-blank lines scanned), ``entries``, ``findings`` and ``ok`` (true when
    there are no findings).

    Raises:
        TypeError: When ``manifestText`` is not a string.
    """
    if not isinstance(manifestText, str):
        raise TypeError("manifestText must be a string")

    entries: list[ManifestEntry] = []
    findings: list[ManifestFinding] = []
    first_line: dict[str, int] = {}
    scanned = 0

    def add(line: int, path: str, rule: str, message: str) -> None:
        findings.append(ManifestFinding(line, path, rule, ERROR, message))

    for number, content in enumerate(manifestText.splitlines(), start=1):
        if not content.strip():
            continue
        scanned += 1
        match = _LINE.fullmatch(content)
        if match is None or not match.group("path"):
            add(number, "", "malformed_line", "expected '<sha256>  <path>' or '<sha256> *<path>'")
            continue

        digest = match.group("digest")
        path = match.group("path")
        problem = False
        if not _DIGEST.fullmatch(digest):
            add(number, path, "invalid_digest", f"digest {digest!r} is not 64 hexadecimal characters")
            problem = True
        reason = _unsafe_reason(path)
        if reason is not None:
            add(number, path, "unsafe_path", f"path {path!r} {reason}")
            problem = True
        earlier = first_line.setdefault(path, number)
        if earlier != number:
            add(number, path, "duplicate_path", f"path {path!r} already listed on line {earlier}")
            problem = True
        if not problem:
            entries.append(ManifestEntry(number, digest.lower(), path, match.group("mode") == "*"))

    findings.sort(key=lambda f: (f.line, _RULE_ORDER[f.rule]))
    summary: dict[str, object] = {
        "lines": scanned,
        "entries": len(entries),
        "findings": len(findings),
        "ok": not findings,
    }
    return {"entries": entries, "findings": findings, "summary": summary}
