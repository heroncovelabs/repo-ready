"""Scan a repository for MIT license and personal-name attribution hygiene.

Pure standard library and purely static: file text is read as plain text,
never imported or executed.  :func:`scan_license_hygiene` takes a mapping of
repository-relative path to file text and the repository ``visibility``
(:data:`PUBLIC_REPO` or :data:`PRIVATE_REPO`) and returns a
:class:`ScanReport` of :class:`ScanFinding` records in deterministic order.

Checks
------
- ``missing_license`` -- a public repo has no top-level ``LICENSE``,
  ``LICENSE.md``, ``LICENSE.txt`` or ``COPYING`` file;
- ``not_mit_license`` -- a top-level license file of a public repo does not
  carry the MIT license text;
- ``non_mit_spdx`` -- a ``SPDX-License-Identifier`` line in a public repo names
  an expression other than ``MIT``;
- ``unapproved_holder`` -- a ``Copyright <year> <holder>`` line names a holder
  that is not in ``approved_holders`` (by default only
  :data:`DEFAULT_HOLDER`), or names no holder at all;
- ``author_tag`` -- an ``@author`` or ``Author:`` line credits someone other
  than an approved holder;
- ``personal_name`` -- a line contains, as a whole word and ignoring case, an
  entry of the caller-supplied ``personal_names`` denylist.

The three license checks apply to a public repo only.  The attribution checks
apply to both visibilities: they are errors in a public repo and warnings in
a private repo.  A report is ``ok`` when it holds no error.

Findings never echo the matched holder or name, so a report can be shared
without repeating the personal data it flags.  Each ``(path, line, kind)``
is reported at most once, and findings are sorted by path, line and then
kind in :data:`FINDING_KINDS` order.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

__all__ = [
    "AUTHOR_TAG",
    "DEFAULT_HOLDER",
    "ERROR",
    "FINDING_KINDS",
    "LICENSE_FILENAMES",
    "MISSING_LICENSE",
    "NON_MIT_SPDX",
    "NOT_MIT_LICENSE",
    "PERSONAL_NAME",
    "PRIVATE_REPO",
    "PUBLIC_REPO",
    "UNAPPROVED_HOLDER",
    "VISIBILITIES",
    "WARNING",
    "ScanFinding",
    "ScanReport",
    "render_report",
    "scan_license_hygiene",
]

PUBLIC_REPO = "public repo"
PRIVATE_REPO = "private repo"
VISIBILITIES: tuple[str, ...] = (PUBLIC_REPO, PRIVATE_REPO)

#: The only copyright holder approved by default.
DEFAULT_HOLDER = "The Ormas team"

MISSING_LICENSE = "missing_license"
NOT_MIT_LICENSE = "not_mit_license"
NON_MIT_SPDX = "non_mit_spdx"
UNAPPROVED_HOLDER = "unapproved_holder"
AUTHOR_TAG = "author_tag"
PERSONAL_NAME = "personal_name"

#: Finding kinds, in report order for findings on the same line.
FINDING_KINDS: tuple[str, ...] = (
    MISSING_LICENSE,
    NOT_MIT_LICENSE,
    NON_MIT_SPDX,
    UNAPPROVED_HOLDER,
    AUTHOR_TAG,
    PERSONAL_NAME,
)
_KIND_ORDER: dict[str, int] = {kind: index for index, kind in enumerate(FINDING_KINDS)}
_LICENSE_KINDS = frozenset({MISSING_LICENSE, NOT_MIT_LICENSE, NON_MIT_SPDX})

ERROR = "error"
WARNING = "warning"

#: Top-level file names (compared case-insensitively) holding the license.
LICENSE_FILENAMES: tuple[str, ...] = ("license", "license.md", "license.txt", "copying")

_MIT_MARKERS = ("mit license", "permission is hereby granted, free of charge")

_COPYRIGHT_RE = re.compile(
    r"\bcopyright\b\s*(?:\(c\)|©)?\s*"
    r"\d{4}(?:\s*[-–,]\s*\d{4})*\s*,?\s*(?P<holder>.*)$",
    re.IGNORECASE,
)
_SPDX_RE = re.compile(r"SPDX-License-Identifier:\s*(?P<expr>.*)$", re.IGNORECASE)
_AUTHOR_RE = re.compile(r"(?:@author\b|\bauthor\s*:)\s*(?P<value>.*)$", re.IGNORECASE)
_RIGHTS_RE = re.compile(r"\s*all rights reserved\.?\s*$", re.IGNORECASE)
_COMMENT_CLOSERS = ("*/", "-->")

_MESSAGES: dict[str, str] = {
    MISSING_LICENSE: "public repo has no top-level LICENSE file",
    NOT_MIT_LICENSE: "license file does not carry the MIT license text",
    NON_MIT_SPDX: "SPDX license identifier is not MIT",
    UNAPPROVED_HOLDER: "copyright line does not name an approved holder",
    AUTHOR_TAG: "author tag credits someone other than an approved holder",
    PERSONAL_NAME: "line contains a denylisted personal name",
}


@dataclass(frozen=True)
class ScanFinding:
    """One hygiene problem: ``line`` is 1-based, or 0 for a file-level finding."""

    path: str
    line: int
    kind: str
    severity: str

    def __post_init__(self) -> None:
        if self.kind not in _KIND_ORDER:
            raise ValueError(f"unknown finding kind: {self.kind!r}")
        if self.severity not in (ERROR, WARNING):
            raise ValueError(f"unknown severity: {self.severity!r}")

    @property
    def message(self) -> str:
        """A deterministic one-line description that never echoes file text."""
        location = f"{self.path}:{self.line}" if self.line else self.path
        return f"{location}: {self.severity}: {_MESSAGES[self.kind]}"

    def to_dict(self) -> dict[str, Any]:
        return {
            "path": self.path,
            "line": self.line,
            "kind": self.kind,
            "severity": self.severity,
            "message": self.message,
        }


@dataclass(frozen=True)
class ScanReport:
    """Outcome of :func:`scan_license_hygiene`."""

    visibility: str
    files_scanned: int
    findings: tuple[ScanFinding, ...]

    @property
    def counts(self) -> dict[str, int]:
        """Number of findings per kind, keyed in :data:`FINDING_KINDS` order."""
        return {kind: sum(f.kind == kind for f in self.findings) for kind in FINDING_KINDS}

    @property
    def ok(self) -> bool:
        """True when the report holds no error finding."""
        return all(finding.severity != ERROR for finding in self.findings)

    def to_dict(self) -> dict[str, Any]:
        return {
            "visibility": self.visibility,
            "files_scanned": self.files_scanned,
            "findings": [finding.to_dict() for finding in self.findings],
            "counts": self.counts,
            "ok": self.ok,
        }


# --------------------------------------------------------------------------- #
# Input validation


def _normalize_label(text: str) -> str:
    """Casefold ``text``, collapse whitespace and drop trailing periods."""
    return " ".join(text.split()).rstrip(".").strip().casefold()


def _validate_labels(values: object, what: str) -> tuple[str, ...]:
    if isinstance(values, (str, bytes)) or not isinstance(values, Sequence):
        raise TypeError(f"{what} must be a sequence of strings")
    labels: list[str] = []
    for value in values:
        if not isinstance(value, str):
            raise TypeError(f"{what} entries must be strings, got {type(value).__name__}")
        if not value.strip():
            raise ValueError(f"{what} entries must not be blank")
        labels.append(value)
    return tuple(labels)


def _validate_files(files: object) -> dict[str, str]:
    if not isinstance(files, Mapping):
        raise TypeError(f"files must be a mapping, got {type(files).__name__}")
    texts: dict[str, str] = {}
    for raw_path, content in files.items():
        if not isinstance(raw_path, str):
            raise TypeError(f"file paths must be strings, got {type(raw_path).__name__}")
        path = raw_path.replace("\\", "/")
        while path.startswith("./"):
            path = path[2:]
        if not path:
            raise ValueError("file paths must not be empty")
        if isinstance(content, (bytes, bytearray)):
            text = bytes(content).decode("utf-8", errors="replace")
        elif isinstance(content, str):
            text = content
        else:
            raise TypeError(
                f"file content must be text or bytes, got {type(content).__name__}"
            )
        texts.setdefault(path, text)
    return texts


# --------------------------------------------------------------------------- #
# Line checks


def _clean_value(value: str) -> str:
    """Strip comment closers and an ``All rights reserved`` suffix from a value."""
    value = value.strip()
    for closer in _COMMENT_CLOSERS:
        if value.endswith(closer):
            value = value[: -len(closer)].strip()
    return _RIGHTS_RE.sub("", value).strip()


def _is_license_file(path: str) -> bool:
    return "/" not in path and path.casefold() in LICENSE_FILENAMES


def _is_mit(text: str) -> bool:
    folded = " ".join(text.split()).casefold()
    return any(marker in folded for marker in _MIT_MARKERS)


def _line_kinds(
    line: str,
    approved: frozenset[str],
    name_patterns: Sequence[re.Pattern[str]],
) -> list[str]:
    """Return the finding kinds raised by one line, before visibility filtering."""
    kinds: list[str] = []
    spdx = _SPDX_RE.search(line)
    if spdx and _clean_value(spdx.group("expr")) != "MIT":
        kinds.append(NON_MIT_SPDX)
    copyright_match = _COPYRIGHT_RE.search(line)
    if copyright_match:
        holder = _normalize_label(_clean_value(copyright_match.group("holder")))
        if holder not in approved:
            kinds.append(UNAPPROVED_HOLDER)
    author = _AUTHOR_RE.search(line)
    if author:
        value = _normalize_label(_clean_value(author.group("value")))
        if value and value not in approved:
            kinds.append(AUTHOR_TAG)
    if any(pattern.search(line) for pattern in name_patterns):
        kinds.append(PERSONAL_NAME)
    return kinds


# --------------------------------------------------------------------------- #
# Scanning


def scan_license_hygiene(
    files: Mapping[str, str | bytes],
    visibility: str,
    approved_holders: Sequence[str] = (DEFAULT_HOLDER,),
    personal_names: Sequence[str] = (),
) -> ScanReport:
    """Scan ``files`` for MIT license and personal-name attribution problems.

    Args:
        files: Mapping of repository-relative path to file text or bytes
            (bytes are decoded as UTF-8 with replacement).  Backslashes become
            ``/`` and a leading ``./`` is dropped; duplicate paths keep the
            first entry.
        visibility: :data:`PUBLIC_REPO` or :data:`PRIVATE_REPO`.
        approved_holders: Holders allowed in copyright and author lines,
            compared ignoring case, extra whitespace and trailing periods.
        personal_names: Names that must not appear anywhere in the files.

    Returns:
        A :class:`ScanReport` with findings sorted by path, line and kind.

    Raises:
        TypeError: When an argument, path or file content has the wrong type.
        ValueError: When ``visibility`` is unknown, ``approved_holders`` is
            empty, or a holder, name or path is blank.
    """
    if visibility not in VISIBILITIES:
        raise ValueError(f"visibility must be one of {VISIBILITIES}, got {visibility!r}")
    holders = _validate_labels(approved_holders, "approved_holders")
    if not holders:
        raise ValueError("approved_holders must name at least one holder")
    names = _validate_labels(personal_names, "personal_names")
    texts = _validate_files(files)

    approved = frozenset(_normalize_label(holder) for holder in holders)
    name_patterns = [
        re.compile(r"(?<!\w)" + r"\s+".join(map(re.escape, name.split())) + r"(?!\w)", re.I)
        for name in names
    ]
    public = visibility == PUBLIC_REPO
    severity = ERROR if public else WARNING

    found: set[tuple[str, int, str]] = set()
    license_paths = [path for path in texts if _is_license_file(path)]
    if public and not license_paths:
        found.add(("LICENSE", 0, MISSING_LICENSE))
    for path, text in texts.items():
        if public and path in license_paths and not _is_mit(text):
            found.add((path, 0, NOT_MIT_LICENSE))
        for number, line in enumerate(text.splitlines(), start=1):
            for kind in _line_kinds(line, approved, name_patterns):
                if public or kind not in _LICENSE_KINDS:
                    found.add((path, number, kind))

    ordered = sorted(found, key=lambda item: (item[0], item[1], _KIND_ORDER[item[2]]))
    findings = tuple(ScanFinding(path, line, kind, severity) for path, line, kind in ordered)
    return ScanReport(visibility=visibility, files_scanned=len(texts), findings=findings)


def render_report(report: ScanReport) -> str:
    """Render ``report`` as deterministic Markdown signed by the Ormas team."""
    verdict = "pass" if report.ok else "fail"
    lines = [
        f"## License hygiene scan ({report.visibility})",
        "",
        f"Graded result: {verdict} -- {report.files_scanned} file(s) scanned, "
        f"{len(report.findings)} finding(s).",
        "",
    ]
    lines.extend(f"- {finding.message}" for finding in report.findings)
    if report.findings:
        lines.append("")
    lines.append(f"-- {DEFAULT_HOLDER}")
    return "\n".join(lines) + "\n"
