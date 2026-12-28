"""Pure, stdlib-only audit of ``requirements.lock``-style lines (variant d28a-003).

``audit_lock_lines`` takes the lines of a pip requirements lock file and reports:

- parsed package entries (``LockEntry``), in source-line order;
- ``UNPINNED`` issues for requirements not pinned to one exact version with
  ``==``/``===`` (bare names, ranges, wildcards);
- ``MALFORMED`` issues for lines that cannot be parsed or carry an invalid
  ``--hash=`` option; malformed lines produce no entry;
- duplicate packages, grouped by PEP 503 normalized name;
- the hash coverage ratio: entries with at least one valid hash divided by the
  number of entries.

Rules:

- Blank lines and full-line comments are skipped; inline `` #`` comments are
  stripped. Lines starting with ``-`` (pip options such as ``-r`` or
  ``--index-url``) are skipped and counted in ``LockAudit.ignored_option_lines``.
- Environment markers after ``;`` are kept verbatim on the entry.
- Accepted hashes are ``--hash=sha256:<64 hex>``, ``sha384:<96 hex>`` or
  ``sha512:<128 hex>`` with lowercase hex digits.

Invalid *input types* (non-sequence, non-``str`` items) raise ``TypeError``;
items containing line breaks raise ``ValueError`` because they suggest that a
whole file was passed as a single record. Malformed *content* never raises: it
is reported as a ``MALFORMED`` issue. Messages name the line number and package
but never echo raw lines, which may carry credentials in URLs.

This module performs no I/O, holds no state and has no third-party dependencies.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

UNPINNED = "UNPINNED"
MALFORMED = "MALFORMED"

_NAME_PATTERN = r"[A-Za-z0-9](?:[A-Za-z0-9._-]*[A-Za-z0-9])?"
_EXTRAS_PATTERN = r"[A-Za-z0-9._,\s-]*"
_VERSION_PATTERN = r"[A-Za-z0-9][A-Za-z0-9._+!-]*"

_SPEC_RE = re.compile(rf"({_NAME_PATTERN})\s*(?:\[({_EXTRAS_PATTERN})\])?\s*(.*)")
_CLAUSE_RE = re.compile(r"(===|==|!=|~=|>=|<=|>|<)\s*([A-Za-z0-9*._+!-]+)")
_VERSION_RE = re.compile(_VERSION_PATTERN)
_HASH_RE = re.compile(r"--hash=(sha256|sha384|sha512):([0-9a-f]+)")
_HASH_LENGTHS = {"sha256": 64, "sha384": 96, "sha512": 128}
_NORMALIZE_RE = re.compile(r"[-_.]+")
_INLINE_COMMENT_RE = re.compile(r"\s#")


@dataclass(frozen=True)
class LockEntry:
    """One parsed requirement. ``version`` is ``None`` when it is not pinned."""

    line: int
    name: str
    normalized_name: str
    version: str | None
    hashes: tuple[str, ...]
    marker: str | None

    @property
    def pinned(self) -> bool:
        return self.version is not None

    @property
    def hashed(self) -> bool:
        return len(self.hashes) > 0


@dataclass(frozen=True)
class LockIssue:
    """A problem found on one 1-based source line."""

    line: int
    kind: str
    message: str


@dataclass(frozen=True)
class DuplicatePackage:
    """A normalized package name that appears on more than one entry line."""

    normalized_name: str
    lines: tuple[int, ...]
    versions: tuple[str | None, ...]


@dataclass(frozen=True)
class LockAudit:
    """Result of ``audit_lock_lines``; all tuples are deterministically ordered."""

    entries: tuple[LockEntry, ...]
    issues: tuple[LockIssue, ...]
    duplicates: tuple[DuplicatePackage, ...]
    hash_coverage_ratio: float
    ignored_option_lines: int


def normalize_name(name: str) -> str:
    """Return the PEP 503 normalized form of a distribution name.

    Raises ``TypeError`` for non-``str`` input and ``ValueError`` for an empty or
    syntactically invalid name.
    """
    if not isinstance(name, str):
        raise TypeError(f"name must be str, not {type(name).__name__}")
    if not re.fullmatch(_NAME_PATTERN, name):
        raise ValueError(f"invalid distribution name: {name!r}")
    return _NORMALIZE_RE.sub("-", name).lower()


def hash_coverage_ratio(entries: Sequence[LockEntry]) -> float:
    """Return hashed entries divided by all entries; ``0.0`` when there are none."""
    entries = _validate_entries(entries)
    if not entries:
        return 0.0
    return sum(1 for entry in entries if entry.hashed) / len(entries)


def find_duplicates(entries: Sequence[LockEntry]) -> tuple[DuplicatePackage, ...]:
    """Group entries by normalized name and return groups with more than one entry.

    Groups are sorted by normalized name; lines and versions follow source order.
    """
    entries = _validate_entries(entries)
    groups: dict[str, list[LockEntry]] = {}
    for entry in entries:
        groups.setdefault(entry.normalized_name, []).append(entry)
    return tuple(
        DuplicatePackage(
            normalized_name=name,
            lines=tuple(e.line for e in group),
            versions=tuple(e.version for e in group),
        )
        for name, group in sorted(groups.items())
        if len(group) > 1
    )


def audit_lock_lines(lines: Sequence[str]) -> LockAudit:
    """Parse and audit lock-file lines; ``lines[0]`` is reported as line 1."""
    if isinstance(lines, (str, bytes)) or not isinstance(lines, Sequence):
        raise TypeError("lines must be a sequence of str, not a single string")

    entries: list[LockEntry] = []
    issues: list[LockIssue] = []
    ignored_options = 0

    for index, raw in enumerate(lines):
        if not isinstance(raw, str):
            raise TypeError(
                f"line {index + 1} must be str, not {type(raw).__name__}"
            )
        if "\n" in raw or "\r" in raw:
            raise ValueError(
                f"line {index + 1} contains a line break; pass one record per item"
            )
        number = index + 1
        text = _strip_comment(raw)
        if not text:
            continue
        if text.startswith("-"):
            ignored_options += 1
            continue
        result = _parse_requirement(number, text)
        if isinstance(result, LockIssue):
            issues.append(result)
            continue
        entry, unpinned_issue = result
        entries.append(entry)
        if unpinned_issue is not None:
            issues.append(unpinned_issue)

    issues.sort(key=lambda issue: (issue.line, issue.kind, issue.message))
    frozen_entries = tuple(entries)
    return LockAudit(
        entries=frozen_entries,
        issues=tuple(issues),
        duplicates=find_duplicates(frozen_entries),
        hash_coverage_ratio=hash_coverage_ratio(frozen_entries),
        ignored_option_lines=ignored_options,
    )


def _strip_comment(raw: str) -> str:
    text = raw.strip()
    if text.startswith("#"):
        return ""
    return _INLINE_COMMENT_RE.split(text, maxsplit=1)[0].strip()


def _parse_requirement(
    number: int, text: str
) -> tuple[LockEntry, LockIssue | None] | LockIssue:
    body, separator, after = text.partition(";")
    marker: str | None = None
    if separator:
        option_start = re.search(r"\s--", after)
        marker_text = after if option_start is None else after[: option_start.start()]
        if option_start is not None:
            body = f"{body} {after[option_start.start():]}"
        marker = marker_text.strip()
        if not marker:
            return _malformed(number, "empty environment marker after ';'")

    tokens = body.split()
    spec_tokens: list[str] = []
    hash_tokens: list[str] = []
    for token in tokens:
        if token.startswith("--") or hash_tokens:
            hash_tokens.append(token)
        else:
            spec_tokens.append(token)

    spec_match = _SPEC_RE.fullmatch(" ".join(spec_tokens))
    if spec_match is None:
        return _malformed(number, "cannot parse requirement name or specifier")
    name, spec_rest = spec_match.group(1), spec_match.group(3)

    hashes: list[str] = []
    for token in hash_tokens:
        hash_match = _HASH_RE.fullmatch(token)
        if hash_match is None or len(hash_match.group(2)) != _HASH_LENGTHS[hash_match.group(1)]:
            return _malformed(number, f"invalid hash option for package {name!r}")
        hashes.append(token[len("--hash="):])

    version, malformed_reason = _pinned_version(spec_rest)
    if malformed_reason is not None:
        return _malformed(number, f"{malformed_reason} for package {name!r}")

    entry = LockEntry(
        line=number,
        name=name,
        normalized_name=normalize_name(name),
        version=version,
        hashes=tuple(hashes),
        marker=marker,
    )
    if version is None:
        return entry, LockIssue(
            line=number,
            kind=UNPINNED,
            message=f"line {number}: package {name!r} is not pinned with ==<version>",
        )
    return entry, None


def _pinned_version(spec_rest: str) -> tuple[str | None, str | None]:
    """Return ``(version, None)`` for an exact pin, ``(None, None)`` when unpinned,
    or ``(None, reason)`` when the specifier cannot be parsed."""
    spec = spec_rest.strip()
    if not spec:
        return None, None
    if spec.startswith("(") and spec.endswith(")"):
        spec = spec[1:-1].strip()
    clauses: list[tuple[str, str]] = []
    for part in spec.split(","):
        clause = _CLAUSE_RE.fullmatch(part.strip())
        if clause is None:
            return None, "cannot parse version specifier"
        clauses.append((clause.group(1), clause.group(2)))
    if len(clauses) == 1:
        operator, version = clauses[0]
        if operator in ("==", "===") and "*" not in version and _VERSION_RE.fullmatch(version):
            return version, None
    return None, None


def _malformed(number: int, reason: str) -> LockIssue:
    return LockIssue(line=number, kind=MALFORMED, message=f"line {number}: {reason}")


def _validate_entries(entries: Sequence[LockEntry]) -> Sequence[LockEntry]:
    if isinstance(entries, (str, bytes)) or not isinstance(entries, Iterable):
        raise TypeError("entries must be a sequence of LockEntry")
    checked = list(entries)
    for item in checked:
        if not isinstance(item, LockEntry):
            raise TypeError(f"entries must contain LockEntry, not {type(item).__name__}")
    return checked
