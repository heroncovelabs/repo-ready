"""Changelog guard for Keep a Changelog Markdown (variant d28a-042).

Pure standard library, no I/O and no global state.  The public API is:

- :func:`parse_releases` returns the release headings of a changelog as a
  tuple of :class:`Release` values in document order.
- :func:`check_changelog` validates a changelog and returns a
  :class:`GuardReport` whose findings are sorted by line, then rule.

Checked rules (see the ``RULE_*`` constants):

- ``missing-unreleased``: no ``## [Unreleased]`` heading exists.
- ``duplicate-unreleased``: more than one ``## [Unreleased]`` heading exists.
- ``unreleased-order``: the Unreleased heading follows a release heading.
- ``invalid-version``: a release heading is not a valid SemVer 2.0.0 version.
- ``invalid-date``: a release heading lacks a valid ``YYYY-MM-DD`` date.
- ``duplicate-version``: the same version appears in more than one release.
- ``version-order``: releases are not in descending SemVer precedence.

Headings inside fenced code blocks are ignored.  A level-2 heading is treated
as a release when its title starts with a version number (optionally ``v``
prefixed or wrapped in square brackets); other level-2 headings are ignored.
Invalid input raises :class:`ChangelogGuardError` (a :class:`ValueError`) or
:class:`TypeError` with a message naming the offending argument.
"""

from __future__ import annotations

import datetime as _datetime
import re
from dataclasses import dataclass

__all__ = [
    "RULE_DUPLICATE_UNRELEASED",
    "RULE_DUPLICATE_VERSION",
    "RULE_INVALID_DATE",
    "RULE_INVALID_VERSION",
    "RULE_MISSING_UNRELEASED",
    "RULE_UNRELEASED_ORDER",
    "RULE_VERSION_ORDER",
    "RULES",
    "ChangelogGuardError",
    "Finding",
    "GuardReport",
    "Release",
    "check_changelog",
    "parse_releases",
]

RULE_MISSING_UNRELEASED = "missing-unreleased"
RULE_DUPLICATE_UNRELEASED = "duplicate-unreleased"
RULE_UNRELEASED_ORDER = "unreleased-order"
RULE_INVALID_VERSION = "invalid-version"
RULE_INVALID_DATE = "invalid-date"
RULE_DUPLICATE_VERSION = "duplicate-version"
RULE_VERSION_ORDER = "version-order"

#: Every rule identifier, in the order used to break ties between findings
#: that share a line number.
RULES: tuple[str, ...] = (
    RULE_MISSING_UNRELEASED,
    RULE_DUPLICATE_UNRELEASED,
    RULE_UNRELEASED_ORDER,
    RULE_INVALID_VERSION,
    RULE_INVALID_DATE,
    RULE_DUPLICATE_VERSION,
    RULE_VERSION_ORDER,
)
_RULE_RANK = {rule: index for index, rule in enumerate(RULES)}


class ChangelogGuardError(ValueError):
    """Raised for invalid arguments to the changelog guard."""


@dataclass(frozen=True)
class Release:
    """A release heading: its 1-based ``line``, normalized ``version`` string
    (without a ``v`` prefix), ``date`` (``YYYY-MM-DD`` or ``None`` when absent
    or invalid) and the parsed SemVer ``core`` and ``prerelease`` parts."""

    line: int
    version: str
    date: str | None
    core: tuple[int, int, int]
    prerelease: tuple[int | str, ...] | None


@dataclass(frozen=True)
class Finding:
    """One problem: ``rule`` (see :data:`RULES`) reported at ``line``
    (``0`` for document-level problems) with a human-readable ``message``."""

    rule: str
    line: int
    message: str


@dataclass(frozen=True)
class GuardReport:
    """Result of :func:`check_changelog`.

    ``ok`` is ``True`` exactly when ``findings`` is empty.  ``releases`` lists
    every release heading in document order.
    """

    ok: bool
    has_unreleased: bool
    releases: tuple[Release, ...]
    findings: tuple[Finding, ...]


_FENCE_RE = re.compile(r"^ {0,3}(`{3,}|~{3,})")
_HEADING_RE = re.compile(r"^ {0,3}##(?!#)[ \t]+(?P<title>.*?)(?:[ \t]+#+)?[ \t]*$")
_UNRELEASED_RE = re.compile(r"^\[?[ \t]*unreleased[ \t]*\]?$", re.IGNORECASE)
_RELEASE_LIKE_RE = re.compile(r"^\[?[ \t]*v?\d", re.IGNORECASE)
_SEMVER_RE = re.compile(
    r"^(?P<major>0|[1-9]\d*)\.(?P<minor>0|[1-9]\d*)\.(?P<patch>0|[1-9]\d*)"
    r"(?:-(?P<pre>(?:0|[1-9]\d*|\d*[A-Za-z-][0-9A-Za-z-]*)"
    r"(?:\.(?:0|[1-9]\d*|\d*[A-Za-z-][0-9A-Za-z-]*))*))?"
    r"(?:\+[0-9A-Za-z-]+(?:\.[0-9A-Za-z-]+)*)?$"
)
_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


def _require_text(value: object, name: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a str, not {type(value).__name__}")
    return value


def _prose_lines(text: str) -> list[tuple[int, str]]:
    """Return ``(line_number, line)`` pairs outside fenced code blocks."""
    prose: list[tuple[int, str]] = []
    fence: str | None = None
    for number, line in enumerate(text.splitlines(), start=1):
        match = _FENCE_RE.match(line)
        if fence is not None:
            if (
                match is not None
                and match.group(1)[0] == fence[0]
                and len(match.group(1)) >= len(fence)
                and line.strip() == match.group(1)
            ):
                fence = None
            continue
        if match is not None:
            fence = match.group(1)
            continue
        prose.append((number, line))
    return prose


def _split_release_title(title: str) -> tuple[str, str]:
    """Split a release title into ``(version_token, remainder)``."""
    if title.startswith("["):
        closing = title.find("]")
        if closing == -1:
            return title[1:].strip(), ""
        return title[1:closing].strip(), title[closing + 1 :].strip()
    parts = title.split(None, 1)
    return parts[0], (parts[1].strip() if len(parts) > 1 else "")


def _semver_core(match: re.Match[str]) -> tuple[int, int, int]:
    return (
        int(match.group("major")),
        int(match.group("minor")),
        int(match.group("patch")),
    )


def _semver_prerelease(match: re.Match[str]) -> tuple[int | str, ...] | None:
    pre = match.group("pre")
    if pre is None:
        return None
    return tuple(int(part) if part.isdigit() else part for part in pre.split("."))


def _compare_precedence(left: Release, right: Release) -> int:
    """Compare two releases by SemVer 2.0.0 precedence (-1, 0 or 1)."""
    if left.core != right.core:
        return -1 if left.core < right.core else 1
    left_pre, right_pre = left.prerelease, right.prerelease
    if left_pre is None or right_pre is None:
        if left_pre is None and right_pre is None:
            return 0
        return 1 if left_pre is None else -1
    for left_id, right_id in zip(left_pre, right_pre):
        if left_id == right_id:
            continue
        left_numeric = isinstance(left_id, int)
        right_numeric = isinstance(right_id, int)
        if left_numeric and right_numeric:
            return -1 if left_id < right_id else 1  # type: ignore[operator]
        if left_numeric != right_numeric:
            return -1 if left_numeric else 1
        return -1 if str(left_id) < str(right_id) else 1
    if len(left_pre) == len(right_pre):
        return 0
    return -1 if len(left_pre) < len(right_pre) else 1


def _parse_release_heading(
    line: int, title: str
) -> tuple[Release | None, Finding | None]:
    """Parse a release-like heading title; return ``(release, finding)``.

    Exactly one of the two is ``None`` for a release-like title.
    """
    token, remainder = _split_release_title(title)
    version = token[1:] if token[:1] in ("v", "V") else token
    match = _SEMVER_RE.match(version)
    if match is None:
        return None, Finding(
            RULE_INVALID_VERSION,
            line,
            f"line {line}: invalid semantic version in heading {title!r}",
        )
    core = _semver_core(match)
    prerelease = _semver_prerelease(match)

    date: str | None = None
    problem: Finding | None = None
    if remainder:
        separator, _, date_text = remainder.partition(" ")
        candidate = date_text.strip()
        if separator in ("-", "–", "—") and _DATE_RE.match(candidate):
            try:
                _datetime.date.fromisoformat(candidate)
                date = candidate
            except ValueError:
                pass
        if date is None:
            problem = Finding(
                RULE_INVALID_DATE,
                line,
                f"line {line}: version {version!r} has an invalid date "
                "(expected '- YYYY-MM-DD')",
            )
    else:
        problem = Finding(
            RULE_INVALID_DATE,
            line,
            f"line {line}: version {version!r} has no date (expected '- YYYY-MM-DD')",
        )
    release = Release(line, version, date, core, prerelease)
    return release, problem


def _scan(text: str) -> tuple[list[Release], list[Finding], list[int]]:
    """Return ``(releases, heading_findings, unreleased_lines)``."""
    releases: list[Release] = []
    findings: list[Finding] = []
    unreleased_lines: list[int] = []
    for line, raw in _prose_lines(text):
        heading = _HEADING_RE.match(raw)
        if heading is None:
            continue
        title = heading.group("title").strip()
        if _UNRELEASED_RE.match(title):
            unreleased_lines.append(line)
            continue
        if not _RELEASE_LIKE_RE.match(title):
            continue
        release, problem = _parse_release_heading(line, title)
        if release is not None:
            releases.append(release)
        if problem is not None:
            findings.append(problem)
    return releases, findings, unreleased_lines


def parse_releases(markdown_text: str) -> tuple[Release, ...]:
    """Return the release headings of ``markdown_text`` in document order.
    Release headings with an invalid version are omitted; use
    :func:`check_changelog` to see why.

    Raises :class:`TypeError` when ``markdown_text`` is not a ``str``.
    """
    text = _require_text(markdown_text, "markdown_text").removeprefix("\ufeff")
    releases, _, _ = _scan(text)
    return tuple(releases)


def check_changelog(markdown_text: str) -> GuardReport:
    """Validate a Keep a Changelog document and return a :class:`GuardReport`.

    Findings are sorted by ``(line, rule)`` so identical inputs always produce
    identical reports.  An empty document is reported as missing its
    Unreleased section.

    Raises :class:`TypeError` when ``markdown_text`` is not a ``str``.
    """
    text = _require_text(markdown_text, "markdown_text").removeprefix("\ufeff")
    releases, heading_findings, unreleased_lines = _scan(text)
    findings: list[Finding] = list(heading_findings)

    if not unreleased_lines:
        findings.append(
            Finding(
                RULE_MISSING_UNRELEASED,
                0,
                "missing Unreleased section (expected a '## [Unreleased]' heading)",
            )
        )
    else:
        for extra in unreleased_lines[1:]:
            findings.append(
                Finding(
                    RULE_DUPLICATE_UNRELEASED,
                    extra,
                    f"line {extra}: duplicate Unreleased section "
                    f"(first on line {unreleased_lines[0]})",
                )
            )
        first_release = min((r.line for r in releases), default=None)
        if first_release is not None and unreleased_lines[0] > first_release:
            findings.append(
                Finding(
                    RULE_UNRELEASED_ORDER,
                    unreleased_lines[0],
                    f"line {unreleased_lines[0]}: Unreleased section must come "
                    "before all version sections",
                )
            )

    # Only well-formed versions take part in ordering and duplicate checks.
    valid = [r for r in releases if _SEMVER_RE.match(r.version) is not None]
    first_seen: dict[str, int] = {}
    for release in valid:
        # Build metadata does not affect SemVer identity, so it is ignored here.
        key = release.version.split("+", 1)[0]
        if key in first_seen:
            findings.append(
                Finding(
                    RULE_DUPLICATE_VERSION,
                    release.line,
                    f"line {release.line}: duplicate version {release.version!r} "
                    f"(first on line {first_seen[key]})",
                )
            )
        else:
            first_seen[key] = release.line

    for previous, current in zip(valid, valid[1:]):
        if _compare_precedence(current, previous) > 0:
            findings.append(
                Finding(
                    RULE_VERSION_ORDER,
                    current.line,
                    f"line {current.line}: version {current.version!r} is out of "
                    f"order (previous version on line {previous.line} is older; "
                    "versions must be in descending order)",
                )
            )

    findings.sort(key=lambda f: (f.line, _RULE_RANK[f.rule], f.message))
    return GuardReport(
        ok=not findings,
        has_unreleased=bool(unreleased_lines),
        releases=tuple(releases),
        findings=tuple(findings),
    )
