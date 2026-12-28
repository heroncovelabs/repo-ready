"""Stdlib-only guard for Keep-a-Changelog release headings (variant d28a-022).

The guard parses level-2 Markdown headings (``## [1.2.3] - 2024-01-02`` and
``## [Unreleased]``) and reports:

- ``missing-unreleased``: no ``[Unreleased]`` heading exists;
- ``unreleased-not-first``: ``[Unreleased]`` is not the first release heading;
- ``invalid-version``: a release heading carries a malformed semantic version;
- ``invalid-date``: a release heading carries a malformed or impossible date;
- ``duplicate-version``: the same version (by semver precedence) appears twice;
- ``semver-order``: releases are not listed newest first.

Headings inside fenced code blocks are ignored. The module has no side
effects: it never touches the filesystem, environment or network, and it
only depends on the standard library.
"""

from __future__ import annotations

import datetime as _dt
import re
from dataclasses import dataclass, field

__all__ = [
    "ChangelogFinding",
    "ChangelogGuardError",
    "ChangelogHeading",
    "ChangelogReport",
    "check_changelog",
    "parse_changelog",
    "compare_versions",
]

RULE_MISSING_UNRELEASED = "missing-unreleased"
RULE_UNRELEASED_NOT_FIRST = "unreleased-not-first"
RULE_INVALID_VERSION = "invalid-version"
RULE_INVALID_DATE = "invalid-date"
RULE_DUPLICATE_VERSION = "duplicate-version"
RULE_SEMVER_ORDER = "semver-order"

_FENCE_RE = re.compile(r"^ {0,3}(`{3,}|~{3,})")
_H2_RE = re.compile(r"^ {0,3}##(?![#])[ \t]+(?P<title>.*?)(?:[ \t]+#+)?[ \t]*$")
_UNRELEASED_RE = re.compile(r"^\[?[ \t]*unreleased[ \t]*\]?$", re.IGNORECASE)
_VERSION_LIKE_RE = re.compile(r"^\[?[ \t]*v?\d")
_TITLE_RE = re.compile(
    r"^\[?(?P<version>[^\]\s]+)\]?"
    r"(?:[ \t]+[-–—][ \t]*(?P<date>\S.*?))?[ \t]*$"
)
_SEMVER_RE = re.compile(
    r"^(?P<major>0|[1-9]\d*)\.(?P<minor>0|[1-9]\d*)\.(?P<patch>0|[1-9]\d*)"
    r"(?:-(?P<prerelease>(?:0|[1-9]\d*|\d*[A-Za-z-][0-9A-Za-z-]*)"
    r"(?:\.(?:0|[1-9]\d*|\d*[A-Za-z-][0-9A-Za-z-]*))*))?"
    r"(?:\+(?P<build>[0-9A-Za-z-]+(?:\.[0-9A-Za-z-]+)*))?$"
)
_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")

_Precedence = tuple[int, int, int, tuple[int | str, ...] | None]


class ChangelogGuardError(ValueError):
    """Raised for invalid arguments (wrong types), never for document content."""


@dataclass(frozen=True, slots=True)
class ChangelogHeading:
    """One parsed level-2 release heading.

    ``version`` is the raw version text (``None`` for ``[Unreleased]``),
    ``date`` the ISO date when present and valid, and ``line`` the 1-based
    line number of the heading.
    """

    line: int
    title: str
    unreleased: bool
    version: str | None
    date: _dt.date | None = None
    raw_date: str | None = None
    precedence: _Precedence | None = None


@dataclass(frozen=True, slots=True)
class ChangelogFinding:
    """A single rule violation, anchored to a 1-based line (0 = document)."""

    rule: str
    line: int
    message: str


@dataclass(frozen=True, slots=True)
class ChangelogReport:
    """Result of :func:`check_changelog`. Findings are sorted by (line, rule, message)."""

    headings: tuple[ChangelogHeading, ...] = ()
    findings: tuple[ChangelogFinding, ...] = field(default=())

    @property
    def ok(self) -> bool:
        return not self.findings


def _require_text(text: object, name: str) -> str:
    if not isinstance(text, str):
        raise ChangelogGuardError(f"{name} must be str, not {type(text).__name__}")
    return text


def _parse_precedence(version: str) -> _Precedence | None:
    match = _SEMVER_RE.match(version)
    if match is None:
        return None
    pre = match.group("prerelease")
    if pre is None:
        prerelease = None
    else:
        prerelease = tuple(
            int(part) if part.isdigit() else part for part in pre.split(".")
        )
    return (
        int(match.group("major")),
        int(match.group("minor")),
        int(match.group("patch")),
        prerelease,
    )


def _compare_identifiers(a: tuple[int | str, ...], b: tuple[int | str, ...]) -> int:
    for x, y in zip(a, b):
        if x == y:
            continue
        if isinstance(x, int) and isinstance(y, int):
            return -1 if x < y else 1
        if isinstance(x, int):  # numeric identifiers sort before alphanumeric
            return -1
        if isinstance(y, int):
            return 1
        return -1 if x < y else 1
    if len(a) == len(b):
        return 0
    return -1 if len(a) < len(b) else 1


def compare_versions(a: str, b: str) -> int:
    """Return -1, 0 or 1 comparing two semantic versions by precedence.

    Build metadata is ignored, as the semver specification requires.
    Raises :class:`ChangelogGuardError` if either value is not valid semver.
    """
    pa = _parse_precedence(_require_text(a, "a"))
    pb = _parse_precedence(_require_text(b, "b"))
    if pa is None:
        raise ChangelogGuardError(f"not a semantic version: {a!r}")
    if pb is None:
        raise ChangelogGuardError(f"not a semantic version: {b!r}")
    if pa[:3] != pb[:3]:
        return -1 if pa[:3] < pb[:3] else 1
    ra, rb = pa[3], pb[3]
    if ra == rb:
        return 0
    if ra is None:
        return 1
    if rb is None:
        return -1
    return _compare_identifiers(ra, rb)


def _parse_heading(line_no: int, title: str) -> ChangelogHeading | None:
    """Return a heading record, or None when the title is not release-like."""
    if _UNRELEASED_RE.match(title):
        return ChangelogHeading(line=line_no, title=title, unreleased=True, version=None)
    match = _TITLE_RE.match(title)
    if match is None or not _VERSION_LIKE_RE.match(title):
        return None
    version = match.group("version")
    raw_date = match.group("date")
    date: _dt.date | None = None
    if raw_date is not None and _DATE_RE.match(raw_date):
        try:
            date = _dt.date.fromisoformat(raw_date)
        except ValueError:
            date = None
    return ChangelogHeading(
        line=line_no,
        title=title,
        unreleased=False,
        version=version,
        date=date,
        raw_date=raw_date,
        precedence=_parse_precedence(version),
    )


def parse_changelog(text: str) -> tuple[ChangelogHeading, ...]:
    """Parse level-2 release headings from Keep-a-Changelog Markdown.

    Returns headings in document order. Fenced code blocks are skipped and
    headings that do not look like releases (``## About``) are ignored.
    """
    source = _require_text(text, "text")
    headings: list[ChangelogHeading] = []
    fence: str | None = None
    for number, raw in enumerate(source.splitlines(), start=1):
        line = raw.rstrip("\r")
        fence_match = _FENCE_RE.match(line)
        if fence is not None:
            stripped = line.strip()
            if (
                stripped
                and set(stripped) == {fence[0]}
                and len(stripped) >= len(fence)
            ):
                fence = None
            continue
        if fence_match:
            fence = fence_match.group(1)
            continue
        h2 = _H2_RE.match(line)
        if h2 is None:
            continue
        heading = _parse_heading(number, h2.group("title").strip())
        if heading is not None:
            headings.append(heading)
    return tuple(headings)


def check_changelog(text: str) -> ChangelogReport:
    """Validate a Keep-a-Changelog document and return a deterministic report."""
    headings = parse_changelog(text)
    findings: list[ChangelogFinding] = []

    unreleased = [h for h in headings if h.unreleased]
    if not unreleased:
        findings.append(
            ChangelogFinding(
                RULE_MISSING_UNRELEASED, 0, "no [Unreleased] section found"
            )
        )
    elif headings[0] is not unreleased[0]:
        findings.append(
            ChangelogFinding(
                RULE_UNRELEASED_NOT_FIRST,
                unreleased[0].line,
                "[Unreleased] must precede every release section",
            )
        )
    for extra in unreleased[1:]:
        findings.append(
            ChangelogFinding(
                RULE_DUPLICATE_VERSION,
                extra.line,
                "[Unreleased] section appears more than once",
            )
        )

    releases = [h for h in headings if not h.unreleased]
    seen: dict[_Precedence, ChangelogHeading] = {}
    previous: ChangelogHeading | None = None
    for release in releases:
        if release.precedence is None:
            findings.append(
                ChangelogFinding(
                    RULE_INVALID_VERSION,
                    release.line,
                    f"invalid semantic version {release.version!r}",
                )
            )
            continue
        if release.raw_date is not None and release.date is None:
            findings.append(
                ChangelogFinding(
                    RULE_INVALID_DATE,
                    release.line,
                    f"invalid ISO date {release.raw_date!r} (expected YYYY-MM-DD)",
                )
            )
        key = release.precedence
        first = seen.get(key)
        if first is not None:
            findings.append(
                ChangelogFinding(
                    RULE_DUPLICATE_VERSION,
                    release.line,
                    f"version {release.version} duplicates line {first.line}",
                )
            )
        else:
            seen[key] = release
        if previous is not None and previous.precedence is not None:
            if compare_versions(release.version or "", previous.version or "") > 0:
                findings.append(
                    ChangelogFinding(
                        RULE_SEMVER_ORDER,
                        release.line,
                        f"version {release.version} is newer than "
                        f"{previous.version} (line {previous.line}); "
                        "releases must be newest first",
                    )
                )
        previous = release

    findings.sort(key=lambda f: (f.line, f.rule, f.message))
    return ChangelogReport(headings=headings, findings=tuple(findings))
