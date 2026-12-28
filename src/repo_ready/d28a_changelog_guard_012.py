"""Guard Keep-a-Changelog release headings (variant d28a-012).

:func:`parse_headings` extracts level-two release headings such as
``## [Unreleased]`` and ``## [1.2.0] - 2024-05-01`` from Markdown text, and
:func:`check_changelog` validates them:

- an ``Unreleased`` section is present (unless ``require_unreleased=False``),
  appears once and precedes every release;
- every release heading carries a valid semantic version and, when a date is
  given, a real ISO ``YYYY-MM-DD`` calendar date;
- releases are listed newest first, in strictly descending SemVer precedence;
- no version is listed twice.

Headings inside fenced code blocks and headings that do not look like releases
(``## About``, ``### Added``) are ignored.  Everything is pure: no I/O, no
global state, and issues are always reported in ``(line, code)`` order.
"""

from __future__ import annotations

import datetime
import re
from dataclasses import dataclass

__all__ = [
    "ChangelogHeading",
    "GuardIssue",
    "GuardReport",
    "SemVer",
    "check_changelog",
    "parse_headings",
    "parse_semver",
]

_BOM = chr(0xFEFF)
_FENCE_RE = re.compile(r"^ {0,3}(`{3,}|~{3,})")
_HEADING_RE = re.compile(r"^ {0,3}##[ \t]+(?P<title>.*?)[ \t]*$")
_UNRELEASED_RE = re.compile(r"^\[[ \t]*unreleased[ \t]*\]$|^unreleased$", re.IGNORECASE)
_RELEASE_RE = re.compile(
    r"^(?:\[(?P<bracketed>[^\]]*)\]|(?P<bare>v?\d\S*))"
    r"(?:[ \t]+[-–—][ \t]+(?P<date>\S+))?(?P<rest>.*)$"
)
_IDENT = r"(?:0|[1-9]\d*|\d*[A-Za-z-][0-9A-Za-z-]*)"
_SEMVER_RE = re.compile(
    r"^(?P<major>0|[1-9]\d*)\.(?P<minor>0|[1-9]\d*)\.(?P<patch>0|[1-9]\d*)"
    rf"(?:-(?P<prerelease>{_IDENT}(?:\.{_IDENT})*))?"
    r"(?:\+(?P<build>[0-9A-Za-z-]+(?:\.[0-9A-Za-z-]+)*))?$"
)
_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


@dataclass(frozen=True)
class SemVer:
    """A semantic version as defined by SemVer 2.0.0."""

    major: int
    minor: int
    patch: int
    prerelease: tuple[int | str, ...] = ()
    build: tuple[str, ...] = ()

    @property
    def precedence(self) -> tuple[object, ...]:
        """Sort key implementing SemVer precedence (build metadata ignored)."""
        identifiers = tuple(
            (0, part, "") if isinstance(part, int) else (1, 0, part)
            for part in self.prerelease
        )
        return (self.major, self.minor, self.patch, not self.prerelease, identifiers)

    def __str__(self) -> str:
        text = f"{self.major}.{self.minor}.{self.patch}"
        if self.prerelease:
            text += "-" + ".".join(str(part) for part in self.prerelease)
        if self.build:
            text += "+" + ".".join(self.build)
        return text


@dataclass(frozen=True)
class ChangelogHeading:
    """A release heading; ``version`` is ``None`` for the Unreleased section."""

    line: int
    title: str
    version: SemVer | None
    date: datetime.date | None

    @property
    def is_unreleased(self) -> bool:
        return self.version is None


@dataclass(frozen=True)
class GuardIssue:
    """A single validation problem, located by 1-based line number."""

    line: int
    code: str
    message: str


@dataclass(frozen=True)
class GuardReport:
    """Result of :func:`check_changelog`."""

    headings: tuple[ChangelogHeading, ...]
    issues: tuple[GuardIssue, ...]

    @property
    def ok(self) -> bool:
        return not self.issues

    @property
    def versions(self) -> tuple[str, ...]:
        """Release versions in document order."""
        return tuple(str(h.version) for h in self.headings if h.version is not None)


def parse_semver(text: str) -> SemVer:
    """Parse ``text`` (optionally prefixed with ``v``) as a semantic version.

    Raises :class:`TypeError` for non-strings and :class:`ValueError` for
    malformed versions.
    """
    if not isinstance(text, str):
        raise TypeError(f"version must be a str, not {type(text).__name__}")
    candidate = text[1:] if text[:1] in ("v", "V") else text
    match = _SEMVER_RE.match(candidate)
    if match is None:
        raise ValueError(f"invalid semantic version: {text!r}")
    prerelease = match.group("prerelease")
    build = match.group("build")
    return SemVer(
        major=int(match.group("major")),
        minor=int(match.group("minor")),
        patch=int(match.group("patch")),
        prerelease=tuple(
            int(part) if part.isdigit() else part for part in prerelease.split(".")
        )
        if prerelease
        else (),
        build=tuple(build.split(".")) if build else (),
    )


def parse_headings(markdown: str) -> tuple[ChangelogHeading, ...]:
    """Return the release headings of ``markdown`` in document order.

    Raises :class:`TypeError` for non-strings and :class:`ValueError` (with
    the offending line number) for a malformed release heading.
    """
    headings, issues = _scan(markdown)
    if issues:
        first = issues[0]
        raise ValueError(f"line {first.line}: {first.message}")
    return headings


def check_changelog(markdown: str, *, require_unreleased: bool = True) -> GuardReport:
    """Validate the release headings of ``markdown``.

    Malformed headings are reported as issues rather than raised, so a single
    pass reports every problem.  Raises :class:`TypeError` for invalid
    argument types.
    """
    if not isinstance(require_unreleased, bool):
        raise TypeError("require_unreleased must be a bool")
    headings, issues = _scan(markdown)
    issues.extend(_unreleased_issues(headings, require_unreleased))
    releases = [h for h in headings if h.version is not None]
    issues.extend(_duplicate_issues(releases))
    issues.extend(_order_issues(releases))
    issues.sort(key=lambda issue: (issue.line, issue.code))
    return GuardReport(headings=headings, issues=tuple(issues))


def _scan(markdown: str) -> tuple[tuple[ChangelogHeading, ...], list[GuardIssue]]:
    if not isinstance(markdown, str):
        raise TypeError(f"markdown must be a str, not {type(markdown).__name__}")
    headings: list[ChangelogHeading] = []
    issues: list[GuardIssue] = []
    fence = ""
    for lineno, line in enumerate(markdown.removeprefix(_BOM).splitlines(), 1):
        fence_match = _FENCE_RE.match(line)
        if fence:
            marker = fence_match.group(1) if fence_match else ""
            if marker.startswith(fence) and line.strip() == marker:
                fence = ""
            continue
        if fence_match:
            fence = fence_match.group(1)
            continue
        heading_match = _HEADING_RE.match(line)
        if heading_match is None:
            continue
        title = heading_match.group("title")
        if _UNRELEASED_RE.match(title):
            headings.append(ChangelogHeading(lineno, title, None, None))
            continue
        heading, issue = _parse_release(lineno, title)
        if heading is not None:
            headings.append(heading)
        if issue is not None:
            issues.append(issue)
    return tuple(headings), issues


def _parse_release(
    lineno: int, title: str
) -> tuple[ChangelogHeading | None, GuardIssue | None]:
    match = _RELEASE_RE.match(title)
    if match is None:
        return None, None
    token = match.group("bracketed")
    if token is None:
        token = match.group("bare")
    try:
        version = parse_semver(token.strip())
    except ValueError:
        return None, GuardIssue(
            lineno, "invalid-version", f"invalid semantic version in heading {title!r}"
        )
    if match.group("rest").strip():
        return None, GuardIssue(
            lineno,
            "malformed-heading",
            f"unexpected text in release heading {title!r} "
            "(expected '## [X.Y.Z] - YYYY-MM-DD')",
        )
    date_text = match.group("date")
    date = None
    if date_text is not None:
        try:
            if not _DATE_RE.match(date_text):
                raise ValueError
            date = datetime.date.fromisoformat(date_text)
        except ValueError:
            return None, GuardIssue(
                lineno,
                "invalid-date",
                f"version {str(version)!r} has invalid date {date_text!r} "
                "(expected YYYY-MM-DD)",
            )
    return ChangelogHeading(lineno, title, version, date), None


def _unreleased_issues(
    headings: tuple[ChangelogHeading, ...], required: bool
) -> list[GuardIssue]:
    unreleased = [h for h in headings if h.is_unreleased]
    if not unreleased:
        if required:
            return [
                GuardIssue(
                    0,
                    "missing-unreleased",
                    "missing Unreleased section (expected a '## [Unreleased]' heading)",
                )
            ]
        return []
    first = unreleased[0]
    issues = [
        GuardIssue(
            extra.line,
            "duplicate-unreleased",
            f"duplicate Unreleased section (first on line {first.line})",
        )
        for extra in unreleased[1:]
    ]
    if headings[0] is not first:
        issues.append(
            GuardIssue(
                first.line,
                "unreleased-order",
                "Unreleased section must come before all release sections",
            )
        )
    return issues


def _duplicate_issues(releases: list[ChangelogHeading]) -> list[GuardIssue]:
    issues: list[GuardIssue] = []
    seen: dict[str, int] = {}
    for heading in releases:
        version = str(heading.version)
        if version in seen:
            issues.append(
                GuardIssue(
                    heading.line,
                    "duplicate-version",
                    f"duplicate version {version!r} (first on line {seen[version]})",
                )
            )
        else:
            seen[version] = heading.line
    return issues


def _order_issues(releases: list[ChangelogHeading]) -> list[GuardIssue]:
    issues: list[GuardIssue] = []
    for previous, current in zip(releases, releases[1:]):
        assert previous.version is not None and current.version is not None
        if str(previous.version) == str(current.version):
            continue  # already reported as a duplicate
        if current.version.precedence >= previous.version.precedence:
            issues.append(
                GuardIssue(
                    current.line,
                    "version-order",
                    f"version {str(current.version)!r} must be older than "
                    f"{str(previous.version)!r} on line {previous.line} "
                    "(releases must be listed newest first)",
                )
            )
    return issues
