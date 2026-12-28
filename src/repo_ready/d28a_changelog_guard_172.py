"""Guard Keep-a-Changelog release headings (variant d28a-172).

``check_changelog`` parses the level-two headings of a `Keep a Changelog
<https://keepachangelog.com/>`_ document and reports:

- a missing, duplicated or misplaced ``## [Unreleased]`` section;
- release headings whose version is not valid semantic versioning, or whose
  date is not a real ISO ``YYYY-MM-DD`` calendar date;
- versions listed more than once (by semver precedence, so build metadata is
  ignored);
- releases that are not in strictly descending semver order (newest first).

Headings inside fenced code blocks and headings that do not look like
releases (``## About``) are ignored.  The module is pure: it never reads
files or mutates its inputs, and its output is fully deterministic.
"""

from __future__ import annotations

import datetime as _datetime
import re
from dataclasses import dataclass

__all__ = [
    "ChangelogHeading",
    "GuardIssue",
    "GuardReport",
    "SemVer",
    "check_changelog",
    "parse_headings",
]

_BOM = chr(0xFEFF)
_FENCE_RE = re.compile(r"^ {0,3}(`{3,}|~{3,})")
_H2_RE = re.compile(r"^ {0,3}##[ \t]+(?P<title>.*?)[ \t]*$")
_RELEASE_RE = re.compile(
    r"^\[?(?P<label>[^\]\s]+)\]?(?:[ \t]+[-–—][ \t]+(?P<date>\S+))?$"
)
_VERSION_LIKE_RE = re.compile(r"^\[?v?\d")
_SEMVER_RE = re.compile(
    r"^(?P<major>0|[1-9]\d*)\.(?P<minor>0|[1-9]\d*)\.(?P<patch>0|[1-9]\d*)"
    r"(?:-(?P<prerelease>(?:0|[1-9]\d*|\d*[A-Za-z-][0-9A-Za-z-]*)"
    r"(?:\.(?:0|[1-9]\d*|\d*[A-Za-z-][0-9A-Za-z-]*))*))?"
    r"(?:\+(?P<build>[0-9A-Za-z-]+(?:\.[0-9A-Za-z-]+)*))?$",
    re.ASCII,
)
_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


@dataclass(frozen=True)
class SemVer:
    """A parsed semantic version (https://semver.org/)."""

    major: int
    minor: int
    patch: int
    prerelease: tuple[str, ...] = ()
    build: tuple[str, ...] = ()

    @classmethod
    def parse(cls, text: str) -> SemVer:
        """Parse ``MAJOR.MINOR.PATCH[-PRERELEASE][+BUILD]``.

        Raises ``TypeError`` for non-string input and ``ValueError`` when the
        text is not a valid semantic version.
        """
        if not isinstance(text, str):
            raise TypeError(f"version must be a str, got {type(text).__name__}")
        match = _SEMVER_RE.match(text)
        if match is None:
            raise ValueError(f"invalid semantic version: {text!r}")
        prerelease = match.group("prerelease")
        build = match.group("build")
        return cls(
            major=int(match.group("major")),
            minor=int(match.group("minor")),
            patch=int(match.group("patch")),
            prerelease=tuple(prerelease.split(".")) if prerelease else (),
            build=tuple(build.split(".")) if build else (),
        )

    @property
    def precedence(self) -> tuple[object, ...]:
        """Sort key implementing semver precedence (build metadata ignored)."""
        identifiers = tuple(
            (0, int(part), "") if part.isdigit() else (1, 0, part)
            for part in self.prerelease
        )
        # A final release ranks above any pre-release of the same core version.
        return (self.major, self.minor, self.patch, not self.prerelease, identifiers)

    def __str__(self) -> str:
        text = f"{self.major}.{self.minor}.{self.patch}"
        if self.prerelease:
            text += "-" + ".".join(self.prerelease)
        if self.build:
            text += "+" + ".".join(self.build)
        return text


@dataclass(frozen=True)
class ChangelogHeading:
    """A level-two changelog heading that names Unreleased or a release."""

    line: int
    title: str
    version: SemVer | None
    date: str | None

    @property
    def is_unreleased(self) -> bool:
        return self.version is None


@dataclass(frozen=True)
class GuardIssue:
    """A single problem found in the changelog.

    ``line`` is the 1-based line number, or ``None`` for document-level
    issues such as a missing Unreleased section.
    """

    line: int | None
    code: str
    message: str


@dataclass(frozen=True)
class GuardReport:
    """Parsed headings plus the issues found, ordered by line then code."""

    headings: tuple[ChangelogHeading, ...]
    issues: tuple[GuardIssue, ...]

    @property
    def ok(self) -> bool:
        return not self.issues


def _require_text(text: object) -> str:
    if not isinstance(text, str):
        raise TypeError(f"changelog text must be a str, got {type(text).__name__}")
    return text.removeprefix(_BOM)


def _scan(text: str) -> tuple[list[ChangelogHeading], list[GuardIssue]]:
    headings: list[ChangelogHeading] = []
    issues: list[GuardIssue] = []
    fence: str | None = None
    for number, line in enumerate(text.splitlines(), start=1):
        fence_match = _FENCE_RE.match(line)
        if fence_match:
            marker = fence_match.group(1)
            if fence is None:
                fence = marker
            elif marker[0] == fence[0] and len(marker) >= len(fence):
                fence = None
            continue
        if fence is not None:
            continue
        heading_match = _H2_RE.match(line)
        if heading_match is None:
            continue
        title = heading_match.group("title")
        release = _RELEASE_RE.match(title)
        label = release.group("label") if release else ""
        if release and label.lower() == "unreleased":
            if release.group("date") is not None:
                issues.append(
                    GuardIssue(number, "unreleased-dated", "Unreleased section must not carry a date")
                )
            headings.append(ChangelogHeading(number, title, None, None))
            continue
        if not _VERSION_LIKE_RE.match(title):
            continue
        version_text = label.removeprefix("v") if release else ""
        try:
            version = SemVer.parse(version_text)
        except ValueError:
            issues.append(
                GuardIssue(number, "malformed-heading", f"malformed release heading: {title!r}")
            )
            continue
        date = release.group("date")
        if date is not None and not _is_iso_date(date):
            issues.append(
                GuardIssue(number, "invalid-date", f"invalid release date {date!r} for {version}")
            )
        headings.append(ChangelogHeading(number, title, version, date))
    return headings, issues


def _is_iso_date(text: str) -> bool:
    if not _DATE_RE.match(text):
        return False
    try:
        _datetime.date.fromisoformat(text)
    except ValueError:
        return False
    return True


def parse_headings(text: str) -> tuple[ChangelogHeading, ...]:
    """Return the Unreleased and valid release headings in document order."""
    headings, _ = _scan(_require_text(text))
    return tuple(headings)


def check_changelog(text: str, *, require_unreleased: bool = True) -> GuardReport:
    """Validate the release headings of a Keep-a-Changelog document.

    Raises ``TypeError`` when ``text`` is not a ``str`` or
    ``require_unreleased`` is not a ``bool``.
    """
    if not isinstance(require_unreleased, bool):
        raise TypeError(
            f"require_unreleased must be a bool, got {type(require_unreleased).__name__}"
        )
    headings, issues = _scan(_require_text(text))

    unreleased = [heading for heading in headings if heading.is_unreleased]
    if not unreleased and require_unreleased:
        issues.append(GuardIssue(None, "missing-unreleased", "missing ## [Unreleased] section"))
    for duplicate in unreleased[1:]:
        issues.append(
            GuardIssue(
                duplicate.line,
                "duplicate-unreleased",
                f"duplicate Unreleased section (first on line {unreleased[0].line})",
            )
        )

    seen: dict[tuple[object, ...], ChangelogHeading] = {}
    previous: ChangelogHeading | None = None
    for heading in headings:
        if heading.version is None:
            if previous is not None and heading is unreleased[0]:
                issues.append(
                    GuardIssue(
                        heading.line,
                        "unreleased-not-first",
                        "Unreleased section must precede every release",
                    )
                )
            continue
        key = heading.version.precedence
        first = seen.get(key)
        if first is not None:
            issues.append(
                GuardIssue(
                    heading.line,
                    "duplicate-version",
                    f"duplicate version {heading.version} (first on line {first.line})",
                )
            )
            continue
        seen[key] = heading
        if previous is not None and key > previous.version.precedence:
            issues.append(
                GuardIssue(
                    heading.line,
                    "version-order",
                    f"version {heading.version} is newer than {previous.version} "
                    f"on line {previous.line}; releases must be newest first",
                )
            )
        previous = heading

    issues.sort(key=lambda issue: (issue.line or 0, issue.code))
    return GuardReport(headings=tuple(headings), issues=tuple(issues))
