"""Guard Keep-a-Changelog release headings (variant d28a-182).

``parse_headings`` extracts the level-two release headings of a
`Keep a Changelog <https://keepachangelog.com/>`_ document::

    ## [Unreleased]
    ## [1.2.0] - 2024-03-01
    ## 1.1.0

``check_changelog`` then validates that:

- an ``Unreleased`` section exists, appears once, and precedes every release;
- every release heading carries a valid semantic version and, when present,
  a real ISO ``YYYY-MM-DD`` date;
- releases are listed newest first (strictly descending semver precedence);
- no version is listed twice.

Headings inside fenced code blocks and level-two headings that do not look
like releases (``## About``) are ignored.  Everything is pure: no I/O, no
global state, and issues are always sorted by ``(line, code)``.
"""

from __future__ import annotations

import datetime as _datetime
import re
from dataclasses import dataclass

__all__ = [
    "ChangelogGuardError",
    "ChangelogHeading",
    "ChangelogIssue",
    "ChangelogReport",
    "SemVer",
    "check_changelog",
    "parse_headings",
    "parse_semver",
]

_BOM = chr(0xFEFF)
_FENCE_RE = re.compile(r"^ {0,3}(`{3,}|~{3,})")
_H2_RE = re.compile(r"^ {0,3}##[ \t]+(?P<title>.*?)(?:[ \t]+#+)?[ \t]*$")
_RELEASE_RE = re.compile(
    r"^(?:\[(?P<bracketed>[^\]]*)\]|(?P<bare>[^\s\[\]]+))"
    r"(?:[ \t]+[-–—][ \t]+(?P<date>\S+))?$"
)
_RELEASE_LIKE_RE = re.compile(r"^\[?[ \t]*(?:v?\d|unreleased)", re.IGNORECASE)
_SEMVER_RE = re.compile(
    r"^(?P<major>0|[1-9]\d*)\.(?P<minor>0|[1-9]\d*)\.(?P<patch>0|[1-9]\d*)"
    r"(?:-(?P<prerelease>(?:0|[1-9]\d*|\d*[A-Za-z-][0-9A-Za-z-]*)"
    r"(?:\.(?:0|[1-9]\d*|\d*[A-Za-z-][0-9A-Za-z-]*))*))?"
    r"(?:\+(?P<build>[0-9A-Za-z-]+(?:\.[0-9A-Za-z-]+)*))?$"
)
_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


class ChangelogGuardError(ValueError):
    """Raised when an argument is not of the expected type or form."""


@dataclass(frozen=True)
class SemVer:
    """A parsed semantic version (https://semver.org/)."""

    major: int
    minor: int
    patch: int
    prerelease: tuple[int | str, ...] = ()
    build: tuple[str, ...] = ()

    @property
    def precedence_key(self) -> tuple[object, ...]:
        """Sort key implementing semver precedence; build metadata is ignored.

        A final release outranks any of its pre-releases, numeric identifiers
        rank below alphanumeric ones, and a shorter identifier list ranks
        below a longer one sharing the same prefix.
        """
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
    """A release-like level-two heading found in the changelog."""

    line: int
    title: str
    unreleased: bool
    version: SemVer | None
    date: str | None


@dataclass(frozen=True)
class ChangelogIssue:
    """A single validation finding; ``line`` is 0 for document-level issues."""

    line: int
    code: str
    message: str

    def __str__(self) -> str:
        return f"line {self.line}: {self.code}: {self.message}"


@dataclass(frozen=True)
class ChangelogReport:
    """The headings found and the issues detected, in deterministic order."""

    headings: tuple[ChangelogHeading, ...]
    issues: tuple[ChangelogIssue, ...]

    @property
    def ok(self) -> bool:
        return not self.issues


def parse_semver(text: str) -> SemVer:
    """Parse ``MAJOR.MINOR.PATCH[-PRERELEASE][+BUILD]``; a leading ``v`` is allowed."""
    if not isinstance(text, str):
        raise ChangelogGuardError(f"version must be a str, got {type(text).__name__}")
    candidate = text.strip()
    if candidate[:1] in ("v", "V"):
        candidate = candidate[1:]
    match = _SEMVER_RE.match(candidate)
    if match is None:
        raise ChangelogGuardError(f"invalid semantic version: {text!r}")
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


def _require_text(text: object) -> str:
    if not isinstance(text, str):
        raise ChangelogGuardError(
            f"changelog text must be a str, got {type(text).__name__}"
        )
    return text.removeprefix(_BOM)


def _release_titles(text: str) -> list[tuple[int, str]]:
    """Return ``(line, title)`` for release-like H2 headings outside fences."""
    titles: list[tuple[int, str]] = []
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
        heading = _H2_RE.match(line)
        if heading and _RELEASE_LIKE_RE.match(heading.group("title")):
            titles.append((number, heading.group("title")))
    return titles


def _parse_title(line: int, title: str) -> ChangelogHeading | ChangelogIssue:
    match = _RELEASE_RE.match(title)
    if match is None:
        return ChangelogIssue(line, "malformed-heading", f"cannot parse heading {title!r}")
    label = (match.group("bracketed") or match.group("bare") or "").strip()
    date = match.group("date")
    if label.lower() == "unreleased":
        if date is not None:
            return ChangelogIssue(
                line, "malformed-heading", "the Unreleased heading must not carry a date"
            )
        return ChangelogHeading(line, title, True, None, None)
    try:
        version = parse_semver(label)
    except ChangelogGuardError as exc:
        return ChangelogIssue(line, "invalid-version", str(exc))
    if date is not None:
        try:
            if not _DATE_RE.match(date):
                raise ValueError
            _datetime.date.fromisoformat(date)
        except ValueError:
            return ChangelogIssue(
                line, "invalid-date", f"invalid ISO date {date!r} for version {version}"
            )
    return ChangelogHeading(line, title, False, version, date)


def _parse(text: str) -> tuple[list[ChangelogHeading], list[ChangelogIssue]]:
    headings: list[ChangelogHeading] = []
    issues: list[ChangelogIssue] = []
    for line, title in _release_titles(text):
        parsed = _parse_title(line, title)
        if isinstance(parsed, ChangelogIssue):
            issues.append(parsed)
        else:
            headings.append(parsed)
    return headings, issues


def parse_headings(text: str) -> tuple[ChangelogHeading, ...]:
    """Return the well-formed release headings of ``text`` in document order.

    Malformed release-like headings are skipped; use :func:`check_changelog`
    to have them reported.
    """
    headings, _ = _parse(_require_text(text))
    return tuple(headings)


def check_changelog(text: str, *, require_unreleased: bool = True) -> ChangelogReport:
    """Validate the release headings of a Keep-a-Changelog document."""
    source = _require_text(text)
    if not isinstance(require_unreleased, bool):
        raise ChangelogGuardError(
            f"require_unreleased must be a bool, got {type(require_unreleased).__name__}"
        )
    headings, issues = _parse(source)

    unreleased = [heading for heading in headings if heading.unreleased]
    if not unreleased and require_unreleased:
        issues.append(
            ChangelogIssue(0, "missing-unreleased", "no '## [Unreleased]' section found")
        )
    for extra in unreleased[1:]:
        issues.append(
            ChangelogIssue(
                extra.line,
                "duplicate-unreleased",
                f"Unreleased section already declared on line {unreleased[0].line}",
            )
        )

    seen: dict[tuple[object, ...], ChangelogHeading] = {}
    previous: ChangelogHeading | None = None
    for heading in headings:
        if heading.unreleased:
            if previous is not None and heading is unreleased[0]:
                issues.append(
                    ChangelogIssue(
                        heading.line,
                        "unreleased-not-first",
                        "Unreleased section must precede every release",
                    )
                )
            continue
        assert heading.version is not None
        key = heading.version.precedence_key
        if key in seen:
            issues.append(
                ChangelogIssue(
                    heading.line,
                    "duplicate-version",
                    f"version {heading.version} already listed on line {seen[key].line}",
                )
            )
            continue
        seen[key] = heading
        if previous is not None:
            assert previous.version is not None
            if key >= previous.version.precedence_key:
                issues.append(
                    ChangelogIssue(
                        heading.line,
                        "out-of-order",
                        f"version {heading.version} must be lower than "
                        f"{previous.version} on line {previous.line}",
                    )
                )
        previous = heading

    issues.sort(key=lambda issue: (issue.line, issue.code))
    return ChangelogReport(headings=tuple(headings), issues=tuple(issues))
