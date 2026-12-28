"""Guard Keep-a-Changelog release headings (variant d28a-142).

``check_changelog`` parses the level-two release headings of a
`Keep a Changelog <https://keepachangelog.com/>`_ document::

    ## [Unreleased]
    ## [1.2.0] - 2024-05-01

and reports, in deterministic ``(line, code)`` order:

- ``missing-unreleased``: no ``## [Unreleased]`` heading;
- ``duplicate-unreleased``: more than one Unreleased heading;
- ``unreleased-position``: the Unreleased heading follows a release;
- ``malformed-heading``: a bracketed heading that is not a semantic version,
  or whose date is not a real ``YYYY-MM-DD`` calendar date;
- ``duplicate-version``: a version with the same precedence as an earlier one;
- ``version-order``: a release that is newer than the release above it.

Headings inside fenced code blocks and headings without a bracketed title
(``# Changelog``, ``## About``, ``### Added``) are ignored.  The module is
pure: it uses only the standard library and performs no I/O.
"""

from __future__ import annotations

import datetime
import re
from dataclasses import dataclass, field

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
_HEADING_RE = re.compile(r"^ {0,3}##[ \t]+(?P<title>.*?)[ \t]*$")
_BRACKETED_RE = re.compile(r"^\[(?P<label>[^\]]*)\](?P<rest>.*)$")
_DATE_SUFFIX_RE = re.compile(r"^[ \t]+-[ \t]+(?P<date>\S+)$")
_ISO_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_IDENT = r"(?:0|[1-9]\d*|\d*[A-Za-z-][0-9A-Za-z-]*)"
_SEMVER_RE = re.compile(
    r"^(?P<major>0|[1-9]\d*)\.(?P<minor>0|[1-9]\d*)\.(?P<patch>0|[1-9]\d*)"
    rf"(?:-(?P<prerelease>{_IDENT}(?:\.{_IDENT})*))?"
    r"(?:\+(?P<build>[0-9A-Za-z-]+(?:\.[0-9A-Za-z-]+)*))?$"
)


class ChangelogGuardError(ValueError):
    """Raised when a value cannot be parsed as a semantic version."""


@dataclass(frozen=True)
class SemVer:
    """A SemVer 2.0.0 version; ordering follows SemVer precedence."""

    major: int
    minor: int
    patch: int
    prerelease: tuple[int | str, ...] = ()
    build: tuple[str, ...] = field(default=(), compare=False)

    def precedence_key(self) -> tuple[object, ...]:
        """Return a sort key implementing SemVer precedence (build ignored)."""
        if not self.prerelease:
            release: tuple[object, ...] = (1,)
        else:
            release = (
                0,
                tuple(
                    (0, ident, "") if isinstance(ident, int) else (1, 0, ident)
                    for ident in self.prerelease
                ),
            )
        return (self.major, self.minor, self.patch, release)

    def __str__(self) -> str:
        text = f"{self.major}.{self.minor}.{self.patch}"
        if self.prerelease:
            text += "-" + ".".join(str(ident) for ident in self.prerelease)
        if self.build:
            text += "+" + ".".join(self.build)
        return text


@dataclass(frozen=True)
class ChangelogHeading:
    """A release heading; ``version`` is ``None`` for the Unreleased section."""

    line: int
    version: SemVer | None
    date: datetime.date | None = None

    @property
    def is_unreleased(self) -> bool:
        return self.version is None


@dataclass(frozen=True)
class ChangelogIssue:
    """A single validation problem found on ``line`` (0 for whole-document)."""

    line: int
    code: str
    message: str


@dataclass(frozen=True)
class ChangelogReport:
    """Result of :func:`check_changelog`."""

    headings: tuple[ChangelogHeading, ...]
    issues: tuple[ChangelogIssue, ...]

    @property
    def ok(self) -> bool:
        return not self.issues

    @property
    def has_unreleased(self) -> bool:
        return any(heading.is_unreleased for heading in self.headings)

    @property
    def versions(self) -> tuple[str, ...]:
        """Release versions in document order."""
        return tuple(str(h.version) for h in self.headings if h.version is not None)


def parse_semver(text: str) -> SemVer:
    """Parse ``text`` (optionally prefixed with ``v``) as a semantic version.

    Raises :class:`TypeError` for non-strings and :class:`ChangelogGuardError`
    for strings that are not valid SemVer 2.0.0.
    """
    if not isinstance(text, str):
        raise TypeError(f"version must be a str, got {type(text).__name__}")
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
            int(ident) if ident.isdigit() else ident for ident in prerelease.split(".")
        )
        if prerelease
        else (),
        build=tuple(build.split(".")) if build else (),
    )


def parse_headings(
    markdown: str,
) -> tuple[tuple[ChangelogHeading, ...], tuple[ChangelogIssue, ...]]:
    """Parse release headings from ``markdown``.

    Returns the well-formed headings in document order together with a
    ``malformed-heading`` issue for each bracketed heading that could not be
    parsed.  Raises :class:`TypeError` if ``markdown`` is not a string.
    """
    if not isinstance(markdown, str):
        raise TypeError(f"markdown must be a str, got {type(markdown).__name__}")
    headings: list[ChangelogHeading] = []
    issues: list[ChangelogIssue] = []
    for lineno, title in _heading_titles(markdown.removeprefix(_BOM)):
        bracketed = _BRACKETED_RE.match(title)
        if bracketed is None:
            continue
        label = bracketed.group("label").strip()
        rest = bracketed.group("rest")
        try:
            headings.append(_parse_heading(lineno, label, rest))
        except ChangelogGuardError as error:
            issues.append(
                ChangelogIssue(lineno, "malformed-heading", f"line {lineno}: {error}")
            )
    return tuple(headings), tuple(issues)


def check_changelog(markdown: str) -> ChangelogReport:
    """Validate the release headings of a Keep-a-Changelog ``markdown`` text.

    Raises :class:`TypeError` if ``markdown`` is not a string.
    """
    headings, malformed = parse_headings(markdown)
    issues = list(malformed)
    issues.extend(_unreleased_issues(headings))
    issues.extend(_release_issues(headings))
    issues.sort(key=lambda issue: (issue.line, issue.code))
    return ChangelogReport(headings=headings, issues=tuple(issues))


def _heading_titles(text: str) -> list[tuple[int, str]]:
    """Return ``(line_number, title)`` for level-two headings outside fences."""
    titles: list[tuple[int, str]] = []
    fence = ""
    for lineno, line in enumerate(text.splitlines(), start=1):
        fence_match = _FENCE_RE.match(line)
        if fence:
            if fence_match and fence_match.group(1).startswith(fence):
                fence = ""
            continue
        if fence_match:
            fence = fence_match.group(1)
            continue
        heading = _HEADING_RE.match(line)
        if heading is not None:
            titles.append((lineno, heading.group("title")))
    return titles


def _parse_heading(lineno: int, label: str, rest: str) -> ChangelogHeading:
    if label.lower() == "unreleased":
        if rest.strip():
            raise ChangelogGuardError(
                f"unexpected text after Unreleased heading: {rest.strip()!r}"
            )
        return ChangelogHeading(lineno, None)
    version = parse_semver(label)
    if not rest.strip():
        return ChangelogHeading(lineno, version)
    suffix = _DATE_SUFFIX_RE.match(rest)
    if suffix is None:
        raise ChangelogGuardError(
            f"expected ' - YYYY-MM-DD' after version {str(version)!r}, "
            f"got {rest.strip()!r}"
        )
    raw_date = suffix.group("date")
    try:
        if not _ISO_DATE_RE.match(raw_date):
            raise ValueError
        date = datetime.date.fromisoformat(raw_date)
    except ValueError:
        raise ChangelogGuardError(
            f"invalid date {raw_date!r} for version {str(version)!r} "
            "(expected YYYY-MM-DD)"
        ) from None
    return ChangelogHeading(lineno, version, date)


def _unreleased_issues(
    headings: tuple[ChangelogHeading, ...],
) -> list[ChangelogIssue]:
    unreleased = [h.line for h in headings if h.is_unreleased]
    if not unreleased:
        return [
            ChangelogIssue(
                0,
                "missing-unreleased",
                "missing Unreleased section (expected a '## [Unreleased]' heading)",
            )
        ]
    first = unreleased[0]
    issues = [
        ChangelogIssue(
            line,
            "duplicate-unreleased",
            f"line {line}: duplicate Unreleased section (first on line {first})",
        )
        for line in unreleased[1:]
    ]
    releases = [h.line for h in headings if not h.is_unreleased]
    if releases and releases[0] < first:
        issues.append(
            ChangelogIssue(
                first,
                "unreleased-position",
                f"line {first}: Unreleased section must precede all releases "
                f"(first release on line {releases[0]})",
            )
        )
    return issues


def _release_issues(headings: tuple[ChangelogHeading, ...]) -> list[ChangelogIssue]:
    issues: list[ChangelogIssue] = []
    seen: dict[tuple[object, ...], int] = {}
    previous: ChangelogHeading | None = None
    for heading in headings:
        version = heading.version
        if version is None:
            continue
        key = version.precedence_key()
        if key in seen:
            issues.append(
                ChangelogIssue(
                    heading.line,
                    "duplicate-version",
                    f"line {heading.line}: duplicate version {str(version)!r} "
                    f"(first on line {seen[key]})",
                )
            )
        else:
            seen[key] = heading.line
            if previous is not None and previous.version is not None:
                if key > previous.version.precedence_key():
                    issues.append(
                        ChangelogIssue(
                            heading.line,
                            "version-order",
                            f"line {heading.line}: version {str(version)!r} is newer "
                            f"than {str(previous.version)!r} on line {previous.line} "
                            "(releases must be listed newest first)",
                        )
                    )
        previous = heading
    return issues
