"""Guard Keep-a-Changelog release headings (variant d28a-062).

``check_changelog`` parses the level-two (``##``) headings of a
`Keep a Changelog <https://keepachangelog.com/>`_ document and reports:

- a missing, duplicated or misplaced ``## [Unreleased]`` section;
- release headings whose version is not valid SemVer 2.0.0 or whose date is
  not a real ``YYYY-MM-DD`` calendar date;
- versions listed more than once (equal SemVer precedence);
- releases that are not in descending SemVer order (newest first).

Headings inside fenced code blocks and level-two headings that do not look
like releases (``## About``) are ignored.  The module is pure: it reads only
its arguments and returns frozen dataclasses with deterministically ordered
contents.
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
_UNRELEASED_RE = re.compile(r"^\[?[ \t]*unreleased[ \t]*\]?$", re.IGNORECASE)
_RELEASE_LIKE_RE = re.compile(r"^(?:\[|[vV]?\d)")
_RELEASE_RE = re.compile(
    r"^(?:\[(?P<bracketed>[^\]]*)\]|(?P<bare>\S+))"
    r"(?:[ \t]+[-–—][ \t]+(?P<date>\S+))?$"
)
_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_IDENT = r"(?:0|[1-9]\d*|\d*[A-Za-z-][0-9A-Za-z-]*)"
_SEMVER_RE = re.compile(
    r"^(?P<major>0|[1-9]\d*)\.(?P<minor>0|[1-9]\d*)\.(?P<patch>0|[1-9]\d*)"
    rf"(?:-(?P<prerelease>{_IDENT}(?:\.{_IDENT})*))?"
    r"(?:\+(?P<build>[0-9A-Za-z-]+(?:\.[0-9A-Za-z-]+)*))?$"
)


class ChangelogGuardError(ValueError):
    """Raised when an argument is a string but not acceptable input."""


@dataclass(frozen=True)
class SemVer:
    """A parsed SemVer 2.0.0 version."""

    major: int
    minor: int
    patch: int
    prerelease: tuple[str, ...] = ()
    build: tuple[str, ...] = ()

    def precedence_key(self) -> tuple[object, ...]:
        """Return a key whose ordering matches SemVer precedence.

        Build metadata is ignored; a final release outranks its pre-releases;
        numeric identifiers rank below alphanumeric ones.
        """
        identifiers = tuple(
            (0, int(part), "") if part.isdigit() else (1, 0, part)
            for part in self.prerelease
        )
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
    """A level-two heading recognised as Unreleased or a release.

    ``version`` and ``date`` are ``None`` for the Unreleased section and for
    malformed release headings; ``date`` is also ``None`` when omitted.
    """

    line: int
    title: str
    unreleased: bool
    version: SemVer | None = None
    date: str | None = None


@dataclass(frozen=True)
class ChangelogIssue:
    """One problem found in a changelog; ``line`` 0 means the whole document."""

    line: int
    code: str
    message: str


@dataclass(frozen=True)
class ChangelogReport:
    """Result of :func:`check_changelog`; issues are sorted by line then code."""

    headings: tuple[ChangelogHeading, ...]
    issues: tuple[ChangelogIssue, ...]

    @property
    def ok(self) -> bool:
        return not self.issues

    @property
    def versions(self) -> tuple[str, ...]:
        """Valid release versions in document order."""
        return tuple(str(h.version) for h in self.headings if h.version is not None)


def parse_semver(text: str) -> SemVer:
    """Parse ``text`` (optionally prefixed with ``v``) as a SemVer version.

    Raises :class:`TypeError` for non-strings and :class:`ChangelogGuardError`
    when ``text`` is not a valid SemVer 2.0.0 version.
    """
    if not isinstance(text, str):
        raise TypeError(f"version must be a str, not {type(text).__name__}")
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
        prerelease=tuple(prerelease.split(".")) if prerelease else (),
        build=tuple(build.split(".")) if build else (),
    )


def parse_headings(markdown: str) -> tuple[ChangelogHeading, ...]:
    """Return the Unreleased and release headings of ``markdown`` in order.

    Raises :class:`TypeError` if ``markdown`` is not a string.
    """
    return tuple(heading for heading, _ in _scan(markdown))


def check_changelog(markdown: str, *, require_unreleased: bool = True) -> ChangelogReport:
    """Validate the release headings of ``markdown``.

    With ``require_unreleased=False`` a missing Unreleased section is not an
    issue, though a duplicated or misplaced one still is.

    Raises :class:`TypeError` for arguments of the wrong type.
    """
    if not isinstance(require_unreleased, bool):
        raise TypeError(
            f"require_unreleased must be a bool, not {type(require_unreleased).__name__}"
        )
    scanned = _scan(markdown)
    headings = tuple(heading for heading, _ in scanned)
    issues = [
        ChangelogIssue(heading.line, "malformed-heading", problem)
        for heading, problem in scanned
        if problem is not None
    ]
    issues.extend(_unreleased_issues(headings, require_unreleased))
    issues.extend(_release_issues(headings))
    issues.sort(key=lambda issue: (issue.line, issue.code))
    return ChangelogReport(headings=headings, issues=tuple(issues))


def _scan(markdown: str) -> list[tuple[ChangelogHeading, str | None]]:
    """Return ``(heading, problem)`` pairs; ``problem`` explains a malformed one."""
    if not isinstance(markdown, str):
        raise TypeError(f"markdown must be a str, not {type(markdown).__name__}")
    found: list[tuple[ChangelogHeading, str | None]] = []
    fence = ""
    for lineno, line in enumerate(markdown.removeprefix(_BOM).splitlines(), 1):
        opener = _FENCE_RE.match(line)
        if fence:
            if opener and opener.group(1).startswith(fence) and line.strip() == opener.group(1):
                fence = ""
            continue
        if opener:
            fence = opener.group(1)
            continue
        match = _H2_RE.match(line)
        if match is None:
            continue
        title = match.group("title").strip()
        if _UNRELEASED_RE.match(title):
            found.append((ChangelogHeading(lineno, title, unreleased=True), None))
        elif _RELEASE_LIKE_RE.match(title):
            found.append(_parse_release(lineno, title))
    return found


def _parse_release(lineno: int, title: str) -> tuple[ChangelogHeading, str | None]:
    malformed = ChangelogHeading(lineno, title, unreleased=False)
    match = _RELEASE_RE.match(title)
    if match is None:
        return malformed, (
            f"line {lineno}: malformed release heading {title!r} "
            "(expected '## [X.Y.Z] - YYYY-MM-DD')"
        )
    raw_version = match.group("bracketed") if match.group("bare") is None else match.group("bare")
    try:
        version = parse_semver(raw_version)
    except ChangelogGuardError:
        return malformed, f"line {lineno}: invalid semantic version {raw_version.strip()!r}"
    date = match.group("date")
    if date is not None and not _is_iso_date(date):
        return malformed, f"line {lineno}: invalid date {date!r} (expected YYYY-MM-DD)"
    return ChangelogHeading(lineno, title, unreleased=False, version=version, date=date), None


def _is_iso_date(text: str) -> bool:
    if _DATE_RE.match(text) is None:
        return False
    try:
        _datetime.date.fromisoformat(text)
    except ValueError:
        return False
    return True


def _unreleased_issues(
    headings: tuple[ChangelogHeading, ...], required: bool
) -> list[ChangelogIssue]:
    unreleased = [h.line for h in headings if h.unreleased]
    if not unreleased:
        if not required:
            return []
        return [
            ChangelogIssue(
                0,
                "missing-unreleased",
                "missing Unreleased section (expected a '## [Unreleased]' heading)",
            )
        ]
    issues = [
        ChangelogIssue(
            line,
            "duplicate-unreleased",
            f"line {line}: duplicate Unreleased section (first on line {unreleased[0]})",
        )
        for line in unreleased[1:]
    ]
    releases = [h.line for h in headings if not h.unreleased]
    if releases and releases[0] < unreleased[0]:
        issues.append(
            ChangelogIssue(
                unreleased[0],
                "unreleased-not-first",
                f"line {unreleased[0]}: Unreleased section must precede all releases "
                f"(first release on line {releases[0]})",
            )
        )
    return issues


def _release_issues(headings: tuple[ChangelogHeading, ...]) -> list[ChangelogIssue]:
    issues: list[ChangelogIssue] = []
    first_seen: dict[tuple[object, ...], ChangelogHeading] = {}
    previous: tuple[ChangelogHeading, tuple[object, ...]] | None = None
    for heading in headings:
        if heading.version is None:
            continue
        key = heading.version.precedence_key()
        original = first_seen.setdefault(key, heading)
        if original is not heading:
            issues.append(
                ChangelogIssue(
                    heading.line,
                    "duplicate-version",
                    f"line {heading.line}: duplicate version '{heading.version}' "
                    f"(first on line {original.line})",
                )
            )
        elif previous is not None and key > previous[1]:
            older = previous[0]
            issues.append(
                ChangelogIssue(
                    heading.line,
                    "version-order",
                    f"line {heading.line}: version '{heading.version}' is newer than "
                    f"'{older.version}' on line {older.line} "
                    "(releases must be listed newest first)",
                )
            )
        previous = (heading, key)
    return issues
