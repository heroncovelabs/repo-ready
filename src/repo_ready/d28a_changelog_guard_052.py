"""Guard Keep-a-Changelog release headings (variant d28a-052).

``check_changelog`` parses the level-two (``## ...``) headings of a
`Keep a Changelog <https://keepachangelog.com/>`_ document and reports:

- a missing ``## [Unreleased]`` section, an Unreleased section that is not
  the first section, or more than one Unreleased section;
- release headings that are malformed (no strict ``MAJOR.MINOR.PATCH``
  semantic version, or a date that is not a real ISO ``YYYY-MM-DD`` day);
- versions listed more than once (equal semver precedence);
- releases that are not in strictly descending semver precedence.

Every level-two heading is treated as a section, so any heading that is
neither Unreleased nor a release is reported as malformed.  Headings inside
fenced code blocks are ignored.  Everything is pure: no I/O, no global
state, and issues are always sorted by ``(line, code)`` so output is
deterministic.
"""

from __future__ import annotations

import datetime as _datetime
import re
from dataclasses import dataclass

__all__ = [
    "ChangelogHeading",
    "GuardIssue",
    "GuardReport",
    "Version",
    "check_changelog",
    "parse_headings",
    "parse_version",
]

_BOM = chr(0xFEFF)
_UNRELEASED = "unreleased"
_FENCE_RE = re.compile(r" {0,3}(`{3,}|~{3,})")
_SECTION_RE = re.compile(r" {0,3}##[ \t]+(?P<title>.*?)[ \t]*")
_BRACKETED_RE = re.compile(r"\[(?P<label>[^\]]*)\](?P<rest>.*)")
_DATE_SUFFIX_RE = re.compile(r"[ \t]+-[ \t]+(?P<date>\S+)")
_ISO_DATE_RE = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}")
_IDENTIFIER_RE = re.compile(r"[0-9A-Za-z-]+")
_SEMVER_RE = re.compile(
    r"(?P<major>0|[1-9][0-9]*)\.(?P<minor>0|[1-9][0-9]*)\.(?P<patch>0|[1-9][0-9]*)"
    r"(?:-(?P<prerelease>[0-9A-Za-z.-]+))?"
    r"(?:\+(?P<build>[0-9A-Za-z.-]+))?"
)


@dataclass(frozen=True)
class Version:
    """A semantic version; build metadata is kept but ignored for precedence."""

    major: int
    minor: int
    patch: int
    prerelease: tuple[int | str, ...] = ()
    build: tuple[str, ...] = ()

    @property
    def precedence(self) -> tuple[object, ...]:
        """Sort key implementing SemVer 2.0.0 precedence rules."""
        if not self.prerelease:
            release_key: tuple[object, ...] = (1,)
        else:
            # Numeric identifiers sort numerically and below alphanumeric ones.
            release_key = (
                0,
                tuple(
                    (0, part, "") if isinstance(part, int) else (1, 0, part)
                    for part in self.prerelease
                ),
            )
        return (self.major, self.minor, self.patch, release_key)

    def __str__(self) -> str:
        text = f"{self.major}.{self.minor}.{self.patch}"
        if self.prerelease:
            text += "-" + ".".join(str(part) for part in self.prerelease)
        if self.build:
            text += "+" + ".".join(self.build)
        return text


@dataclass(frozen=True)
class ChangelogHeading:
    """A level-two heading: Unreleased, a valid release, or malformed."""

    line: int
    title: str
    is_unreleased: bool = False
    version: Version | None = None
    date: _datetime.date | None = None
    error: str | None = None


@dataclass(frozen=True)
class GuardIssue:
    """A single problem found in the changelog (``line`` 0 = whole document)."""

    line: int
    code: str
    message: str


@dataclass(frozen=True)
class GuardReport:
    """Parsed headings plus every issue, sorted by ``(line, code)``."""

    headings: tuple[ChangelogHeading, ...]
    issues: tuple[GuardIssue, ...]

    @property
    def ok(self) -> bool:
        return not self.issues


def _split_identifiers(text: str, kind: str, version: str) -> list[str]:
    parts = text.split(".")
    for part in parts:
        if not _IDENTIFIER_RE.fullmatch(part):
            raise ValueError(f"invalid {kind} identifier {part!r} in version {version!r}")
    return parts


def parse_version(text: str) -> Version:
    """Parse a strict SemVer string such as ``1.2.3-rc.1+build.5``.

    Raises ``TypeError`` for non-strings and ``ValueError`` for anything that
    is not a valid semantic version (no ``v`` prefix, no leading zeros).
    """
    if not isinstance(text, str):
        raise TypeError(f"version must be a str, got {type(text).__name__}")
    match = _SEMVER_RE.fullmatch(text)
    if match is None:
        raise ValueError(f"invalid semantic version {text!r}")
    prerelease: list[int | str] = []
    if match["prerelease"] is not None:
        for part in _split_identifiers(match["prerelease"], "pre-release", text):
            if not part.isdigit():
                prerelease.append(part)
            elif len(part) > 1 and part.startswith("0"):
                raise ValueError(
                    f"numeric pre-release identifier {part!r} has a leading zero "
                    f"in version {text!r}"
                )
            else:
                prerelease.append(int(part))
    build: list[str] = []
    if match["build"] is not None:
        build = _split_identifiers(match["build"], "build", text)
    return Version(
        major=int(match["major"]),
        minor=int(match["minor"]),
        patch=int(match["patch"]),
        prerelease=tuple(prerelease),
        build=tuple(build),
    )


def _parse_date(text: str) -> _datetime.date | None:
    if not _ISO_DATE_RE.fullmatch(text):
        return None
    try:
        return _datetime.date.fromisoformat(text)
    except ValueError:
        return None


def _parse_heading(line: int, title: str) -> ChangelogHeading:
    bracketed = _BRACKETED_RE.fullmatch(title)
    if bracketed is not None:
        label, rest = bracketed["label"].strip(), bracketed["rest"]
    else:
        label, _, rest = title.partition(" ")
        rest = " " + rest if rest else ""

    if label.lower() == _UNRELEASED:
        if rest.strip():
            return ChangelogHeading(
                line, title, error=f"unexpected text after Unreleased: {rest.strip()!r}"
            )
        return ChangelogHeading(line, title, is_unreleased=True)

    try:
        version = parse_version(label)
    except ValueError as exc:
        return ChangelogHeading(line, title, error=str(exc))

    if not rest:
        return ChangelogHeading(line, title, version=version)
    suffix = _DATE_SUFFIX_RE.fullmatch(rest)
    if suffix is None:
        return ChangelogHeading(
            line,
            title,
            version=version,
            error=f"expected ' - YYYY-MM-DD' after version, got {rest.strip()!r}",
        )
    date = _parse_date(suffix["date"])
    if date is None:
        return ChangelogHeading(
            line, title, version=version, error=f"invalid release date {suffix['date']!r}"
        )
    return ChangelogHeading(line, title, version=version, date=date)


def parse_headings(text: str) -> tuple[ChangelogHeading, ...]:
    """Return every level-two heading outside fenced code, in document order."""
    if not isinstance(text, str):
        raise TypeError(f"changelog text must be a str, got {type(text).__name__}")
    headings: list[ChangelogHeading] = []
    fence: str | None = None
    for number, raw in enumerate(text.removeprefix(_BOM).splitlines(), start=1):
        fence_match = _FENCE_RE.match(raw)
        if fence_match is not None:
            marker = fence_match.group(1)
            if fence is None:
                fence = marker
            elif marker[0] == fence[0] and len(marker) >= len(fence):
                fence = None
            continue
        if fence is not None:
            continue
        section = _SECTION_RE.fullmatch(raw)
        if section is not None:
            headings.append(_parse_heading(number, section["title"]))
    return tuple(headings)


def _unreleased_issues(
    headings: tuple[ChangelogHeading, ...], require_unreleased: bool
) -> list[GuardIssue]:
    unreleased = [heading for heading in headings if heading.is_unreleased]
    if not unreleased:
        if require_unreleased:
            return [GuardIssue(0, "missing-unreleased", "no '## [Unreleased]' section found")]
        return []
    first = unreleased[0]
    issues: list[GuardIssue] = []
    if headings[0] is not first:
        issues.append(
            GuardIssue(
                first.line,
                "unreleased-not-first",
                "'## [Unreleased]' must be the first section",
            )
        )
    for extra in unreleased[1:]:
        issues.append(
            GuardIssue(
                extra.line,
                "duplicate-unreleased",
                f"duplicate Unreleased section (first on line {first.line})",
            )
        )
    return issues


def _release_issues(headings: tuple[ChangelogHeading, ...]) -> list[GuardIssue]:
    issues: list[GuardIssue] = []
    seen: dict[tuple[object, ...], int] = {}
    previous: tuple[Version, int] | None = None
    for heading in headings:
        if heading.error is not None:
            issues.append(GuardIssue(heading.line, "malformed-heading", heading.error))
        version = heading.version
        if version is None:
            continue
        key = version.precedence
        if key in seen:
            issues.append(
                GuardIssue(
                    heading.line,
                    "duplicate-version",
                    f"version {version} duplicates the release on line {seen[key]}",
                )
            )
            continue
        seen[key] = heading.line
        if previous is not None and key > previous[0].precedence:
            issues.append(
                GuardIssue(
                    heading.line,
                    "version-order",
                    f"version {version} must be lower than {previous[0]} "
                    f"(line {previous[1]}); releases must be listed newest first",
                )
            )
        previous = (version, heading.line)
    return issues


def check_changelog(text: str, *, require_unreleased: bool = True) -> GuardReport:
    """Validate Unreleased presence, semver ordering and duplicate versions."""
    if not isinstance(require_unreleased, bool):
        raise TypeError(
            f"require_unreleased must be a bool, got {type(require_unreleased).__name__}"
        )
    headings = parse_headings(text)
    issues = _unreleased_issues(headings, require_unreleased) + _release_issues(headings)
    issues.sort(key=lambda issue: (issue.line, issue.code))
    return GuardReport(headings=headings, issues=tuple(issues))
