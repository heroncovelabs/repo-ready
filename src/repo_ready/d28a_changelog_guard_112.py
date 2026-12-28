"""Guard Keep-a-Changelog release headings (variant d28a-112).

``check_changelog`` reads the level-two (``##``) headings of a
`Keep a Changelog <https://keepachangelog.com/>`_ document and reports:

- a missing ``## [Unreleased]`` section, or one that does not come first;
- release headings whose label is not a semantic version;
- versions listed more than once (build metadata is ignored, as it is for
  semver precedence);
- releases that are not in strictly descending semver order.

Headings inside fenced code blocks are ignored.  The module is pure: it only
inspects the text it is given and returns immutable dataclasses whose issue
list is sorted by line and code, so output is deterministic.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

__all__ = [
    "ChangelogGuardError",
    "GuardIssue",
    "GuardReport",
    "Heading",
    "Version",
    "check_changelog",
    "parse_headings",
    "parse_version",
]

_BOM = chr(0xFEFF)
_FENCE_RE = re.compile(r"^ {0,3}(`{3,}|~{3,})")
_H2_RE = re.compile(r"^ {0,3}##[ \t]+(?P<title>.*?)[ \t]*$")
_BRACKET_RE = re.compile(r"^\[(?P<label>[^\]]*)\](?:\([^)]*\))?(?P<rest>.*)$")
_IDENT = r"(?:0|[1-9]\d*|\d*[A-Za-z-][0-9A-Za-z-]*)"
_SEMVER_RE = re.compile(
    r"^(?P<major>0|[1-9]\d*)\.(?P<minor>0|[1-9]\d*)\.(?P<patch>0|[1-9]\d*)"
    rf"(?:-(?P<prerelease>{_IDENT}(?:\.{_IDENT})*))?"
    r"(?:\+(?P<build>[0-9A-Za-z-]+(?:\.[0-9A-Za-z-]+)*))?$"
)


class ChangelogGuardError(ValueError):
    """Raised when an argument is not valid input for this module."""


@dataclass(frozen=True)
class Version:
    """A parsed semantic version."""

    major: int
    minor: int
    patch: int
    prerelease: tuple[int | str, ...] = ()
    build: str = ""

    @property
    def precedence(self) -> tuple:
        """Sort key implementing semver 2.0.0 precedence (build ignored)."""
        identifiers = tuple(
            (0, item, "") if isinstance(item, int) else (1, 0, item) for item in self.prerelease
        )
        return (self.major, self.minor, self.patch, not self.prerelease, identifiers)

    def __str__(self) -> str:
        text = f"{self.major}.{self.minor}.{self.patch}"
        if self.prerelease:
            text += "-" + ".".join(str(item) for item in self.prerelease)
        if self.build:
            text += "+" + self.build
        return text


@dataclass(frozen=True)
class Heading:
    """A level-two changelog heading.

    ``version`` is ``None`` for the Unreleased section and for headings whose
    label is not a valid semantic version.
    """

    line: int
    label: str
    version: Version | None

    @property
    def is_unreleased(self) -> bool:
        return self.label.lower() == "unreleased"


@dataclass(frozen=True)
class GuardIssue:
    """A single problem found in the changelog. ``line`` is 1-based; 0 means the whole document."""

    line: int
    code: str
    message: str


@dataclass(frozen=True)
class GuardReport:
    """The parsed headings and the issues found, sorted by ``(line, code)``."""

    headings: tuple[Heading, ...]
    issues: tuple[GuardIssue, ...]

    @property
    def ok(self) -> bool:
        return not self.issues


def parse_version(text: str) -> Version:
    """Parse a strict ``MAJOR.MINOR.PATCH[-pre][+build]`` semantic version."""
    if not isinstance(text, str):
        raise ChangelogGuardError(f"version must be a string, got {type(text).__name__}")
    match = _SEMVER_RE.match(text)
    if match is None:
        raise ChangelogGuardError(f"invalid semantic version: {text!r}")
    prerelease = match["prerelease"]
    return Version(
        major=int(match["major"]),
        minor=int(match["minor"]),
        patch=int(match["patch"]),
        prerelease=tuple(
            int(item) if item.isdigit() else item for item in prerelease.split(".")
        )
        if prerelease
        else (),
        build=match["build"] or "",
    )


def _heading_label(title: str) -> str:
    bracketed = _BRACKET_RE.match(title)
    if bracketed is not None:
        return bracketed["label"].strip()
    return title.split(maxsplit=1)[0] if title else ""


def parse_headings(text: str) -> tuple[Heading, ...]:
    """Return the level-two headings of ``text`` in document order."""
    if not isinstance(text, str):
        raise ChangelogGuardError(f"changelog text must be a string, got {type(text).__name__}")
    headings: list[Heading] = []
    fence: str | None = None
    for number, line in enumerate(text.removeprefix(_BOM).splitlines(), start=1):
        fence_match = _FENCE_RE.match(line)
        if fence_match is not None:
            marker = fence_match.group(1)
            if fence is None:
                fence = marker
            elif marker[0] == fence[0] and len(marker) >= len(fence):
                fence = None
            continue
        if fence is not None:
            continue
        heading = _H2_RE.match(line)
        if heading is None:
            continue
        label = _heading_label(heading["title"])
        try:
            version: Version | None = parse_version(label)
        except ChangelogGuardError:
            version = None
        headings.append(Heading(line=number, label=label, version=version))
    return tuple(headings)


def check_changelog(text: str, *, require_unreleased: bool = True) -> GuardReport:
    """Validate the release headings of a Keep-a-Changelog document."""
    if not isinstance(require_unreleased, bool):
        raise ChangelogGuardError(
            f"require_unreleased must be a bool, got {type(require_unreleased).__name__}"
        )
    headings = parse_headings(text)
    issues: list[GuardIssue] = []

    unreleased = [heading for heading in headings if heading.is_unreleased]
    if not unreleased:
        if require_unreleased:
            issues.append(GuardIssue(0, "missing-unreleased", "no '## [Unreleased]' section found"))
    else:
        if headings[0] is not unreleased[0]:
            issues.append(
                GuardIssue(
                    unreleased[0].line,
                    "unreleased-not-first",
                    f"Unreleased section at line {unreleased[0].line} must precede every release",
                )
            )
        for extra in unreleased[1:]:
            issues.append(
                GuardIssue(
                    extra.line,
                    "duplicate-unreleased",
                    f"Unreleased section repeated at line {extra.line} "
                    f"(first at line {unreleased[0].line})",
                )
            )

    seen: dict[tuple, Heading] = {}
    previous: Heading | None = None
    for heading in headings:
        if heading.is_unreleased:
            continue
        if heading.version is None:
            issues.append(
                GuardIssue(
                    heading.line,
                    "malformed-version",
                    f"heading at line {heading.line} has no valid semantic version: {heading.label!r}",
                )
            )
            continue
        key = heading.version.precedence
        if key in seen:
            issues.append(
                GuardIssue(
                    heading.line,
                    "duplicate-version",
                    f"version {heading.version} at line {heading.line} duplicates "
                    f"{seen[key].version} at line {seen[key].line}",
                )
            )
            continue
        seen[key] = heading
        if previous is not None and key > previous.version.precedence:
            issues.append(
                GuardIssue(
                    heading.line,
                    "version-order",
                    f"version {heading.version} at line {heading.line} must be lower than "
                    f"{previous.version} at line {previous.line}",
                )
            )
        previous = heading

    issues.sort(key=lambda issue: (issue.line, issue.code))
    return GuardReport(headings=headings, issues=tuple(issues))
