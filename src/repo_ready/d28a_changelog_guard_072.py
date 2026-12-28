"""Stdlib-only guard for Keep-a-Changelog release headings (variant d28a-072).

The module reads level-2 Markdown headings of the form ``## [1.2.3] - 2024-01-01``
or ``## [Unreleased]`` and checks three things:

- an ``Unreleased`` section exists and comes first (optional, on by default);
- every release heading carries a valid semantic version and the versions are
  in strictly descending semantic-version precedence (newest first);
- no version (or ``Unreleased``) appears twice.

Headings inside fenced code blocks are ignored.  Malformed release headings are
reported as issues rather than raised, so one bad line does not hide the rest
of the report.  Only programming errors (wrong argument types, invalid version
strings passed to :func:`parse_semver`) raise exceptions.

Everything is pure: no I/O, no global state, deterministic output ordering.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

__all__ = [
    "ChangelogGuardError",
    "ChangelogHeading",
    "ChangelogIssue",
    "GuardReport",
    "SemVer",
    "check_changelog",
    "parse_headings",
    "parse_semver",
]

UNRELEASED = "Unreleased"

ISSUE_MISSING_UNRELEASED = "missing-unreleased"
ISSUE_UNRELEASED_NOT_FIRST = "unreleased-not-first"
ISSUE_INVALID_VERSION = "invalid-version"
ISSUE_DUPLICATE_VERSION = "duplicate-version"
ISSUE_OUT_OF_ORDER = "out-of-order"

_ISSUE_CODES = (
    ISSUE_MISSING_UNRELEASED,
    ISSUE_UNRELEASED_NOT_FIRST,
    ISSUE_INVALID_VERSION,
    ISSUE_DUPLICATE_VERSION,
    ISSUE_OUT_OF_ORDER,
)

_FENCE_RE = re.compile(r"^ {0,3}(`{3,}|~{3,})")
_H2_RE = re.compile(r"^ {0,3}##[ \t]+(?P<title>.*?)(?:[ \t]+#+)?[ \t]*$")
_BRACKETED_RE = re.compile(r"^\[(?P<name>[^\[\]]*)\]")
_BARE_RE = re.compile(r"^(?P<name>\S+)")
_SEMVER_RE = re.compile(
    r"^(?P<major>0|[1-9]\d*)\.(?P<minor>0|[1-9]\d*)\.(?P<patch>0|[1-9]\d*)"
    r"(?:-(?P<prerelease>(?:0|[1-9]\d*|\d*[A-Za-z-][0-9A-Za-z-]*)"
    r"(?:\.(?:0|[1-9]\d*|\d*[A-Za-z-][0-9A-Za-z-]*))*))?"
    r"(?:\+(?P<build>[0-9A-Za-z-]+(?:\.[0-9A-Za-z-]+)*))?$"
)


class ChangelogGuardError(ValueError):
    """Raised for invalid arguments such as a malformed version string."""


@dataclass(frozen=True)
class SemVer:
    """A parsed semantic version.

    ``prerelease`` is a tuple of identifiers (ints for numeric identifiers,
    strings otherwise); it is empty for a final release.  ``build`` metadata is
    kept for display but ignored for precedence, as the semver spec requires.
    """

    major: int
    minor: int
    patch: int
    prerelease: tuple[int | str, ...] = ()
    build: str = ""

    def __str__(self) -> str:
        text = f"{self.major}.{self.minor}.{self.patch}"
        if self.prerelease:
            text += "-" + ".".join(str(part) for part in self.prerelease)
        if self.build:
            text += "+" + self.build
        return text

    def _precedence_key(self) -> tuple[object, ...]:
        if not self.prerelease:
            # A final release sorts above any pre-release of the same core.
            pre_key: tuple[object, ...] = (1,)
        else:
            parts: list[tuple[int, int | str]] = []
            for part in self.prerelease:
                # Numeric identifiers sort below alphanumeric ones.
                parts.append((0, part) if isinstance(part, int) else (1, part))
            pre_key = (0, tuple(parts))
        return (self.major, self.minor, self.patch, pre_key)

    def compare(self, other: SemVer) -> int:
        """Return -1, 0 or 1 according to semver precedence."""
        if not isinstance(other, SemVer):
            raise TypeError("can only compare SemVer with SemVer")
        mine, theirs = self._precedence_key(), other._precedence_key()
        if mine < theirs:
            return -1
        if mine > theirs:
            return 1
        return 0


def parse_semver(text: object) -> SemVer:
    """Parse ``MAJOR.MINOR.PATCH[-pre][+build]`` strictly.

    Raises :class:`ChangelogGuardError` for non-string or malformed input.
    """
    if not isinstance(text, str):
        raise TypeError(f"version must be a str, not {type(text).__name__}")
    match = _SEMVER_RE.match(text)
    if match is None:
        raise ChangelogGuardError(f"invalid semantic version: {text!r}")
    prerelease: tuple[int | str, ...] = ()
    if match.group("prerelease") is not None:
        prerelease = tuple(
            int(part) if part.isdigit() else part
            for part in match.group("prerelease").split(".")
        )
    return SemVer(
        major=int(match.group("major")),
        minor=int(match.group("minor")),
        patch=int(match.group("patch")),
        prerelease=prerelease,
        build=match.group("build") or "",
    )


@dataclass(frozen=True)
class ChangelogHeading:
    """A level-2 heading that names a release or the Unreleased section.

    ``version`` is ``None`` when the heading is not a valid semantic version
    (``name`` then holds the raw text so the error can be reported).
    """

    line: int
    name: str
    is_unreleased: bool
    version: SemVer | None


@dataclass(frozen=True)
class ChangelogIssue:
    """One finding; ``line`` is 0 for document-level findings."""

    code: str
    message: str
    line: int = 0

    def __post_init__(self) -> None:
        if self.code not in _ISSUE_CODES:
            raise ChangelogGuardError(f"unknown issue code: {self.code!r}")


@dataclass(frozen=True)
class GuardReport:
    """Result of :func:`check_changelog`."""

    headings: tuple[ChangelogHeading, ...] = ()
    issues: tuple[ChangelogIssue, ...] = ()

    @property
    def ok(self) -> bool:
        return not self.issues


def _heading_name(title: str) -> str:
    """Extract the version or section name from the text after ``##``."""
    bracketed = _BRACKETED_RE.match(title)
    if bracketed:
        return bracketed.group("name").strip()
    bare = _BARE_RE.match(title)
    return bare.group("name") if bare else ""


def parse_headings(text: object) -> tuple[ChangelogHeading, ...]:
    """Return the release and Unreleased headings in document order.

    Headings inside fenced code blocks are skipped.  Raises ``TypeError`` if
    ``text`` is not a string.
    """
    if not isinstance(text, str):
        raise TypeError(f"changelog text must be a str, not {type(text).__name__}")
    text = text.removeprefix("\ufeff")
    headings: list[ChangelogHeading] = []
    fence: str | None = None
    for number, raw in enumerate(text.splitlines(), start=1):
        fence_match = _FENCE_RE.match(raw)
        if fence is not None:
            # A closing fence uses the same character and at least as many.
            stripped = raw.strip()
            if stripped and set(stripped) == {fence[0]} and len(stripped) >= len(fence):
                fence = None
            continue
        if fence_match:
            fence = fence_match.group(1)
            continue
        match = _H2_RE.match(raw)
        if match is None:
            continue
        name = _heading_name(match.group("title"))
        if name.lower() == UNRELEASED.lower():
            headings.append(ChangelogHeading(number, UNRELEASED, True, None))
            continue
        try:
            version: SemVer | None = parse_semver(name)
        except ChangelogGuardError:
            version = None
        headings.append(ChangelogHeading(number, name, False, version))
    return tuple(headings)


def check_changelog(text: object, *, require_unreleased: bool = True) -> GuardReport:
    """Validate a changelog and return a :class:`GuardReport`.

    Issues are sorted by ``(line, code, message)`` so output is deterministic.
    """
    if not isinstance(require_unreleased, bool):
        raise TypeError("require_unreleased must be a bool")
    headings = parse_headings(text)
    issues: list[ChangelogIssue] = []

    unreleased = [h for h in headings if h.is_unreleased]
    if require_unreleased and not unreleased:
        issues.append(
            ChangelogIssue(ISSUE_MISSING_UNRELEASED, "no '## [Unreleased]' section found")
        )
    for extra in unreleased[1:]:
        issues.append(
            ChangelogIssue(
                ISSUE_DUPLICATE_VERSION,
                f"'{UNRELEASED}' section appears more than once",
                extra.line,
            )
        )
    if unreleased and headings and not headings[0].is_unreleased:
        issues.append(
            ChangelogIssue(
                ISSUE_UNRELEASED_NOT_FIRST,
                "'## [Unreleased]' must precede every release heading",
                unreleased[0].line,
            )
        )

    releases = [h for h in headings if not h.is_unreleased]
    seen: dict[tuple[object, ...], int] = {}
    previous: ChangelogHeading | None = None
    for heading in releases:
        if heading.version is None:
            issues.append(
                ChangelogIssue(
                    ISSUE_INVALID_VERSION,
                    f"release heading {heading.name!r} is not a semantic version "
                    "(expected MAJOR.MINOR.PATCH)",
                    heading.line,
                )
            )
            continue
        version = heading.version
        key = version._precedence_key()
        if key in seen:
            issues.append(
                ChangelogIssue(
                    ISSUE_DUPLICATE_VERSION,
                    f"version {version} already listed on line {seen[key]}",
                    heading.line,
                )
            )
        else:
            seen[key] = heading.line
        if previous is not None and previous.version is not None:
            if version.compare(previous.version) > 0:
                issues.append(
                    ChangelogIssue(
                        ISSUE_OUT_OF_ORDER,
                        f"version {version} is newer than the preceding {previous.version}; "
                        "releases must be listed newest first",
                        heading.line,
                    )
                )
        previous = heading

    issues.sort(key=lambda issue: (issue.line, issue.code, issue.message))
    return GuardReport(headings=headings, issues=tuple(issues))
