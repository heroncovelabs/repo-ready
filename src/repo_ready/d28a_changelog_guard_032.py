"""Changelog guard (variant d28a-032) for Keep a Changelog Markdown.

The guard parses level-2 headings (``## [Unreleased]``,
``## [1.2.3] - 2025-01-01``) and validates:

- an ``Unreleased`` section exists and precedes every release heading;
- every release heading carries a strict semantic version
  (``MAJOR.MINOR.PATCH`` with optional pre-release and build metadata);
- releases are ordered newest first (strictly descending semantic
  version precedence);
- no version appears twice (build metadata is ignored for identity).

The module is pure: it only reads the text it is given, has no side effects
and depends on the standard library only. Output ordering is deterministic.

Public API::

    parse_version(text) -> SemVer          # raises ValueError
    parse_headings(text) -> list[Heading]  # raises TypeError / ValueError
    check_changelog(text) -> GuardReport   # raises TypeError / ValueError
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Final, Union

__all__ = [
    "Heading",
    "Issue",
    "GuardReport",
    "PrereleaseIdentifier",
    "SemVer",
    "check_changelog",
    "parse_headings",
    "parse_version",
]

PrereleaseIdentifier = Union[int, str]

_SEMVER_RE: Final = re.compile(
    r"^(?P<major>0|[1-9]\d*)\.(?P<minor>0|[1-9]\d*)\.(?P<patch>0|[1-9]\d*)"
    r"(?:-(?P<pre>[0-9A-Za-z-]+(?:\.[0-9A-Za-z-]+)*))?"
    r"(?:\+(?P<build>[0-9A-Za-z-]+(?:\.[0-9A-Za-z-]+)*))?$"
)
_NUMERIC_RE: Final = re.compile(r"^(0|[1-9]\d*)$")
_FENCE_RE: Final = re.compile(r"^ {0,3}(`{3,}|~{3,})")
_HEADING_RE: Final = re.compile(r"^ {0,3}##[ \t]+(?P<title>.*?)[ \t]*$")
_UNRELEASED_RE: Final = re.compile(r"^\[?\s*unreleased\s*\]?(?:\s.*)?$", re.IGNORECASE)
_RELEASE_LIKE_RE: Final = re.compile(r"^(\[|v?\d)", re.IGNORECASE)
_RELEASE_TOKEN_RE: Final = re.compile(r"^\[?\s*(?P<version>v?[^\]\s]+)\s*\]?(?:\s.*)?$")


@dataclass(frozen=True, order=False)
class SemVer:
    """A parsed semantic version.

    ``prerelease`` is empty for a final release. Numeric pre-release
    identifiers are stored as ``int`` and alphanumeric ones as ``str``.
    ``build`` is kept for display only and never affects precedence.
    """

    major: int
    minor: int
    patch: int
    prerelease: tuple[PrereleaseIdentifier, ...] = ()
    build: tuple[str, ...] = ()

    def __str__(self) -> str:
        text = f"{self.major}.{self.minor}.{self.patch}"
        if self.prerelease:
            text += "-" + ".".join(str(part) for part in self.prerelease)
        if self.build:
            text += "+" + ".".join(self.build)
        return text

    def precedence_key(self) -> tuple[object, ...]:
        """Return a key that sorts versions by SemVer precedence (build ignored)."""
        if not self.prerelease:
            pre_key: tuple[object, ...] = (1,)
        else:
            parts: list[tuple[int, object]] = []
            for part in self.prerelease:
                # Numeric identifiers sort below alphanumeric ones.
                parts.append((0, part) if isinstance(part, int) else (1, part))
            pre_key = (0, tuple(parts))
        return (self.major, self.minor, self.patch, pre_key)

    def identity(self) -> tuple[int, int, int, tuple[PrereleaseIdentifier, ...]]:
        """Return the version identity used for duplicate detection."""
        return (self.major, self.minor, self.patch, self.prerelease)


@dataclass(frozen=True)
class Heading:
    """A level-2 release-like heading found in the changelog."""

    line: int
    title: str
    unreleased: bool
    version: SemVer | None
    version_text: str | None


@dataclass(frozen=True)
class Issue:
    """A single validation problem. ``line`` is 1-based."""

    code: str
    line: int
    message: str


@dataclass(frozen=True)
class GuardReport:
    """Result of :func:`check_changelog`."""

    headings: tuple[Heading, ...] = ()
    issues: tuple[Issue, ...] = ()
    versions: tuple[SemVer, ...] = ()

    @property
    def ok(self) -> bool:
        return not self.issues


def parse_version(text: str) -> SemVer:
    """Parse a strict semantic version string.

    A leading ``v`` is not accepted. Raises ``TypeError`` for non-string input
    and ``ValueError`` with a descriptive message for malformed versions.
    """
    if not isinstance(text, str):
        raise TypeError(f"version must be a str, not {type(text).__name__}")
    match = _SEMVER_RE.match(text)
    if match is None:
        raise ValueError(f"not a valid semantic version: {text!r}")
    pre_text = match.group("pre")
    prerelease: tuple[PrereleaseIdentifier, ...] = ()
    if pre_text is not None:
        idents: list[PrereleaseIdentifier] = []
        for ident in pre_text.split("."):
            if _NUMERIC_RE.match(ident):
                idents.append(int(ident))
            elif ident.isdigit():
                raise ValueError(
                    f"pre-release identifier must not have leading zeros: {ident!r} in {text!r}"
                )
            else:
                idents.append(ident)
        prerelease = tuple(idents)
    build_text = match.group("build")
    build = tuple(build_text.split(".")) if build_text is not None else ()
    return SemVer(
        major=int(match.group("major")),
        minor=int(match.group("minor")),
        patch=int(match.group("patch")),
        prerelease=prerelease,
        build=build,
    )


def _check_text(text: object) -> str:
    if not isinstance(text, str):
        raise TypeError(f"changelog text must be a str, not {type(text).__name__}")
    return text


def parse_headings(text: str) -> list[Heading]:
    """Return the release-like level-2 headings in document order.

    Headings inside fenced code blocks are ignored, as are level-2 headings
    that are neither ``Unreleased`` nor version-like (for example ``## About``).
    Version-like headings whose version is malformed are still returned, with
    ``version`` set to ``None`` so the checker can report them.
    """
    _check_text(text)
    headings: list[Heading] = []
    fence: str | None = None
    for number, raw in enumerate(text.splitlines(), start=1):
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
        match = _HEADING_RE.match(raw)
        if match is None:
            continue
        title = match.group("title")
        if _UNRELEASED_RE.match(title):
            headings.append(Heading(number, title, True, None, None))
        elif _RELEASE_LIKE_RE.match(title):
            token = _RELEASE_TOKEN_RE.match(title)
            version_text = token.group("version") if token else title
            version: SemVer | None
            try:
                version = parse_version(version_text)
            except ValueError:
                version = None
            headings.append(Heading(number, title, False, version, version_text))
    return headings


def check_changelog(text: str) -> GuardReport:
    """Validate a Keep a Changelog document and return a :class:`GuardReport`.

    Raises ``TypeError`` for non-string input. Problems with the document are
    reported as :class:`Issue` records, never as exceptions. Issues are sorted
    by line number, then code, then message.
    """
    headings = parse_headings(text)
    issues: list[Issue] = []
    releases = [h for h in headings if not h.unreleased]
    unreleased = [h for h in headings if h.unreleased]

    if not unreleased:
        issues.append(Issue("missing-unreleased", 1, "no '## [Unreleased]' section found"))
    elif len(unreleased) > 1:
        for extra in unreleased[1:]:
            issues.append(
                Issue("duplicate-unreleased", extra.line, "'Unreleased' section appears more than once")
            )
    if unreleased and releases and unreleased[0].line > releases[0].line:
        issues.append(
            Issue(
                "unreleased-not-first",
                unreleased[0].line,
                "'Unreleased' section must precede all release headings",
            )
        )

    versions: list[SemVer] = []
    first_seen: dict[tuple[object, ...], Heading] = {}
    previous: Heading | None = None
    for heading in releases:
        if heading.version is None:
            issues.append(
                Issue(
                    "invalid-version",
                    heading.line,
                    f"release heading has an invalid semantic version: {heading.title!r}",
                )
            )
            continue
        version = heading.version
        versions.append(version)
        identity = version.identity()
        if identity in first_seen:
            issues.append(
                Issue(
                    "duplicate-version",
                    heading.line,
                    f"version {version} already listed on line {first_seen[identity].line}",
                )
            )
        else:
            first_seen[identity] = heading
        if previous is not None and previous.version is not None:
            previous_version = previous.version
            # Equal precedence is a duplicate, reported above; only strictly
            # newer versions below an older one are out of order.
            if (
                identity != previous_version.identity()
                and version.precedence_key() > previous_version.precedence_key()
            ):
                issues.append(
                    Issue(
                        "out-of-order",
                        heading.line,
                        f"version {version} must not follow {previous_version} "
                        "(releases must be newest first)",
                    )
                )
        previous = heading

    issues.sort(key=lambda issue: (issue.line, issue.code, issue.message))
    return GuardReport(
        headings=tuple(headings),
        issues=tuple(issues),
        versions=tuple(versions),
    )
