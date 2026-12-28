"""Stdlib-only Keep-a-Changelog guard (variant d28a-132).

The guard parses level-2 headings (``## [1.2.3] - 2024-01-02`` or
``## [Unreleased]``) from a changelog and reports:

- ``missing-unreleased``: no ``Unreleased`` section exists;
- ``duplicate-unreleased``: more than one ``Unreleased`` section exists;
- ``unreleased-not-first``: a release heading precedes ``Unreleased``;
- ``invalid-version``: a release heading is not a strict SemVer 2.0.0 version;
- ``duplicate-version``: the same SemVer precedence appears twice (build
  metadata is ignored for precedence, as the SemVer specification requires);
- ``out-of-order``: a release is newer than the release listed before it
  (releases must be listed newest first).

Headings inside fenced code blocks are ignored.  Issues are returned sorted by
``(line, code, message)`` so output is deterministic.  The module has no side
effects and no third-party dependencies.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Final

__all__ = [
    "ChangelogGuardError",
    "ChangelogHeading",
    "ChangelogIssue",
    "ChangelogReport",
    "SemVer",
    "ISSUE_CODES",
    "check_changelog",
    "parse_headings",
    "parse_semver",
]

ISSUE_CODES: Final[frozenset[str]] = frozenset(
    {
        "missing-unreleased",
        "duplicate-unreleased",
        "unreleased-not-first",
        "invalid-version",
        "duplicate-version",
        "out-of-order",
    }
)

_SEMVER_RE: Final = re.compile(
    r"^(?P<major>0|[1-9]\d*)\.(?P<minor>0|[1-9]\d*)\.(?P<patch>0|[1-9]\d*)"
    r"(?:-(?P<pre>(?:0|[1-9]\d*|\d*[A-Za-z-][0-9A-Za-z-]*)"
    r"(?:\.(?:0|[1-9]\d*|\d*[A-Za-z-][0-9A-Za-z-]*))*))?"
    r"(?:\+(?P<build>[0-9A-Za-z-]+(?:\.[0-9A-Za-z-]+)*))?$"
)
_FENCE_RE: Final = re.compile(r"^ {0,3}(`{3,}|~{3,})")
_H2_RE: Final = re.compile(r"^ {0,3}##(?!#)[ \t]+(?P<title>.*?)[ \t]*#*[ \t]*$")
_BRACKETED_RE: Final = re.compile(r"^\[(?P<inner>[^\]]*)\](?P<rest>.*)$")
_BARE_RE: Final = re.compile(r"^(?P<inner>\S+)(?P<rest>.*)$")
_REST_RE: Final = re.compile(r"^(?:[ \t]+-[ \t]+(?P<date>\S.*?))?[ \t]*$")
_UNRELEASED: Final = "unreleased"


class ChangelogGuardError(ValueError):
    """Raised when a SemVer string or a dataclass argument is invalid."""


@dataclass(frozen=True, order=False)
class SemVer:
    """A SemVer 2.0.0 version.  ``prerelease`` is a tuple of identifiers."""

    major: int
    minor: int
    patch: int
    prerelease: tuple[str, ...] = ()
    build: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        for name in ("major", "minor", "patch"):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool) or value < 0:
                raise ChangelogGuardError(f"{name} must be a non-negative int, got {value!r}")
        if not isinstance(self.prerelease, tuple) or not all(
            isinstance(p, str) for p in self.prerelease
        ):
            raise ChangelogGuardError("prerelease must be a tuple of str")
        if not isinstance(self.build, tuple) or not all(isinstance(b, str) for b in self.build):
            raise ChangelogGuardError("build must be a tuple of str")

    def __str__(self) -> str:
        text = f"{self.major}.{self.minor}.{self.patch}"
        if self.prerelease:
            text += "-" + ".".join(self.prerelease)
        if self.build:
            text += "+" + ".".join(self.build)
        return text

    def precedence_key(self) -> tuple[int, int, int, int, tuple[tuple[int, int, str], ...]]:
        """Sort key implementing SemVer precedence (build metadata ignored).

        A release without pre-release identifiers ranks above any pre-release
        of the same core version.  Numeric identifiers compare numerically and
        rank below alphanumeric ones; a longer identifier list ranks higher
        when all shared identifiers are equal.
        """
        if not self.prerelease:
            return (self.major, self.minor, self.patch, 1, ())
        idents = tuple(
            (0, int(p), "") if p.isdigit() else (1, 0, p) for p in self.prerelease
        )
        return (self.major, self.minor, self.patch, 0, idents)


@dataclass(frozen=True)
class ChangelogHeading:
    """A level-2 changelog heading.  ``version`` is ``None`` for Unreleased."""

    line: int
    title: str
    version: SemVer | None
    date: str | None
    is_unreleased: bool

    def __post_init__(self) -> None:
        if not isinstance(self.line, int) or isinstance(self.line, bool) or self.line < 1:
            raise ChangelogGuardError(f"line must be a positive int, got {self.line!r}")
        if not isinstance(self.title, str):
            raise ChangelogGuardError("title must be a str")
        if self.is_unreleased and self.version is not None:
            raise ChangelogGuardError("an Unreleased heading cannot carry a version")


@dataclass(frozen=True)
class ChangelogIssue:
    """A single finding; ``line`` is 0 for document-level findings."""

    code: str
    line: int
    message: str

    def __post_init__(self) -> None:
        if self.code not in ISSUE_CODES:
            raise ChangelogGuardError(f"unknown issue code {self.code!r}")
        if not isinstance(self.line, int) or isinstance(self.line, bool) or self.line < 0:
            raise ChangelogGuardError(f"line must be a non-negative int, got {self.line!r}")
        if not isinstance(self.message, str) or not self.message:
            raise ChangelogGuardError("message must be a non-empty str")


@dataclass(frozen=True)
class ChangelogReport:
    """Result of :func:`check_changelog`."""

    headings: tuple[ChangelogHeading, ...] = ()
    issues: tuple[ChangelogIssue, ...] = ()
    versions: tuple[str, ...] = field(default=())

    @property
    def ok(self) -> bool:
        return not self.issues

    @property
    def has_unreleased(self) -> bool:
        return any(h.is_unreleased for h in self.headings)


def parse_semver(text: str) -> SemVer:
    """Parse a strict SemVer 2.0.0 string, raising :class:`ChangelogGuardError`."""
    if not isinstance(text, str):
        raise TypeError("version must be a str")
    match = _SEMVER_RE.match(text)
    if match is None:
        raise ChangelogGuardError(f"not a semantic version: {text!r}")
    pre = match.group("pre")
    build = match.group("build")
    return SemVer(
        int(match.group("major")),
        int(match.group("minor")),
        int(match.group("patch")),
        tuple(pre.split(".")) if pre else (),
        tuple(build.split(".")) if build else (),
    )


def _prose_lines(text: str) -> list[tuple[int, str]]:
    """Return ``(lineno, line)`` pairs outside fenced code blocks."""
    result: list[tuple[int, str]] = []
    fence: str | None = None
    for lineno, line in enumerate(text.splitlines(), start=1):
        match = _FENCE_RE.match(line)
        if fence is None:
            if match is not None:
                fence = match.group(1)
                continue
        elif match is not None and match.group(1)[0] == fence[0] and len(match.group(1)) >= len(fence):
            fence = None
            continue
        if fence is None:
            result.append((lineno, line))
    return result


def _parse_title(title: str, line: int) -> ChangelogHeading:
    """Build a heading record from the text after ``## ``."""
    bracketed = _BRACKETED_RE.match(title)
    bare = None if bracketed else _BARE_RE.match(title)
    if bracketed is not None:
        inner, rest = bracketed.group("inner"), bracketed.group("rest")
    elif bare is not None:
        inner, rest = bare.group("inner"), bare.group("rest")
    else:
        inner, rest = "", title

    rest_match = _REST_RE.match(rest)
    date = rest_match.group("date") if rest_match else None

    if inner.strip().lower() == _UNRELEASED and rest_match is not None:
        return ChangelogHeading(line, title, None, date, True)
    version: SemVer | None
    try:
        version = parse_semver(inner.strip()) if rest_match is not None else None
    except ChangelogGuardError:
        version = None
    return ChangelogHeading(line, title, version, date, False)


def parse_headings(markdown_text: str) -> tuple[ChangelogHeading, ...]:
    """Return every level-2 heading in document order, skipping code fences.

    Raises :class:`TypeError` if ``markdown_text`` is not a string.
    """
    if not isinstance(markdown_text, str):
        raise TypeError("markdown_text must be a str")
    headings: list[ChangelogHeading] = []
    for lineno, line in _prose_lines(markdown_text.removeprefix("\ufeff")):
        match = _H2_RE.match(line)
        if match is not None:
            headings.append(_parse_title(match.group("title"), lineno))
    return tuple(headings)


def check_changelog(markdown_text: str) -> ChangelogReport:
    """Validate a Keep-a-Changelog document.

    Raises :class:`TypeError` if ``markdown_text`` is not a string.  Empty text
    is valid input and yields a ``missing-unreleased`` issue.
    """
    headings = parse_headings(markdown_text)
    issues: list[ChangelogIssue] = []
    unreleased = [h for h in headings if h.is_unreleased]

    if not unreleased:
        issues.append(ChangelogIssue("missing-unreleased", 0, "no Unreleased section found"))
    for extra in unreleased[1:]:
        issues.append(
            ChangelogIssue(
                "duplicate-unreleased", extra.line, "more than one Unreleased section"
            )
        )
    if unreleased:
        first = headings[0]
        if not first.is_unreleased:
            issues.append(
                ChangelogIssue(
                    "unreleased-not-first",
                    unreleased[0].line,
                    "Unreleased section must precede all releases",
                )
            )

    releases = [h for h in headings if not h.is_unreleased]
    versions: list[str] = []
    seen: dict[tuple, int] = {}
    previous: ChangelogHeading | None = None
    for heading in releases:
        if heading.version is None:
            issues.append(
                ChangelogIssue(
                    "invalid-version",
                    heading.line,
                    f"release heading is not a semantic version: {heading.title!r}",
                )
            )
            continue
        version = heading.version
        versions.append(str(version))
        key = version.precedence_key()
        if key in seen:
            issues.append(
                ChangelogIssue(
                    "duplicate-version",
                    heading.line,
                    f"version {version} already listed on line {seen[key]}",
                )
            )
        else:
            seen[key] = heading.line
        if previous is not None and previous.version is not None:
            if key > previous.version.precedence_key():
                issues.append(
                    ChangelogIssue(
                        "out-of-order",
                        heading.line,
                        f"version {version} listed after older version {previous.version}",
                    )
                )
        previous = heading

    issues.sort(key=lambda i: (i.line, i.code, i.message))
    return ChangelogReport(tuple(headings), tuple(issues), tuple(versions))
