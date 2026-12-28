"""Stdlib-only Keep-a-Changelog guard (variant d28a-002).

The module parses level-2 release headings of a changelog and checks:

- an ``Unreleased`` section exists, is unique and comes before any release;
- every version-like release heading is a valid semantic version;
- no semantic version (ignoring build metadata) is listed twice;
- release versions are ordered newest first (strictly descending
  semantic-version precedence).

Headings inside fenced code blocks are ignored, as are level-2 headings that
do not look like releases (``## About``).  All functions are pure: they do not
touch the filesystem, the environment or any global state, and their output
is deterministic (headings in document order, issues sorted by
``(line, rule, message)``).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Final, Union

__all__ = [
    "ChangelogIssue",
    "ChangelogReport",
    "ReleaseHeading",
    "SemVer",
    "check_changelog",
    "parse_headings",
    "parse_semver",
]

RULE_INVALID_VERSION: Final = "invalid-version"
RULE_UNRELEASED_MISSING: Final = "unreleased-missing"
RULE_UNRELEASED_DUPLICATE: Final = "unreleased-duplicate"
RULE_UNRELEASED_POSITION: Final = "unreleased-position"
RULE_DUPLICATE_VERSION: Final = "duplicate-version"
RULE_SEMVER_ORDER: Final = "semver-order"

_BOM: Final = "\ufeff"
_FENCE_RE: Final = re.compile(r"^ {0,3}(?P<fence>`{3,}|~{3,})(?P<info>.*)$")
_RELEASE_HEADING_RE: Final = re.compile(r"^ {0,3}##[ \t]+(?P<title>.*?)[ \t]*$")
_BRACKETED_RE: Final = re.compile(r"^\[(?P<inner>[^\]]*)\](?P<rest>.*)$")
_VERSION_LIKE_RE: Final = re.compile(r"^v?\d", re.IGNORECASE)
_SEMVER_RE: Final = re.compile(
    r"^(?P<major>0|[1-9]\d*)\.(?P<minor>0|[1-9]\d*)\.(?P<patch>0|[1-9]\d*)"
    r"(?:-(?P<prerelease>(?:0|[1-9]\d*|\d*[A-Za-z-][0-9A-Za-z-]*)"
    r"(?:\.(?:0|[1-9]\d*|\d*[A-Za-z-][0-9A-Za-z-]*))*))?"
    r"(?:\+(?P<build>[0-9A-Za-z-]+(?:\.[0-9A-Za-z-]+)*))?$"
)

_PrereleaseId = Union[int, str]
_PrecedenceKey = tuple[int, int, int, int, tuple[tuple[int, int, str], ...]]


@dataclass(frozen=True)
class SemVer:
    """A parsed semantic version.

    ``prerelease`` is an empty tuple for a final release; numeric identifiers
    are ``int`` and alphanumeric identifiers are ``str``.  ``build`` is kept
    for display only and never affects precedence.
    """

    major: int
    minor: int
    patch: int
    prerelease: tuple[_PrereleaseId, ...] = ()
    build: str = ""

    def precedence_key(self) -> _PrecedenceKey:
        """Return a totally ordered key implementing SemVer 2.0 precedence."""
        if not self.prerelease:
            pre_key: tuple[tuple[int, int, str], ...] = ()
            release_flag = 1
        else:
            pre_key = tuple(
                (0, ident, "") if isinstance(ident, int) else (1, 0, ident)
                for ident in self.prerelease
            )
            release_flag = 0
        return (self.major, self.minor, self.patch, release_flag, pre_key)

    def core(self) -> str:
        """Return the version without build metadata, e.g. ``1.2.3-rc.1``."""
        text = f"{self.major}.{self.minor}.{self.patch}"
        if self.prerelease:
            text += "-" + ".".join(str(part) for part in self.prerelease)
        return text

    def __str__(self) -> str:
        return self.core() + (f"+{self.build}" if self.build else "")


@dataclass(frozen=True)
class ReleaseHeading:
    """A level-2 changelog heading that names a release or ``Unreleased``.

    ``version`` is ``None`` for the ``Unreleased`` heading.  ``date`` is the
    raw text following the version (for example ``2024-01-31``) or ``""``.
    """

    line: int
    title: str
    version: SemVer | None
    unreleased: bool
    date: str = ""


@dataclass(frozen=True)
class ChangelogIssue:
    """A single rule violation, located by 1-based line number."""

    rule: str
    line: int
    message: str


@dataclass(frozen=True)
class ChangelogReport:
    """Result of :func:`check_changelog`."""

    headings: tuple[ReleaseHeading, ...]
    issues: tuple[ChangelogIssue, ...]

    @property
    def ok(self) -> bool:
        """True when no issues were found."""
        return not self.issues

    @property
    def has_unreleased(self) -> bool:
        """True when at least one ``Unreleased`` heading is present."""
        return any(heading.unreleased for heading in self.headings)


def parse_semver(value: str) -> SemVer:
    """Parse a strict ``MAJOR.MINOR.PATCH[-pre][+build]`` string.

    Raises :class:`TypeError` for non-``str`` input and :class:`ValueError`
    for anything that is not a valid semantic version (including leading
    ``v``, leading zeros and surrounding whitespace).
    """
    if not isinstance(value, str):
        raise TypeError(f"version must be str, not {type(value).__name__}")
    match = _SEMVER_RE.match(value)
    if match is None:
        raise ValueError(f"invalid semantic version: {value!r}")
    prerelease_text = match.group("prerelease")
    prerelease: tuple[_PrereleaseId, ...] = ()
    if prerelease_text is not None:
        prerelease = tuple(
            int(part) if part.isdigit() else part for part in prerelease_text.split(".")
        )
    return SemVer(
        major=int(match.group("major")),
        minor=int(match.group("minor")),
        patch=int(match.group("patch")),
        prerelease=prerelease,
        build=match.group("build") or "",
    )


def _check_text(text: object) -> str:
    if not isinstance(text, str):
        raise TypeError(f"changelog text must be str, not {type(text).__name__}")
    return text[1:] if text.startswith(_BOM) else text


class _InvalidHeading(Exception):
    def __init__(self, line: int, title: str, detail: str) -> None:
        super().__init__(detail)
        self.line = line
        self.title = title
        self.detail = detail


def _heading_from_title(line: int, title: str) -> ReleaseHeading | None:
    """Classify a ``##`` title; return ``None`` if it is not release-like."""
    bracketed = _BRACKETED_RE.match(title)
    if bracketed is not None:
        candidate = bracketed.group("inner").strip()
        rest = bracketed.group("rest").strip()
    else:
        parts = title.split(maxsplit=1)
        candidate = parts[0] if parts else ""
        rest = parts[1].strip() if len(parts) > 1 else ""
    # Strip the separator the Keep-a-Changelog format uses before a date.
    if rest.startswith("-"):
        rest = rest[1:].strip()

    if candidate.lower() == "unreleased":
        return ReleaseHeading(line=line, title=title, version=None, unreleased=True, date=rest)
    if not candidate or _VERSION_LIKE_RE.match(candidate) is None:
        return None
    try:
        version = parse_semver(candidate)
    except ValueError as exc:
        raise _InvalidHeading(line, title, str(exc)) from None
    return ReleaseHeading(line=line, title=title, version=version, unreleased=False, date=rest)


def _scan(text: str) -> tuple[list[ReleaseHeading], list[ChangelogIssue]]:
    headings: list[ReleaseHeading] = []
    invalid: list[ChangelogIssue] = []
    fence_char = ""
    fence_len = 0
    for number, raw in enumerate(text.splitlines(), start=1):
        line = raw.rstrip("\r")
        if fence_char:
            closing = re.match(r"^ {0,3}(`{3,}|~{3,})[ \t]*$", line)
            if closing and closing.group(1)[0] == fence_char and len(closing.group(1)) >= fence_len:
                fence_char = ""
                fence_len = 0
            continue
        opening = _FENCE_RE.match(line)
        if opening and not (opening.group("fence")[0] == "`" and "`" in opening.group("info")):
            fence_char = opening.group("fence")[0]
            fence_len = len(opening.group("fence"))
            continue
        release = _RELEASE_HEADING_RE.match(line)
        if release is None:
            continue
        try:
            heading = _heading_from_title(number, release.group("title"))
        except _InvalidHeading as exc:
            invalid.append(
                ChangelogIssue(
                    RULE_INVALID_VERSION,
                    number,
                    f"release heading {exc.title!r} is not a valid semantic version: {exc.detail}",
                )
            )
            continue
        if heading is not None:
            headings.append(heading)
    return headings, invalid


def parse_headings(text: str) -> tuple[ReleaseHeading, ...]:
    """Return release and ``Unreleased`` headings in document order.

    Malformed version-like headings are omitted here; :func:`check_changelog`
    reports them as ``invalid-version`` issues.
    """
    headings, _ = _scan(_check_text(text))
    return tuple(headings)


def check_changelog(text: str) -> ChangelogReport:
    """Validate changelog ``text`` and return a :class:`ChangelogReport`.

    An empty document is valid input; it yields a missing-``Unreleased``
    issue.  Raises :class:`TypeError` if ``text`` is not a ``str``.
    """
    headings, issues = _scan(_check_text(text))
    issues = list(issues)

    unreleased = [h for h in headings if h.unreleased]
    if not unreleased:
        issues.append(
            ChangelogIssue(RULE_UNRELEASED_MISSING, 0, "changelog has no '## [Unreleased]' section")
        )
    else:
        for extra in unreleased[1:]:
            issues.append(
                ChangelogIssue(
                    RULE_UNRELEASED_DUPLICATE,
                    extra.line,
                    f"duplicate Unreleased section (first at line {unreleased[0].line})",
                )
            )
        first_release = next((h for h in headings if not h.unreleased), None)
        if first_release is not None and first_release.line < unreleased[0].line:
            issues.append(
                ChangelogIssue(
                    RULE_UNRELEASED_POSITION,
                    unreleased[0].line,
                    f"Unreleased section must precede release {first_release.version} "
                    f"(line {first_release.line})",
                )
            )

    releases = [h for h in headings if h.version is not None]
    seen: dict[_PrecedenceKey, ReleaseHeading] = {}
    for heading in releases:
        assert heading.version is not None
        key = heading.version.precedence_key()
        first = seen.get(key)
        if first is not None:
            issues.append(
                ChangelogIssue(
                    RULE_DUPLICATE_VERSION,
                    heading.line,
                    f"version {heading.version.core()} already listed at line {first.line}",
                )
            )
        else:
            seen[key] = heading

    for previous, current in zip(releases, releases[1:]):
        assert previous.version is not None and current.version is not None
        if previous.version.precedence_key() < current.version.precedence_key():
            issues.append(
                ChangelogIssue(
                    RULE_SEMVER_ORDER,
                    current.line,
                    f"release {current.version.core()} appears after older release "
                    f"{previous.version.core()} (line {previous.line}); list newest first",
                )
            )

    issues.sort(key=lambda issue: (issue.line, issue.rule, issue.message))
    return ChangelogReport(headings=tuple(headings), issues=tuple(issues))
