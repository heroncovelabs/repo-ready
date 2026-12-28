"""Keep-a-Changelog guard (variant d28a-092).

Pure, stdlib-only helpers that parse level-2 release headings from a
Keep-a-Changelog document and validate:

- that an ``[Unreleased]`` section exists and is the first release section;
- that every release heading carries a valid semantic version;
- that release versions are listed in strictly descending semver precedence;
- that no version is listed twice (build metadata is ignored for identity
  and precedence, as required by SemVer 2.0.0);
- that each release heading carries a valid ISO ``YYYY-MM-DD`` date.

Public API:

- :func:`parse_semver` / :func:`compare_semver` for version strings;
- :func:`parse_headings` for heading extraction;
- :func:`check_changelog` returning an immutable :class:`ChangelogReport`.

Inputs are validated strictly: non-``str`` arguments raise :class:`TypeError`
and malformed versions raise :class:`ChangelogGuardError` (a ``ValueError``).
Problems in a changelog document are reported as :class:`ChangelogIssue`
records rather than exceptions. Output ordering is deterministic. There are no
side effects: nothing is read from or written to disk or the network.
"""

from __future__ import annotations

import datetime as _dt
import re
from dataclasses import dataclass, field
from typing import Optional, Tuple

__all__ = [
    "ChangelogGuardError",
    "ChangelogHeading",
    "ChangelogIssue",
    "ChangelogReport",
    "SemVer",
    "check_changelog",
    "compare_semver",
    "parse_headings",
    "parse_semver",
]

ISSUE_UNRELEASED_MISSING = "unreleased-missing"
ISSUE_UNRELEASED_NOT_FIRST = "unreleased-not-first"
ISSUE_INVALID_VERSION = "invalid-version"
ISSUE_DUPLICATE_VERSION = "duplicate-version"
ISSUE_ORDER = "semver-order"
ISSUE_MISSING_DATE = "missing-date"
ISSUE_INVALID_DATE = "invalid-date"

_SEMVER_RE = re.compile(
    r"^(?P<major>0|[1-9]\d*)\.(?P<minor>0|[1-9]\d*)\.(?P<patch>0|[1-9]\d*)"
    r"(?:-(?P<pre>[0-9A-Za-z-]+(?:\.[0-9A-Za-z-]+)*))?"
    r"(?:\+(?P<build>[0-9A-Za-z-]+(?:\.[0-9A-Za-z-]+)*))?$"
)
_IDENT_RE = re.compile(r"^[0-9A-Za-z-]+$")
_HEADING_RE = re.compile(r"^ {0,3}##[ \t]+(?P<title>.*?)[ \t]*$")
_FENCE_RE = re.compile(r"^ {0,3}(?P<fence>`{3,}|~{3,})")
_UNRELEASED_RE = re.compile(r"^\[?\s*unreleased\s*\]?$", re.IGNORECASE)
_RELEASE_RE = re.compile(
    r"^\[?\s*(?P<version>v?[^\]\s]+)\s*\]?"
    r"(?:\s+-\s+(?P<date>\S.*?))?\s*$"
)
_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


class ChangelogGuardError(ValueError):
    """Raised for malformed version strings or other invalid guard input."""


@dataclass(frozen=True, order=False)
class SemVer:
    """A parsed semantic version (SemVer 2.0.0)."""

    major: int
    minor: int
    patch: int
    prerelease: Tuple[str, ...] = ()
    build: Tuple[str, ...] = ()

    def core(self) -> str:
        return f"{self.major}.{self.minor}.{self.patch}"

    def __str__(self) -> str:
        text = self.core()
        if self.prerelease:
            text += "-" + ".".join(self.prerelease)
        if self.build:
            text += "+" + ".".join(self.build)
        return text


@dataclass(frozen=True)
class ChangelogHeading:
    """A level-2 release heading extracted from a changelog."""

    line_number: int
    title: str
    is_unreleased: bool
    version: Optional[SemVer] = None
    raw_version: Optional[str] = None
    date: Optional[str] = None


@dataclass(frozen=True)
class ChangelogIssue:
    """A single problem found in a changelog document."""

    code: str
    line_number: int
    message: str


@dataclass(frozen=True)
class ChangelogReport:
    """Result of :func:`check_changelog`. ``ok`` is true when no issues exist."""

    headings: Tuple[ChangelogHeading, ...] = ()
    issues: Tuple[ChangelogIssue, ...] = field(default=())

    @property
    def ok(self) -> bool:
        return not self.issues


def _ident_key(ident: str) -> Tuple[int, int, str]:
    # Numeric identifiers sort below alphanumeric ones; numerics compare as ints.
    if ident.isdigit():
        return (0, int(ident), "")
    return (1, 0, ident)


def parse_semver(text: str) -> SemVer:
    """Parse a strict ``MAJOR.MINOR.PATCH[-pre][+build]`` string.

    A leading ``v`` is not accepted here; :func:`parse_headings` strips it.
    Raises :class:`TypeError` for non-str input and :class:`ChangelogGuardError`
    for anything that is not a valid SemVer 2.0.0 version.
    """
    if not isinstance(text, str):
        raise TypeError(f"version must be str, not {type(text).__name__}")
    match = _SEMVER_RE.match(text)
    if match is None:
        raise ChangelogGuardError(f"invalid semantic version: {text!r}")
    pre = match.group("pre")
    build = match.group("build")
    prerelease = tuple(pre.split(".")) if pre else ()
    build_ids = tuple(build.split(".")) if build else ()
    for ident in prerelease:
        if ident.isdigit() and len(ident) > 1 and ident[0] == "0":
            raise ChangelogGuardError(
                f"numeric pre-release identifier has leading zero: {text!r}"
            )
    return SemVer(
        major=int(match.group("major")),
        minor=int(match.group("minor")),
        patch=int(match.group("patch")),
        prerelease=prerelease,
        build=build_ids,
    )


def _precedence_key(version: SemVer) -> Tuple:
    core = (version.major, version.minor, version.patch)
    if not version.prerelease:
        # A release sorts above any pre-release of the same core version.
        return (core, 1, ())
    return (core, 0, tuple(_ident_key(i) for i in version.prerelease))


def compare_semver(left: SemVer, right: SemVer) -> int:
    """Return -1, 0 or 1 comparing SemVer precedence (build metadata ignored)."""
    if not isinstance(left, SemVer) or not isinstance(right, SemVer):
        raise TypeError("compare_semver expects SemVer arguments")
    lk = _precedence_key(left)
    rk = _precedence_key(right)
    return (lk > rk) - (lk < rk)


def _strip_heading_suffix(title: str) -> str:
    # Remove an optional closing-hash sequence such as "## Title ##".
    return re.sub(r"[ \t]+#+$", "", title).rstrip()


def parse_headings(text: str) -> Tuple[ChangelogHeading, ...]:
    """Extract level-2 headings in document order, skipping fenced code blocks.

    Headings that are neither ``[Unreleased]`` nor version-like (for example
    ``## About``) are ignored. Version-like headings are those whose text
    starts with an optional ``[``, an optional ``v`` and a digit.
    """
    if not isinstance(text, str):
        raise TypeError(f"text must be str, not {type(text).__name__}")
    headings = []
    fence_char: Optional[str] = None
    fence_len = 0
    for number, line in enumerate(text.splitlines(), start=1):
        fence = _FENCE_RE.match(line)
        if fence_char is not None:
            marker = fence.group("fence") if fence else ""
            if marker and marker[0] == fence_char and len(marker) >= fence_len:
                fence_char = None
            continue
        if fence:
            fence_char = fence.group("fence")[0]
            fence_len = len(fence.group("fence"))
            continue
        match = _HEADING_RE.match(line)
        if match is None:
            continue
        title = _strip_heading_suffix(match.group("title"))
        if _UNRELEASED_RE.match(title):
            headings.append(
                ChangelogHeading(line_number=number, title=title, is_unreleased=True)
            )
            continue
        if not re.match(r"^\[?\s*v?\d", title, re.IGNORECASE):
            continue
        release = _RELEASE_RE.match(title)
        if release is None:
            headings.append(
                ChangelogHeading(line_number=number, title=title, is_unreleased=False)
            )
            continue
        raw = release.group("version")
        date = release.group("date")
        version: Optional[SemVer] = None
        try:
            version = parse_semver(raw[1:] if raw[:1] in ("v", "V") else raw)
        except ChangelogGuardError:
            version = None
        headings.append(
            ChangelogHeading(
                line_number=number,
                title=title,
                is_unreleased=False,
                version=version,
                raw_version=raw,
                date=date,
            )
        )
    return tuple(headings)


def _valid_date(text: str) -> bool:
    if _DATE_RE.match(text) is None:
        return False
    try:
        _dt.date.fromisoformat(text)
    except ValueError:
        return False
    return True


def check_changelog(text: str) -> ChangelogReport:
    """Validate a Keep-a-Changelog document and return a :class:`ChangelogReport`.

    An empty document yields a report whose only issue is the missing
    ``[Unreleased]`` section. Issues are sorted by line number, then code, then
    message, so the output is deterministic.
    """
    if not isinstance(text, str):
        raise TypeError(f"text must be str, not {type(text).__name__}")
    headings = parse_headings(text)
    issues: list = []

    unreleased = [h for h in headings if h.is_unreleased]
    releases = [h for h in headings if not h.is_unreleased]
    if not unreleased:
        issues.append(
            ChangelogIssue(
                ISSUE_UNRELEASED_MISSING, 0, "missing '## [Unreleased]' section"
            )
        )
    elif releases and unreleased[0].line_number > releases[0].line_number:
        issues.append(
            ChangelogIssue(
                ISSUE_UNRELEASED_NOT_FIRST,
                unreleased[0].line_number,
                "'[Unreleased]' must precede every release section",
            )
        )

    seen: dict = {}
    previous: Optional[ChangelogHeading] = None
    for heading in releases:
        line = heading.line_number
        if heading.version is None:
            issues.append(
                ChangelogIssue(
                    ISSUE_INVALID_VERSION,
                    line,
                    f"release heading has invalid semantic version: {heading.title!r}",
                )
            )
            continue
        if heading.date is None:
            issues.append(
                ChangelogIssue(
                    ISSUE_MISSING_DATE,
                    line,
                    f"release {heading.version} has no date (expected YYYY-MM-DD)",
                )
            )
        elif not _valid_date(heading.date):
            issues.append(
                ChangelogIssue(
                    ISSUE_INVALID_DATE,
                    line,
                    f"release {heading.version} has invalid date {heading.date!r}",
                )
            )
        key = _precedence_key(heading.version)
        if key in seen:
            issues.append(
                ChangelogIssue(
                    ISSUE_DUPLICATE_VERSION,
                    line,
                    f"version {heading.version} already listed at line {seen[key]}",
                )
            )
        else:
            seen[key] = line
        if previous is not None and previous.version is not None:
            same_as_previous = key == _precedence_key(previous.version)
            if not same_as_previous and compare_semver(heading.version, previous.version) > 0:
                issues.append(
                    ChangelogIssue(
                        ISSUE_ORDER,
                        line,
                        f"version {heading.version} must sort below "
                        f"{previous.version} (line {previous.line_number})",
                    )
                )
        previous = heading

    issues.sort(key=lambda i: (i.line_number, i.code, i.message))
    return ChangelogReport(headings=headings, issues=tuple(issues))
