"""Stdlib-only guard for Keep a Changelog headings (variant d28a-192).

The guard reads the level-2 headings of a Keep a Changelog document and checks:

- an ``Unreleased`` section exists, appears once, and precedes every release;
- every version-like release heading carries a valid semantic version
  (``MAJOR.MINOR.PATCH`` with optional pre-release and build metadata);
- releases are listed newest first, i.e. in strictly descending semver
  precedence;
- no version is listed twice (build metadata is ignored when comparing
  versions, as the semver specification does for precedence).

Headings inside fenced code blocks are ignored, and headings that do not look
like releases (``## About`` and so on) are skipped.  The module has no side
effects: it never touches the filesystem, environment or network.

Public API::

    parse_semver(text) -> SemVer
    parse_headings(text) -> tuple[ChangelogHeading, ...]
    check_changelog(text) -> ChangelogReport
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Optional, Tuple

__all__ = [
    "SemVer",
    "ChangelogHeading",
    "ChangelogFinding",
    "ChangelogReport",
    "parse_semver",
    "parse_headings",
    "check_changelog",
]

_SEMVER_RE = re.compile(
    r"^(?P<major>0|[1-9]\d*)\.(?P<minor>0|[1-9]\d*)\.(?P<patch>0|[1-9]\d*)"
    r"(?:-(?P<pre>(?:0|[1-9]\d*|\d*[A-Za-z-][0-9A-Za-z-]*)"
    r"(?:\.(?:0|[1-9]\d*|\d*[A-Za-z-][0-9A-Za-z-]*))*))?"
    r"(?:\+(?P<build>[0-9A-Za-z-]+(?:\.[0-9A-Za-z-]+)*))?"
)
_FENCE_RE = re.compile(r"^ {0,3}(`{3,}|~{3,})")
_HEADING_RE = re.compile(r"^ {0,3}##(?!#)[ \t]+(?P<title>.*?)(?:[ \t]+#+)?[ \t]*$")
_UNRELEASED_RE = re.compile(r"^\[?[ \t]*unreleased[ \t]*\]?(?:[ \t]+.*)?$", re.IGNORECASE)
_VERSION_LIKE_RE = re.compile(r"^\[?[ \t]*v?\d", re.IGNORECASE)
_RELEASE_RE = re.compile(
    r"^\[?[ \t]*(?P<version>[^\]\s]+)[ \t]*\]?(?:[ \t]+[-–—][ \t]*(?P<date>\S.*))?$"
)


@dataclass(frozen=True)
class SemVer:
    """A parsed semantic version.  ``prerelease`` is a tuple of identifiers."""

    major: int
    minor: int
    patch: int
    prerelease: Tuple[str, ...] = ()
    build: Tuple[str, ...] = ()

    def core(self) -> str:
        """Return ``MAJOR.MINOR.PATCH`` plus pre-release, without build metadata."""
        text = f"{self.major}.{self.minor}.{self.patch}"
        if self.prerelease:
            text += "-" + ".".join(self.prerelease)
        return text

    def __str__(self) -> str:
        text = self.core()
        if self.build:
            text += "+" + ".".join(self.build)
        return text

    def _precedence_key(self) -> tuple:
        if not self.prerelease:
            pre_key: tuple = (1,)
        else:
            pre_key = (0,) + tuple(
                (0, int(part), "") if part.isdigit() else (1, 0, part)
                for part in self.prerelease
            )
        return (self.major, self.minor, self.patch, pre_key)

    def compare(self, other: "SemVer") -> int:
        """Return -1, 0 or 1 by semver precedence (build metadata ignored)."""
        if not isinstance(other, SemVer):
            raise TypeError(f"cannot compare SemVer with {type(other).__name__}")
        a, b = self._precedence_key(), other._precedence_key()
        return (a > b) - (a < b)


@dataclass(frozen=True)
class ChangelogHeading:
    """One level-2 heading recognised by the guard.

    ``kind`` is ``"unreleased"`` or ``"release"``.  ``version`` is the raw
    version text (``None`` for unreleased), ``semver`` is the parsed version
    when it is valid, and ``date`` is the raw text after the separator, if any.
    """

    line_number: int
    kind: str
    title: str
    version: Optional[str] = None
    semver: Optional[SemVer] = None
    date: Optional[str] = None


@dataclass(frozen=True)
class ChangelogFinding:
    """A problem found in a changelog.  ``line_number`` is 0 when not line-specific."""

    code: str
    message: str
    line_number: int = 0


@dataclass(frozen=True)
class ChangelogReport:
    """Result of :func:`check_changelog`.  ``findings`` is sorted deterministically."""

    headings: Tuple[ChangelogHeading, ...] = ()
    findings: Tuple[ChangelogFinding, ...] = field(default=())

    @property
    def ok(self) -> bool:
        return not self.findings


def _require_str(value: object, name: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{name} must be str, not {type(value).__name__}")
    return value


def parse_semver(text: str) -> SemVer:
    """Parse a strict semantic version string.

    Raises :class:`TypeError` for non-string input and :class:`ValueError`
    for text that is not a valid semver (leading zeros, empty identifiers,
    surrounding whitespace, a missing component, and so on).
    """
    _require_str(text, "text")
    match = _SEMVER_RE.fullmatch(text)
    if match is None:
        raise ValueError(f"invalid semantic version: {text!r}")
    pre = match.group("pre")
    build = match.group("build")
    return SemVer(
        major=int(match.group("major")),
        minor=int(match.group("minor")),
        patch=int(match.group("patch")),
        prerelease=tuple(pre.split(".")) if pre else (),
        build=tuple(build.split(".")) if build else (),
    )


def _iter_level2_headings(text: str):
    """Yield ``(line_number, title)`` for level-2 headings outside code fences."""
    fence: Optional[str] = None
    for number, raw in enumerate(text.splitlines(), start=1):
        line = raw.rstrip("\r\n")
        fence_match = _FENCE_RE.match(line)
        if fence is not None:
            if fence_match and fence_match.group(1)[0] == fence[0] and len(fence_match.group(1)) >= len(fence):
                fence = None
            continue
        if fence_match:
            fence = fence_match.group(1)
            continue
        heading = _HEADING_RE.match(line)
        if heading:
            yield number, heading.group("title").strip()


def _classify(number: int, title: str) -> Optional[ChangelogHeading]:
    """Return a heading record, or ``None`` when the title is not release-like."""
    if _UNRELEASED_RE.match(title):
        return ChangelogHeading(line_number=number, kind="unreleased", title=title)
    if not _VERSION_LIKE_RE.match(title):
        return None
    release = _RELEASE_RE.match(title)
    if release is None:
        return ChangelogHeading(line_number=number, kind="release", title=title)
    raw_version = release.group("version").lstrip("vV")
    date = release.group("date")
    try:
        semver: Optional[SemVer] = parse_semver(raw_version)
    except ValueError:
        semver = None
    return ChangelogHeading(
        line_number=number,
        kind="release",
        title=title,
        version=raw_version,
        semver=semver,
        date=date.strip() if date else None,
    )


def parse_headings(text: str) -> Tuple[ChangelogHeading, ...]:
    """Return the release and unreleased headings of ``text`` in document order."""
    _require_str(text, "text")
    headings = []
    for number, title in _iter_level2_headings(text):
        record = _classify(number, title)
        if record is not None:
            headings.append(record)
    return tuple(headings)


def check_changelog(text: str) -> ChangelogReport:
    """Validate the structure of a Keep a Changelog document.

    Never raises for malformed content; problems are returned as findings.
    Only non-str input raises :class:`TypeError`.
    """
    _require_str(text, "text")
    headings = parse_headings(text)
    findings = []

    unreleased = [h for h in headings if h.kind == "unreleased"]
    releases = [h for h in headings if h.kind == "release"]

    if not unreleased:
        findings.append(ChangelogFinding("missing-unreleased", "no Unreleased section found"))
    for extra in unreleased[1:]:
        findings.append(
            ChangelogFinding(
                "duplicate-unreleased",
                f"Unreleased section listed more than once (first at line {unreleased[0].line_number})",
                extra.line_number,
            )
        )
    if unreleased and releases and unreleased[0].line_number > releases[0].line_number:
        findings.append(
            ChangelogFinding(
                "unreleased-not-first",
                "Unreleased section must precede every release",
                unreleased[0].line_number,
            )
        )

    for release in releases:
        if release.semver is None:
            findings.append(
                ChangelogFinding(
                    "invalid-version",
                    f"invalid semantic version in heading {release.title!r}",
                    release.line_number,
                )
            )

    valid = [r for r in releases if r.semver is not None]
    seen: dict = {}
    for release in valid:
        key = release.semver.core()
        if key in seen:
            findings.append(
                ChangelogFinding(
                    "duplicate-version",
                    f"version {key} already listed at line {seen[key]}",
                    release.line_number,
                )
            )
        else:
            seen[key] = release.line_number

    for previous, current in zip(valid, valid[1:]):
        if current.semver.core() == previous.semver.core():
            continue  # reported as duplicate-version above
        if current.semver.compare(previous.semver) > 0:
            findings.append(
                ChangelogFinding(
                    "version-order",
                    f"version {current.semver} at line {current.line_number} is newer than "
                    f"{previous.semver} listed above it; releases must be newest first",
                    current.line_number,
                )
            )

    findings.sort(key=lambda f: (f.line_number, f.code, f.message))
    return ChangelogReport(headings=headings, findings=tuple(findings))
