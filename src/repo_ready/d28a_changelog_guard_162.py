"""Stdlib-only guard for Keep a Changelog headings (variant d28a-162).

``check_changelog`` inspects level-2 headings of a Markdown changelog and
reports:

- ``missing-unreleased``: no ``## [Unreleased]`` heading exists;
- ``unreleased-not-first``: the ``Unreleased`` heading is not the first
  release heading;
- ``malformed-version``: a release heading does not carry a valid semantic
  version (``MAJOR.MINOR.PATCH`` with optional pre-release/build metadata);
- ``duplicate-version``: the same version precedence appears more than once
  (build metadata is ignored for precedence, as in SemVer 2.0.0);
- ``out-of-order``: releases are not listed newest first (strictly descending
  semantic version precedence).

Headings inside fenced code blocks are ignored. The module has no side
effects and no dependencies beyond the standard library. Findings are returned
sorted by ``(line, code, message)`` so output is deterministic.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Final, Literal

__all__ = [
    "ChangelogFinding",
    "ChangelogGuardReport",
    "Heading",
    "SemVer",
    "check_changelog",
    "compare_semver",
    "parse_headings",
    "parse_semver",
]

FindingCode = Literal[
    "missing-unreleased",
    "unreleased-not-first",
    "malformed-version",
    "duplicate-version",
    "out-of-order",
]

_FENCE_RE: Final = re.compile(r"^ {0,3}(`{3,}|~{3,})")
_BRACKETED_RE: Final = re.compile(r"^\[(?P<inner>[^\]]*)\]")
_HEADING_RE: Final = re.compile(r"^ {0,3}##[ \t]+(?P<title>.*?)[ \t]*#*[ \t]*$")
_UNRELEASED_RE: Final = re.compile(r"^\[?[ \t]*unreleased[ \t]*\]?(?:[ \t]+.*)?$", re.IGNORECASE)
_SEMVER_RE: Final = re.compile(
    r"^(?P<major>0|[1-9]\d*)\.(?P<minor>0|[1-9]\d*)\.(?P<patch>0|[1-9]\d*)"
    r"(?:-(?P<prerelease>(?:0|[1-9]\d*|\d*[A-Za-z-][0-9A-Za-z-]*)"
    r"(?:\.(?:0|[1-9]\d*|\d*[A-Za-z-][0-9A-Za-z-]*))*))?"
    r"(?:\+(?P<build>[0-9A-Za-z-]+(?:\.[0-9A-Za-z-]+)*))?$"
)


@dataclass(frozen=True, order=False)
class SemVer:
    """A parsed semantic version. ``prerelease`` is a tuple of identifiers."""

    major: int
    minor: int
    patch: int
    prerelease: tuple[str, ...] = ()
    build: tuple[str, ...] = ()

    def __str__(self) -> str:
        text = f"{self.major}.{self.minor}.{self.patch}"
        if self.prerelease:
            text += "-" + ".".join(self.prerelease)
        if self.build:
            text += "+" + ".".join(self.build)
        return text


@dataclass(frozen=True)
class Heading:
    """A level-2 heading that names a release or the Unreleased section."""

    line: int  # 1-based line number in the source text
    title: str  # heading text without the leading ``##``
    version: SemVer | None  # ``None`` for Unreleased or a malformed version
    unreleased: bool
    version_text: str  # raw version-like token, empty when none


@dataclass(frozen=True)
class ChangelogFinding:
    """A single rule violation with its source line (0 when document-wide)."""

    code: FindingCode
    line: int
    message: str


@dataclass(frozen=True)
class ChangelogGuardReport:
    """Result of :func:`check_changelog`."""

    headings: tuple[Heading, ...] = ()
    findings: tuple[ChangelogFinding, ...] = field(default=())

    @property
    def ok(self) -> bool:
        return not self.findings


def _check_text(text: object) -> str:
    if not isinstance(text, str):
        raise TypeError(f"changelog text must be str, not {type(text).__name__}")
    return text


def parse_semver(value: object) -> SemVer:
    """Parse a strict semantic version string.

    Raises ``TypeError`` for non-``str`` input and ``ValueError`` for strings
    that are not valid SemVer 2.0.0 versions.
    """
    if not isinstance(value, str):
        raise TypeError(f"version must be str, not {type(value).__name__}")
    match = _SEMVER_RE.fullmatch(value)
    if match is None:
        raise ValueError(f"invalid semantic version: {value!r}")
    prerelease = tuple(match.group("prerelease").split(".")) if match.group("prerelease") else ()
    build = tuple(match.group("build").split(".")) if match.group("build") else ()
    return SemVer(
        int(match.group("major")),
        int(match.group("minor")),
        int(match.group("patch")),
        prerelease,
        build,
    )


def _prerelease_key(identifiers: tuple[str, ...]) -> tuple[tuple[int, int | str], ...]:
    key: list[tuple[int, int | str]] = []
    for ident in identifiers:
        if ident.isdigit():
            key.append((0, int(ident)))
        else:
            key.append((1, ident))
    return tuple(key)


def compare_semver(left: SemVer, right: SemVer) -> int:
    """Return -1, 0 or 1 for SemVer precedence (build metadata ignored)."""
    if not isinstance(left, SemVer) or not isinstance(right, SemVer):
        raise TypeError("compare_semver expects SemVer instances")
    lc = (left.major, left.minor, left.patch)
    rc = (right.major, right.minor, right.patch)
    if lc != rc:
        return -1 if lc < rc else 1
    if left.prerelease == right.prerelease:
        return 0
    # A release without pre-release identifiers has higher precedence.
    if not left.prerelease:
        return 1
    if not right.prerelease:
        return -1
    lk, rk = _prerelease_key(left.prerelease), _prerelease_key(right.prerelease)
    if lk == rk:
        return 0
    return -1 if lk < rk else 1


def _parse_title(title: str) -> tuple[bool, str]:
    """Return ``(is_unreleased, version_token)`` for a heading title."""
    if _UNRELEASED_RE.match(title):
        return True, ""
    bracketed = _BRACKETED_RE.match(title)
    if bracketed:
        token = bracketed.group("inner").strip()
    else:
        token = title.split(maxsplit=1)[0] if title.split() else ""
    return False, token


def parse_headings(text: str) -> tuple[Heading, ...]:
    """Return every level-2 release/Unreleased heading in document order.

    Headings inside fenced code blocks are skipped. Malformed versions are
    returned with ``version=None``; they are reported by :func:`check_changelog`.
    """
    source = _check_text(text)
    headings: list[Heading] = []
    fence: str | None = None
    for number, raw_line in enumerate(source.splitlines(), start=1):
        line = raw_line.lstrip("\ufeff") if number == 1 else raw_line
        fence_match = _FENCE_RE.match(line)
        if fence is not None:
            if fence_match and fence_match.group(1)[0] == fence[0] and len(fence_match.group(1)) >= len(fence):
                fence = None
            continue
        if fence_match:
            fence = fence_match.group(1)
            continue
        heading = _HEADING_RE.match(line)
        if heading is None:
            continue
        title = heading.group("title").strip()
        unreleased, token = _parse_title(title)
        version: SemVer | None = None
        if not unreleased:
            try:
                version = parse_semver(token)
            except ValueError:
                version = None
        headings.append(Heading(number, title, version, unreleased, token))
    return tuple(headings)


def check_changelog(text: str) -> ChangelogGuardReport:
    """Validate Keep a Changelog ordering rules for ``text``."""
    headings = parse_headings(text)
    findings: list[ChangelogFinding] = []

    unreleased = [h for h in headings if h.unreleased]
    if not unreleased:
        findings.append(
            ChangelogFinding("missing-unreleased", 0, "no '## [Unreleased]' section found")
        )
    elif headings[0] is not unreleased[0]:
        findings.append(
            ChangelogFinding(
                "unreleased-not-first",
                unreleased[0].line,
                "'## [Unreleased]' must precede every release heading",
            )
        )

    releases = [h for h in headings if not h.unreleased]
    for h in releases:
        if h.version is None:
            findings.append(
                ChangelogFinding(
                    "malformed-version",
                    h.line,
                    f"release heading has no valid semantic version: {h.title!r}",
                )
            )

    valid = [h for h in releases if h.version is not None]
    seen: dict[tuple[int, int, int, tuple[str, ...]], Heading] = {}
    previous: Heading | None = None
    for h in valid:
        assert h.version is not None
        key = (h.version.major, h.version.minor, h.version.patch, h.version.prerelease)
        first = seen.get(key)
        if first is not None:
            findings.append(
                ChangelogFinding(
                    "duplicate-version",
                    h.line,
                    f"version {h.version} already listed on line {first.line}",
                )
            )
            continue
        seen[key] = h
        if previous is not None and previous.version is not None:
            if compare_semver(h.version, previous.version) > 0:
                findings.append(
                    ChangelogFinding(
                        "out-of-order",
                        h.line,
                        f"version {h.version} listed after {previous.version}; "
                        "releases must be newest first",
                    )
                )
        previous = h

    findings.sort(key=lambda f: (f.line, f.code, f.message))
    return ChangelogGuardReport(headings=headings, findings=tuple(findings))
