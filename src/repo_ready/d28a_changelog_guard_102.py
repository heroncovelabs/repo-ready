"""Changelog guard (variant d28a-102): Keep-a-Changelog heading validation.

The module parses level-2 Markdown headings of a Keep-a-Changelog document and
checks three properties:

- an ``Unreleased`` section exists and precedes every release section;
- release versions are valid semantic versions and are listed in strictly
  descending semantic-version precedence (newest first);
- no version (or ``Unreleased`` section) is listed more than once.

The module is pure: it uses only the standard library, performs no I/O and
keeps no state. All results are immutable dataclasses and findings are sorted
deterministically by ``(line, rule, message)``.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Final, Literal

__all__ = [
    "ChangelogFinding",
    "ChangelogGuardError",
    "ChangelogGuardReport",
    "ChangelogHeading",
    "SemVer",
    "guard_changelog",
    "parse_headings",
    "parse_semver",
]

FindingRule = Literal[
    "missing-unreleased",
    "duplicate-unreleased",
    "unreleased-not-first",
    "invalid-semver",
    "duplicate-version",
    "semver-order",
]

_FENCE_RE: Final = re.compile(r"^ {0,3}(`{3,}|~{3,})")
_HEADING_RE: Final = re.compile(r"^ {0,3}(?P<hashes>##?)[ \t]+(?P<title>.*?)(?:[ \t]+#+)?[ \t]*$")
_UNRELEASED_RE: Final = re.compile(r"^\[?[ \t]*unreleased[ \t]*\]?(?:[ \t]+[-–—].*)?$", re.IGNORECASE)
_VERSION_LIKE_RE: Final = re.compile(r"^\[?[ \t]*v?\d", re.IGNORECASE)
_VERSION_TOKEN_RE: Final = re.compile(r"^\[?[ \t]*(?P<version>v?[^\s\]]+)\]?(?:[ \t]+[-–—].*)?$")
_SEMVER_RE: Final = re.compile(
    r"^(?P<major>0|[1-9]\d*)\.(?P<minor>0|[1-9]\d*)\.(?P<patch>0|[1-9]\d*)"
    r"(?:-(?P<prerelease>(?:0|[1-9]\d*|\d*[A-Za-z-][0-9A-Za-z-]*)"
    r"(?:\.(?:0|[1-9]\d*|\d*[A-Za-z-][0-9A-Za-z-]*))*))?"
    r"(?:\+(?P<build>[0-9A-Za-z-]+(?:\.[0-9A-Za-z-]+)*))?$"
)


class ChangelogGuardError(ValueError):
    """Raised for malformed semantic versions or invalid argument values."""


@dataclass(frozen=True, order=False)
class SemVer:
    """A parsed semantic version.

    ``prerelease`` holds the dot-separated pre-release identifiers (empty for
    a final release). ``build`` is kept for display but ignored for precedence,
    as required by the SemVer specification.
    """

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

    def precedence_key(self) -> tuple[int, int, int, int, tuple[tuple[int, int, str], ...]]:
        """Return a totally ordered key implementing SemVer precedence."""
        core = (self.major, self.minor, self.patch)
        if not self.prerelease:
            # A final release sorts above any pre-release of the same core.
            return (*core, 1, ())
        identifiers = tuple(
            (0, int(part), "") if part.isdigit() else (1, 0, part)
            for part in self.prerelease
        )
        return (*core, 0, identifiers)

    def compare(self, other: SemVer) -> int:
        """Return -1, 0 or 1 according to SemVer precedence."""
        if not isinstance(other, SemVer):
            raise TypeError(f"cannot compare SemVer with {type(other).__name__}")
        mine, theirs = self.precedence_key(), other.precedence_key()
        return (mine > theirs) - (mine < theirs)


@dataclass(frozen=True)
class ChangelogHeading:
    """A level-2 heading that the guard recognised as a changelog section.

    ``kind`` is ``"unreleased"`` or ``"release"``. ``version`` is ``None`` for
    the unreleased section and for releases whose version failed to parse
    (``error`` then explains why).
    """

    line: int
    kind: Literal["unreleased", "release"]
    title: str
    version: SemVer | None = None
    error: str | None = None


@dataclass(frozen=True)
class ChangelogFinding:
    """A single rule violation tied to a 1-based source line (0 = document)."""

    rule: FindingRule
    line: int
    message: str


@dataclass(frozen=True)
class ChangelogGuardReport:
    """Result of :func:`guard_changelog`. ``ok`` is true when there are no findings."""

    headings: tuple[ChangelogHeading, ...]
    findings: tuple[ChangelogFinding, ...]

    @property
    def ok(self) -> bool:
        return not self.findings


def parse_semver(text: str) -> SemVer:
    """Parse ``text`` as a strict SemVer 2.0.0 string (an optional leading ``v`` is allowed).

    Raises :class:`TypeError` for non-string input and :class:`ChangelogGuardError`
    for anything that is not a valid semantic version.
    """
    if not isinstance(text, str):
        raise TypeError(f"version must be str, not {type(text).__name__}")
    candidate = text[1:] if text.startswith("v") else text
    match = _SEMVER_RE.match(candidate)
    if match is None:
        raise ChangelogGuardError(f"invalid semantic version: {text!r}")
    prerelease = tuple(match.group("prerelease").split(".")) if match.group("prerelease") else ()
    build = tuple(match.group("build").split(".")) if match.group("build") else ()
    return SemVer(
        int(match.group("major")),
        int(match.group("minor")),
        int(match.group("patch")),
        prerelease,
        build,
    )


def _heading_kind(title: str) -> Literal["unreleased", "release"] | None:
    """Classify a ``##`` title; return ``None`` when it is not a changelog section."""
    if _UNRELEASED_RE.match(title):
        return "unreleased"
    if _VERSION_LIKE_RE.match(title):
        return "release"
    return None


def parse_headings(text: str) -> tuple[ChangelogHeading, ...]:
    """Return the changelog sections found in ``text`` in document order.

    Only level-2 (``##``) headings outside fenced code blocks are considered.
    Headings that are neither ``Unreleased`` nor version-like (for example
    ``## About``) are ignored. Raises :class:`TypeError` if ``text`` is not a str.
    """
    if not isinstance(text, str):
        raise TypeError(f"changelog text must be str, not {type(text).__name__}")
    headings: list[ChangelogHeading] = []
    fence: str | None = None
    for number, raw in enumerate(text.splitlines(), start=1):
        fence_match = _FENCE_RE.match(raw)
        if fence_match:
            marker = fence_match.group(1)
            if fence is None:
                fence = marker
            elif marker[0] == fence[0] and len(marker) >= len(fence) and raw.strip() == marker:
                fence = None
            continue
        if fence is not None:
            continue
        match = _HEADING_RE.match(raw)
        if match is None or match.group("hashes") != "##":
            continue
        title = match.group("title").strip()
        kind = _heading_kind(title)
        if kind is None:
            continue
        if kind == "unreleased":
            headings.append(ChangelogHeading(number, "unreleased", title))
            continue
        token = _VERSION_TOKEN_RE.match(title)
        raw_version = token.group("version") if token else title
        try:
            version = parse_semver(raw_version)
        except ChangelogGuardError as exc:
            headings.append(ChangelogHeading(number, "release", title, None, str(exc)))
        else:
            headings.append(ChangelogHeading(number, "release", title, version, None))
    return tuple(headings)


def guard_changelog(text: str) -> ChangelogGuardReport:
    """Validate a Keep-a-Changelog document and return a deterministic report.

    Empty input is valid to parse but yields a ``missing-unreleased`` finding.
    Raises :class:`TypeError` for non-string input.
    """
    headings = parse_headings(text)
    findings: list[ChangelogFinding] = []

    unreleased = [h for h in headings if h.kind == "unreleased"]
    if not unreleased:
        findings.append(ChangelogFinding("missing-unreleased", 0, "no '## [Unreleased]' section found"))
    for extra in unreleased[1:]:
        findings.append(
            ChangelogFinding(
                "duplicate-unreleased",
                extra.line,
                f"duplicate Unreleased section at line {extra.line}",
            )
        )
    first_release_line = next((h.line for h in headings if h.kind == "release"), None)
    if unreleased and first_release_line is not None and unreleased[0].line > first_release_line:
        findings.append(
            ChangelogFinding(
                "unreleased-not-first",
                unreleased[0].line,
                "Unreleased section must precede every release section",
            )
        )

    seen: dict[tuple[int, int, int, int, tuple[tuple[int, int, str], ...]], ChangelogHeading] = {}
    previous: ChangelogHeading | None = None
    for heading in headings:
        if heading.kind != "release":
            continue
        if heading.version is None:
            findings.append(
                ChangelogFinding(
                    "invalid-semver",
                    heading.line,
                    f"release heading at line {heading.line} is not a valid semantic version: "
                    f"{heading.error}",
                )
            )
            continue
        key = heading.version.precedence_key()
        first = seen.get(key)
        if first is not None:
            findings.append(
                ChangelogFinding(
                    "duplicate-version",
                    heading.line,
                    f"version {heading.version} at line {heading.line} duplicates line {first.line}",
                )
            )
            continue
        seen[key] = heading
        if previous is not None and previous.version is not None and key > previous.version.precedence_key():
            findings.append(
                ChangelogFinding(
                    "semver-order",
                    heading.line,
                    f"version {heading.version} at line {heading.line} must sort below "
                    f"{previous.version} at line {previous.line} (newest first)",
                )
            )
        previous = heading

    findings.sort(key=lambda f: (f.line, f.rule, f.message))
    return ChangelogGuardReport(tuple(headings), tuple(findings))
