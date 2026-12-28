"""Keep-a-Changelog heading guard (variant d28a-122).

Parses the level-two release headings of a `Keep a Changelog
<https://keepachangelog.com/>`_ document::

    ## [Unreleased]
    ## [1.2.0] - 2024-05-01
    ## [1.1.0]

and validates that:

- exactly one ``[Unreleased]`` section exists and precedes every release;
- every release label is a SemVer 2.0.0 version and any date is a real
  ISO ``YYYY-MM-DD`` calendar date;
- releases are listed newest first (strictly descending precedence);
- no version is listed twice.

Only ``##`` headings whose title starts with ``[`` are treated as release
records; other headings (``# Changelog``, ``### Added``, ``## Notes``) and
anything inside fenced code blocks are ignored.  All functions are pure:
they never touch the filesystem, environment or global state.
"""

from __future__ import annotations

import datetime as _datetime
import re
from dataclasses import dataclass

__all__ = [
    "ChangelogGuardError",
    "ChangelogHeading",
    "Finding",
    "GuardReport",
    "Semver",
    "check_changelog",
    "parse_headings",
]

_BOM = "\N{ZERO WIDTH NO-BREAK SPACE}"
_FENCE_RE = re.compile(r"^ {0,3}(`{3,}|~{3,})")
_H2_RE = re.compile(r"^ {0,3}##[ \t]+(?P<title>\[.*?)[ \t]*$")
_RELEASE_RE = re.compile(
    r"^\[(?P<label>[^\[\]]+)\](?:[ \t]+-[ \t]+(?P<date>\S+))?$"
)
_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_IDENT = r"(?:0|[1-9]\d*|\d*[A-Za-z-][0-9A-Za-z-]*)"
_SEMVER_RE = re.compile(
    r"^(?P<major>0|[1-9]\d*)\.(?P<minor>0|[1-9]\d*)\.(?P<patch>0|[1-9]\d*)"
    rf"(?:-(?P<prerelease>{_IDENT}(?:\.{_IDENT})*))?"
    r"(?:\+(?P<build>[0-9A-Za-z-]+(?:\.[0-9A-Za-z-]+)*))?$"
)
_UNRELEASED = "unreleased"


class ChangelogGuardError(ValueError):
    """Raised when a version or changelog heading cannot be parsed."""


class _MalformedHeading(Exception):
    """Internal: a release heading problem with its finding ``code``."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


@dataclass(frozen=True)
class Semver:
    """A SemVer 2.0.0 version; ``prerelease`` mixes ints and strings."""

    major: int
    minor: int
    patch: int
    prerelease: tuple[int | str, ...] = ()
    build: str = ""

    @classmethod
    def parse(cls, text: str) -> Semver:
        """Parse ``text`` strictly (no ``v`` prefix, no surrounding spaces)."""
        if not isinstance(text, str):
            raise TypeError(f"version must be a str, got {type(text).__name__}")
        match = _SEMVER_RE.match(text)
        if match is None:
            raise ChangelogGuardError(f"invalid semantic version: {text!r}")
        prerelease = match.group("prerelease")
        identifiers: tuple[int | str, ...] = ()
        if prerelease is not None:
            identifiers = tuple(
                int(part) if part.isdigit() else part for part in prerelease.split(".")
            )
        return cls(
            int(match.group("major")),
            int(match.group("minor")),
            int(match.group("patch")),
            identifiers,
            match.group("build") or "",
        )

    def precedence_key(self) -> tuple[object, ...]:
        """Sort key implementing SemVer precedence (build metadata ignored)."""
        identifiers = tuple(
            (0, part, "") if isinstance(part, int) else (1, 0, part)
            for part in self.prerelease
        )
        return (self.major, self.minor, self.patch, not self.prerelease, identifiers)

    def __str__(self) -> str:
        text = f"{self.major}.{self.minor}.{self.patch}"
        if self.prerelease:
            text += "-" + ".".join(str(part) for part in self.prerelease)
        if self.build:
            text += "+" + self.build
        return text


@dataclass(frozen=True)
class ChangelogHeading:
    """A release heading; ``version`` is ``None`` for ``[Unreleased]``."""

    line: int
    label: str
    version: Semver | None
    date: _datetime.date | None

    @property
    def is_unreleased(self) -> bool:
        return self.version is None


@dataclass(frozen=True)
class Finding:
    """A validation problem; ``line`` is 0 for document-level findings."""

    line: int
    code: str
    message: str


@dataclass(frozen=True)
class GuardReport:
    """Parsed headings in document order and findings sorted by line."""

    headings: tuple[ChangelogHeading, ...]
    findings: tuple[Finding, ...]

    @property
    def ok(self) -> bool:
        return not self.findings

    @property
    def versions(self) -> tuple[str, ...]:
        return tuple(str(h.version) for h in self.headings if h.version is not None)


def parse_headings(markdown_text: str) -> tuple[ChangelogHeading, ...]:
    """Return the release headings of ``markdown_text`` in document order.

    Raises :class:`TypeError` for non-string input and
    :class:`ChangelogGuardError` for the first malformed release heading.
    """
    headings, problems = _scan(markdown_text)
    if problems:
        raise ChangelogGuardError(problems[0].message)
    return headings


def check_changelog(markdown_text: str) -> GuardReport:
    """Validate ``markdown_text`` and collect every finding.

    Malformed headings are reported as findings rather than raised, so a
    single call surfaces all problems.  Raises :class:`TypeError` for
    non-string input.
    """
    headings, findings = _scan(markdown_text)
    unreleased = [h for h in headings if h.is_unreleased]
    releases = [h for h in headings if not h.is_unreleased]

    if not unreleased:
        findings.append(
            Finding(0, "missing-unreleased", "missing '## [Unreleased]' section")
        )
    else:
        first = unreleased[0]
        for extra in unreleased[1:]:
            findings.append(
                Finding(
                    extra.line,
                    "duplicate-unreleased",
                    f"line {extra.line}: duplicate Unreleased section "
                    f"(first on line {first.line})",
                )
            )
        if releases and first.line > releases[0].line:
            findings.append(
                Finding(
                    first.line,
                    "unreleased-not-first",
                    f"line {first.line}: Unreleased section must precede "
                    f"all releases (first release on line {releases[0].line})",
                )
            )

    seen: dict[str, int] = {}
    previous: ChangelogHeading | None = None
    for heading in releases:
        assert heading.version is not None
        version = str(heading.version)
        if version in seen:
            findings.append(
                Finding(
                    heading.line,
                    "duplicate-version",
                    f"line {heading.line}: duplicate version {version!r} "
                    f"(first on line {seen[version]})",
                )
            )
            continue
        seen[version] = heading.line
        if previous is not None:
            assert previous.version is not None
            if heading.version.precedence_key() >= previous.version.precedence_key():
                findings.append(
                    Finding(
                        heading.line,
                        "version-order",
                        f"line {heading.line}: version {version!r} must be "
                        f"older than {str(previous.version)!r} on line "
                        f"{previous.line} (releases must be newest first)",
                    )
                )
        previous = heading

    findings.sort(key=lambda f: (f.line, f.code))
    return GuardReport(headings, tuple(findings))


def _scan(markdown_text: str) -> tuple[tuple[ChangelogHeading, ...], list[Finding]]:
    """Parse release headings, collecting malformed ones as findings."""
    if not isinstance(markdown_text, str):
        raise TypeError(
            f"markdown_text must be a str, got {type(markdown_text).__name__}"
        )
    headings: list[ChangelogHeading] = []
    problems: list[Finding] = []
    fence = ""
    text = markdown_text.removeprefix(_BOM)
    for lineno, line in enumerate(text.splitlines(), start=1):
        fence_match = _FENCE_RE.match(line)
        if fence:
            if fence_match is not None and fence_match.group(1).startswith(fence):
                fence = ""
            continue
        if fence_match is not None:
            fence = fence_match.group(1)
            continue
        heading_match = _H2_RE.match(line)
        if heading_match is None:
            continue
        try:
            headings.append(_parse_heading(lineno, heading_match.group("title")))
        except _MalformedHeading as exc:
            problems.append(Finding(lineno, exc.code, f"line {lineno}: {exc.message}"))
    return tuple(headings), problems


def _parse_heading(lineno: int, title: str) -> ChangelogHeading:
    """Parse one bracketed heading ``title`` or raise :class:`_MalformedHeading`."""
    match = _RELEASE_RE.match(title)
    if match is None:
        raise _MalformedHeading(
            "malformed-heading",
            f"malformed release heading {title!r} "
            "(expected '## [VERSION] - YYYY-MM-DD')",
        )
    label = match.group("label").strip()
    raw_date = match.group("date")
    if label.lower() == _UNRELEASED:
        if raw_date is not None:
            raise _MalformedHeading(
                "malformed-heading", "Unreleased heading must not carry a date"
            )
        return ChangelogHeading(lineno, label, None, None)
    try:
        version = Semver.parse(label)
    except ChangelogGuardError:
        raise _MalformedHeading(
            "invalid-version", f"invalid semantic version {label!r}"
        ) from None
    date = None
    if raw_date is not None:
        try:
            if not _DATE_RE.match(raw_date):
                raise ValueError(raw_date)
            date = _datetime.date.fromisoformat(raw_date)
        except ValueError:
            raise _MalformedHeading(
                "invalid-date",
                f"version {label!r} has invalid date {raw_date!r} "
                "(expected YYYY-MM-DD)",
            ) from None
    return ChangelogHeading(lineno, label, version, date)
