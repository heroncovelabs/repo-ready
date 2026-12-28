"""Stdlib-only changelog guard for Keep a Changelog documents (variant d28a-082).

The module parses level-2 release headings (``## [1.2.3] - 2024-01-02`` and
``## [Unreleased]``) and checks three properties:

- an ``Unreleased`` section exists and comes before every release;
- every release carries a valid semantic version (``MAJOR.MINOR.PATCH`` with
  optional pre-release and build metadata) and, when present, a valid
  ``YYYY-MM-DD`` date;
- releases are listed newest first (strictly descending semver precedence)
  and no version appears twice.

Everything is pure: no file access, no environment access, no network.  The
output ordering is deterministic: headings keep document order and findings
are sorted by ``(line, code, message)``.

Bad *input types* raise :class:`TypeError`; bad *content* never raises and is
reported as a :class:`Finding` instead.  :meth:`SemVer.parse` is the exception:
it raises :class:`ChangelogGuardError` for a malformed version string.
"""

from __future__ import annotations

import datetime as _datetime
import re
from dataclasses import dataclass, field

__all__ = [
    "ChangelogGuardError",
    "ChangelogHeading",
    "Finding",
    "GuardReport",
    "SemVer",
    "check_changelog",
    "parse_changelog_headings",
]

_SEMVER_RE = re.compile(
    r"^(?P<major>0|[1-9]\d*)\.(?P<minor>0|[1-9]\d*)\.(?P<patch>0|[1-9]\d*)"
    r"(?:-(?P<pre>(?:0|[1-9]\d*|\d*[A-Za-z-][0-9A-Za-z-]*)"
    r"(?:\.(?:0|[1-9]\d*|\d*[A-Za-z-][0-9A-Za-z-]*))*))?"
    r"(?:\+(?P<build>[0-9A-Za-z-]+(?:\.[0-9A-Za-z-]+)*))?\Z"
)
_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_FENCE_RE = re.compile(r"^ {0,3}(?P<fence>`{3,}|~{3,})(?P<info>.*)$")
_H2_RE = re.compile(r"^ {0,3}##[ \t]+(?P<title>.*?)[ \t]*$")
_SEPARATOR_RE = re.compile(r"^[-\u2013\u2014][ \t]+(?P<date>\S.*)$")

# Precedence key component: numeric identifiers sort below alphanumeric ones.
_PreKey = tuple[tuple[int, int | str], ...]


class ChangelogGuardError(ValueError):
    """Raised for a malformed semantic version string passed to :meth:`SemVer.parse`."""


@dataclass(frozen=True)
class SemVer:
    """A parsed semantic version. Build metadata is kept but ignored for precedence."""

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

    @classmethod
    def parse(cls, text: str) -> SemVer:
        """Parse ``text`` as a strict semantic version or raise :class:`ChangelogGuardError`."""
        if not isinstance(text, str):
            raise TypeError(f"version must be str, got {type(text).__name__}")
        match = _SEMVER_RE.match(text)
        if match is None:
            raise ChangelogGuardError(f"not a semantic version (MAJOR.MINOR.PATCH): {text!r}")
        pre = match.group("pre")
        build = match.group("build")
        return cls(
            major=int(match.group("major")),
            minor=int(match.group("minor")),
            patch=int(match.group("patch")),
            prerelease=tuple(pre.split(".")) if pre else (),
            build=tuple(build.split(".")) if build else (),
        )

    @property
    def core(self) -> str:
        """``MAJOR.MINOR.PATCH`` without pre-release or build metadata."""
        return f"{self.major}.{self.minor}.{self.patch}"

    def __str__(self) -> str:
        text = self.core
        if self.prerelease:
            text += "-" + ".".join(self.prerelease)
        if self.build:
            text += "+" + ".".join(self.build)
        return text

    def precedence_key(self) -> tuple[int, int, int, int, _PreKey]:
        """Sort key implementing semver 2.0.0 precedence (build metadata ignored)."""
        if not self.prerelease:
            # A release outranks any pre-release with the same core version.
            return (self.major, self.minor, self.patch, 1, ())
        idents: list[tuple[int, int | str]] = []
        for ident in self.prerelease:
            idents.append((0, int(ident)) if ident.isdigit() else (1, ident))
        return (self.major, self.minor, self.patch, 0, tuple(idents))


@dataclass(frozen=True)
class ChangelogHeading:
    """One level-2 release heading. ``version`` is ``None`` for Unreleased or invalid versions."""

    line: int
    title: str
    raw_version: str
    unreleased: bool
    version: SemVer | None
    date: str | None


@dataclass(frozen=True)
class Finding:
    """A single problem found by :func:`check_changelog`."""

    code: str
    line: int | None
    message: str


@dataclass(frozen=True)
class GuardReport:
    """Result of :func:`check_changelog`. ``ok`` is true when there are no findings."""

    headings: tuple[ChangelogHeading, ...] = ()
    findings: tuple[Finding, ...] = field(default=())

    @property
    def ok(self) -> bool:
        return not self.findings


def _check_text(text: object) -> str:
    if not isinstance(text, str):
        raise TypeError(f"changelog text must be str, got {type(text).__name__}")
    return text


def _split_title(title: str) -> tuple[str, str]:
    """Return ``(token, rest)`` for ``[token] rest`` or ``token rest`` titles."""
    stripped = title.strip()
    if stripped.startswith("["):
        close = stripped.find("]")
        if close == -1:
            return stripped[1:].strip(), ""
        return stripped[1:close].strip(), stripped[close + 1 :].strip()
    parts = stripped.split(maxsplit=1)
    if not parts:
        return "", ""
    return parts[0], parts[1].strip() if len(parts) > 1 else ""


def _is_release_candidate(token: str) -> bool:
    lowered = token.lower()
    if lowered == "unreleased":
        return True
    if lowered.startswith("v"):
        lowered = lowered[1:]
    return lowered[:1].isdigit()


def _parse_heading(line: int, title: str) -> ChangelogHeading | None:
    token, rest = _split_title(title)
    if not _is_release_candidate(token):
        return None
    if token.lower() == "unreleased":
        return ChangelogHeading(line, title, token, True, None, None)
    if title.strip().startswith("[") and "]" not in title:
        # Unclosed bracket: keep the heading so it is reported, but without a version.
        return ChangelogHeading(line, title, title.strip(), False, None, None)
    date: str | None = None
    if rest:
        sep = _SEPARATOR_RE.match(rest)
        date = sep.group("date").strip() if sep else rest
    version: SemVer | None
    try:
        version = SemVer.parse(token)
    except ChangelogGuardError:
        version = None
    return ChangelogHeading(line, title, token, False, version, date)


def parse_changelog_headings(text: str) -> tuple[ChangelogHeading, ...]:
    """Return release and Unreleased headings in document order.

    Level-2 headings inside fenced code blocks are ignored, as are level-2
    headings whose title does not look like a release (``## About``).
    """
    lines = _check_text(text).splitlines()
    headings: list[ChangelogHeading] = []
    fence: tuple[str, int] | None = None
    for number, line in enumerate(lines, start=1):
        if fence is not None:
            close = re.match(r"^ {0,3}(`{3,}|~{3,})[ \t]*$", line)
            if close and close.group(1)[0] == fence[0] and len(close.group(1)) >= fence[1]:
                fence = None
            continue
        opener = _FENCE_RE.match(line)
        if opener:
            marker = opener.group("fence")
            if not (marker[0] == "`" and "`" in opener.group("info")):
                fence = (marker[0], len(marker))
            continue
        h2 = _H2_RE.match(line)
        if h2:
            heading = _parse_heading(number, h2.group("title"))
            if heading is not None:
                headings.append(heading)
    return tuple(headings)


def check_changelog(text: str) -> GuardReport:
    """Validate a changelog document and return a :class:`GuardReport`.

    Findings codes: ``missing-unreleased``, ``duplicate-unreleased``,
    ``unreleased-not-first``, ``invalid-version``, ``invalid-date``,
    ``duplicate-version``, ``out-of-order``.
    """
    headings = parse_changelog_headings(text)
    findings: list[Finding] = []

    unreleased = [h for h in headings if h.unreleased]
    if not unreleased:
        findings.append(Finding("missing-unreleased", None, "no [Unreleased] section found"))
    for extra in unreleased[1:]:
        findings.append(
            Finding("duplicate-unreleased", extra.line, "more than one [Unreleased] section")
        )
    releases = [h for h in headings if not h.unreleased]
    if unreleased and releases and unreleased[0].line > releases[0].line:
        findings.append(
            Finding(
                "unreleased-not-first",
                unreleased[0].line,
                "[Unreleased] must precede every release",
            )
        )

    previous: ChangelogHeading | None = None
    seen: dict[tuple[object, ...], int] = {}
    for heading in releases:
        if heading.version is None:
            findings.append(
                Finding(
                    "invalid-version",
                    heading.line,
                    f"release heading has no semantic version: {heading.raw_version!r}",
                )
            )
            continue
        if heading.date is not None and not _is_valid_date(heading.date):
            findings.append(
                Finding(
                    "invalid-date",
                    heading.line,
                    f"date must be a valid YYYY-MM-DD calendar date: {heading.date!r}",
                )
            )
        key = heading.version.precedence_key()
        if key in seen:
            findings.append(
                Finding(
                    "duplicate-version",
                    heading.line,
                    f"version {heading.version} already listed on line {seen[key]}",
                )
            )
            continue
        seen[key] = heading.line
        if previous is not None and previous.version is not None:
            if key > previous.version.precedence_key():
                findings.append(
                    Finding(
                        "out-of-order",
                        heading.line,
                        f"version {heading.version} must come before {previous.version}",
                    )
                )
        previous = heading

    findings.sort(key=lambda f: (f.line if f.line is not None else 0, f.code, f.message))
    return GuardReport(headings=headings, findings=tuple(findings))


def _is_valid_date(text: str) -> bool:
    if not _DATE_RE.match(text):
        return False
    try:
        _datetime.date.fromisoformat(text)
    except ValueError:
        return False
    return True
