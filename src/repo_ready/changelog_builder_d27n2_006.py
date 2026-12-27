"""Conventional Commits parsing and deterministic SemVer release building.

Public API:

- :func:`parse_commit` turns one commit message into a :class:`ParsedCommit`
  (type, optional scope, ``!`` breaking marker, ``BREAKING CHANGE`` footer,
  subject).  Messages that do not follow the convention are returned with
  ``conventional=False`` and are never treated as breaking.
- :func:`compute_bump` and :func:`next_version` derive the next SemVer version
  from a base version and a list of commits.  Pre-1.0 (``0.x``) releases follow
  the usual rule that a breaking change bumps the *minor* number.
- :func:`render_release_notes` renders grouped Markdown release notes in the
  fixed order: breaking changes, features, fixes, other changes.
- :func:`build_release` combines the above into one :class:`ReleaseBuild`.

Everything is pure and deterministic: the same inputs always produce the same
output, and the output does not depend on the order of the commit list.
"""

from __future__ import annotations

import datetime as _datetime
import re
from dataclasses import dataclass, field
from typing import Iterable, Literal, Sequence

__all__ = [
    "BREAKING_CHANGE_TOKENS",
    "ParsedCommit",
    "ReleaseBuild",
    "Version",
    "build_release",
    "compute_bump",
    "next_version",
    "parse_commit",
    "parse_version",
    "render_release_notes",
]

BREAKING_CHANGE_TOKENS = ("BREAKING CHANGE", "BREAKING-CHANGE")

Bump = Literal["major", "minor", "patch"]

_HEADER_RE = re.compile(
    r"^(?P<type>[A-Za-z][A-Za-z0-9-]*)"
    r"(?:\((?P<scope>[^()\r\n]+)\))?"
    r"(?P<breaking>!)?"
    r": (?P<subject>\S.*)$"
)
_FOOTER_RE = re.compile(
    r"^(?P<token>BREAKING CHANGE|BREAKING-CHANGE|[A-Za-z][A-Za-z0-9-]*)"
    r"(?::[ \t]+| #)(?P<value>.*)$"
)
_SEMVER_RE = re.compile(
    r"^(?P<major>0|[1-9]\d*)\.(?P<minor>0|[1-9]\d*)\.(?P<patch>0|[1-9]\d*)"
    r"(?:-[0-9A-Za-z.-]+)?(?:\+[0-9A-Za-z.-]+)?$"
)


@dataclass(frozen=True, order=True)
class Version:
    """A SemVer core version ``MAJOR.MINOR.PATCH``."""

    major: int
    minor: int
    patch: int

    def __str__(self) -> str:
        return f"{self.major}.{self.minor}.{self.patch}"


def parse_version(text: str) -> Version:
    """Parse ``MAJOR.MINOR.PATCH`` (an optional leading ``v`` is accepted).

    Pre-release and build metadata are accepted but dropped, because the next
    version is always computed from the release core.  Raises ``ValueError``
    for anything else.
    """
    candidate = text.strip()
    if candidate[:1] in ("v", "V"):
        candidate = candidate[1:]
    match = _SEMVER_RE.match(candidate)
    if match is None:
        raise ValueError(f"not a semantic version: {text!r}")
    return Version(int(match["major"]), int(match["minor"]), int(match["patch"]))


@dataclass(frozen=True)
class ParsedCommit:
    """The structured form of one commit message.

    ``type`` and ``scope`` are ``None`` for non-conventional messages, in which
    case ``subject`` holds the first line of the message.  ``breaking`` is true
    when the header has a ``!`` or a ``BREAKING CHANGE`` footer is present.
    ``breaking_note`` is the text of the breaking footer(s), if any.
    """

    raw: str
    type: str | None
    scope: str | None
    subject: str
    breaking: bool
    breaking_note: str | None = None
    body: str = ""
    footers: tuple[tuple[str, str], ...] = field(default=())

    @property
    def conventional(self) -> bool:
        return self.type is not None


def _split_paragraphs(lines: Sequence[str]) -> list[list[str]]:
    paragraphs: list[list[str]] = []
    current: list[str] = []
    for line in lines:
        if line.strip() == "":
            if current:
                paragraphs.append(current)
                current = []
        else:
            current.append(line)
    if current:
        paragraphs.append(current)
    return paragraphs


def _parse_footers(lines: Sequence[str]) -> list[tuple[str, str]] | None:
    """Return the footers of a trailer paragraph, or ``None`` if it is not one."""
    if not lines or _FOOTER_RE.match(lines[0]) is None:
        return None
    footers: list[tuple[str, str]] = []
    for line in lines:
        match = _FOOTER_RE.match(line)
        if match is not None:
            footers.append((match["token"], match["value"].strip()))
        elif footers:
            # Continuation line of the previous footer value.
            token, value = footers[-1]
            footers[-1] = (token, f"{value}\n{line.strip()}".strip())
        else:  # pragma: no cover - guarded by the first-line check above
            return None
    return footers


def parse_commit(message: str) -> ParsedCommit:
    """Parse one commit message following the Conventional Commits 1.0 spec."""
    text = message.replace("\r\n", "\n").replace("\r", "\n").strip("\n")
    lines = text.split("\n") if text else [""]
    header = lines[0].rstrip()
    match = _HEADER_RE.match(header)
    if match is None:
        return ParsedCommit(
            raw=message,
            type=None,
            scope=None,
            subject=header.strip(),
            breaking=False,
        )

    body_parts: list[str] = []
    footers: list[tuple[str, str]] = []
    for paragraph in _split_paragraphs(lines[1:]):
        parsed_footers = _parse_footers(paragraph)
        if parsed_footers is None:
            body_parts.append("\n".join(line.rstrip() for line in paragraph))
        else:
            footers.extend(parsed_footers)

    breaking_notes = [value for token, value in footers if token in BREAKING_CHANGE_TOKENS]
    breaking = bool(match["breaking"]) or bool(breaking_notes)
    scope = match["scope"]
    return ParsedCommit(
        raw=message,
        type=match["type"],
        scope=scope.strip() if scope is not None else None,
        subject=match["subject"].strip(),
        breaking=breaking,
        breaking_note="\n".join(breaking_notes) if breaking_notes else None,
        body="\n\n".join(body_parts),
        footers=tuple(footers),
    )


def compute_bump(base: Version, commits: Iterable[ParsedCommit]) -> Bump | None:
    """Return the SemVer bump level implied by ``commits`` (``None`` if none).

    - any breaking change: ``major`` when ``base.major >= 1``; ``minor`` while
      ``base.major == 0`` (pre-1.0 breaking changes bump the minor number);
    - otherwise any ``feat``: ``minor``;
    - otherwise any ``fix``: ``patch``;
    - otherwise ``None`` (non-conventional and other types do not release).
    """
    commits = list(commits)
    if any(c.breaking for c in commits):
        return "major" if base.major >= 1 else "minor"
    if any(c.type == "feat" for c in commits):
        return "minor"
    if any(c.type == "fix" for c in commits):
        return "patch"
    return None


def _bump_version(base: Version, bump: Bump) -> Version:
    if bump == "major":
        return Version(base.major + 1, 0, 0)
    if bump == "minor":
        return Version(base.major, base.minor + 1, 0)
    return Version(base.major, base.minor, base.patch + 1)


def next_version(base: str | Version, commits: Iterable[ParsedCommit | str]) -> Version:
    """Return the next version for ``base`` given ``commits``.

    ``commits`` may hold :class:`ParsedCommit` objects or raw message strings.
    When no commit warrants a release the base version is returned unchanged.
    """
    base_version = base if isinstance(base, Version) else parse_version(base)
    parsed = [c if isinstance(c, ParsedCommit) else parse_commit(c) for c in commits]
    bump = compute_bump(base_version, parsed)
    if bump is None:
        return base_version
    return _bump_version(base_version, bump)


_SECTIONS = (
    "Breaking Changes",
    "Features",
    "Bug Fixes",
    "Other Changes",
)


def _section_for(commit: ParsedCommit) -> str:
    if commit.breaking:
        return _SECTIONS[0]
    if commit.type == "feat":
        return _SECTIONS[1]
    if commit.type == "fix":
        return _SECTIONS[2]
    return _SECTIONS[3]


def _entry_for(commit: ParsedCommit) -> str:
    if commit.scope:
        return f"- **{commit.scope}:** {commit.subject}"
    return f"- {commit.subject}"


def render_release_notes(
    version: str | Version,
    commits: Iterable[ParsedCommit | str],
    date: str | None = None,
) -> str:
    """Render deterministic Markdown release notes.

    The heading is ``## [version] - date`` (or ``## [version]`` when no date is
    given).  Sections appear in the order Breaking Changes, Features, Bug Fixes,
    Other Changes; empty sections are omitted.  Within a section entries are
    sorted by (scope, subject, raw message), so input order does not matter.
    Each commit appears in exactly one section.
    """
    parsed = [c if isinstance(c, ParsedCommit) else parse_commit(c) for c in commits]
    if date is not None:
        _datetime.date.fromisoformat(date)  # validates YYYY-MM-DD
    heading = f"## [{version}]" + (f" - {date}" if date is not None else "")

    lines = [heading, ""]
    for section in _SECTIONS:
        members = sorted(
            (c for c in parsed if _section_for(c) == section),
            key=lambda c: (c.scope or "", c.subject, c.raw),
        )
        if not members:
            continue
        lines.append(f"### {section}")
        lines.append("")
        lines.extend(_entry_for(c) for c in members)
        lines.append("")
    return "\n".join(lines).rstrip("\n") + "\n"


@dataclass(frozen=True)
class ReleaseBuild:
    """Result of :func:`build_release`."""

    version: Version
    bump: Bump | None
    markdown: str


def build_release(
    base: str | Version,
    commits: Iterable[str | ParsedCommit],
    date: str | None = None,
) -> ReleaseBuild:
    """Compute the next version and its release notes in one call."""
    base_version = base if isinstance(base, Version) else parse_version(base)
    parsed = [c if isinstance(c, ParsedCommit) else parse_commit(c) for c in commits]
    bump = compute_bump(base_version, parsed)
    version = base_version if bump is None else _bump_version(base_version, bump)
    markdown = render_release_notes(version, parsed, date=date)
    return ReleaseBuild(version=version, bump=bump, markdown=markdown)
