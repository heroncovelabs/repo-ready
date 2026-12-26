"""Conventional Commits parser and deterministic SemVer changelog builder.

``parse_commit`` splits one commit message into its Conventional Commits parts
(type, optional scope, breaking ``!`` marker, subject, body and footers).
Messages that do not follow the convention are returned with
``conventional=False`` instead of raising, so callers can still list them.

``next_version`` computes the next SemVer version from a base version and a
list of commit messages.  Rules:

- a breaking change (``!`` after type/scope, or a ``BREAKING CHANGE`` /
  ``BREAKING-CHANGE`` footer) bumps MAJOR, except while the base is ``0.x``
  where it bumps MINOR (pre-1.0 rules: ``0.x`` is unstable, so a breaking change
  moves the minor component and resets patch);
- a ``feat`` commit bumps MINOR (on ``0.x`` it also bumps MINOR, since a
  pre-1.0 minor release is where features land);
- any other conventional or non-conventional commit bumps nothing on its own;
  a ``fix`` commit bumps PATCH;
- the highest bump wins; if no commit requires a bump the base is returned
  unchanged.

``render_release_notes`` produces deterministic grouped Markdown with sections
ordered: Breaking changes, Features, Fixes, Other changes.  Non-conventional
commits are listed under Other changes.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Iterable

__all__ = [
    "ParsedCommit",
    "SemverVersion",
    "parse_commit",
    "parse_version",
    "next_version",
    "render_release_notes",
    "build_changelog",
]

_HEADER_RE = re.compile(
    r"^(?P<type>[A-Za-z][A-Za-z0-9_-]*)"
    r"(?:\((?P<scope>[^()\r\n]*)\))?"
    r"(?P<breaking>!)?"
    r": (?P<subject>\S.*)$"
)
_FOOTER_RE = re.compile(
    r"^(?P<token>BREAKING[ -]CHANGE|[A-Za-z][A-Za-z0-9_-]*)(?: #|: )(?P<value>.*)$"
)
_BREAKING_TOKENS = ("BREAKING CHANGE", "BREAKING-CHANGE")
_SEMVER_RE = re.compile(
    r"^(?P<major>0|[1-9]\d*)\.(?P<minor>0|[1-9]\d*)\.(?P<patch>0|[1-9]\d*)$"
)


@dataclass(frozen=True)
class SemverVersion:
    """A plain ``MAJOR.MINOR.PATCH`` version."""

    major: int
    minor: int
    patch: int

    def __str__(self) -> str:
        return f"{self.major}.{self.minor}.{self.patch}"


@dataclass(frozen=True)
class ParsedCommit:
    """The Conventional Commits parts of one commit message.

    ``type``, ``scope``, ``subject``, ``breaking`` and ``body`` are ``None``
    or empty for non-conventional messages; ``raw_subject`` always holds the
    first line of the message.
    """

    raw_subject: str
    conventional: bool
    type: str | None = None
    scope: str | None = None
    subject: str | None = None
    breaking: bool = False
    body: str = ""
    footers: tuple[tuple[str, str], ...] = field(default_factory=tuple)

    @property
    def breaking_footers(self) -> tuple[str, ...]:
        return tuple(value for token, value in self.footers if token in _BREAKING_TOKENS)


def parse_version(text: str) -> SemverVersion:
    """Parse a plain ``MAJOR.MINOR.PATCH`` string (an optional leading ``v`` is allowed).

    Raises :class:`TypeError` for non-strings and :class:`ValueError` for
    anything else that is not a plain numeric SemVer triple.
    """
    if not isinstance(text, str):
        raise TypeError("version must be a str")
    candidate = text[1:] if text[:1] in ("v", "V") else text
    match = _SEMVER_RE.match(candidate)
    if match is None:
        raise ValueError(f"invalid semantic version: {text!r}")
    return SemverVersion(
        int(match.group("major")), int(match.group("minor")), int(match.group("patch"))
    )


def parse_commit(message: str) -> ParsedCommit:
    """Parse one commit ``message`` following the Conventional Commits spec.

    Empty or whitespace-only messages, and messages whose first line does not
    match ``type[(scope)][!]: subject``, are returned with
    ``conventional=False``.  Footers are lines after the first blank line that
    look like ``Token: value`` or ``Token #value``; ``BREAKING CHANGE`` and
    ``BREAKING-CHANGE`` footers are collected in ``footers``.

    Raises :class:`TypeError` if ``message`` is not a string.
    """
    if not isinstance(message, str):
        raise TypeError("message must be a str")

    lines = message.replace("\r\n", "\n").split("\n")
    raw_subject = lines[0]
    header = lines[0].rstrip()
    match = _HEADER_RE.match(header)
    if not header.strip() or match is None:
        return ParsedCommit(raw_subject=raw_subject, conventional=False)

    rest = lines[1:]
    while rest and not rest[0].strip():
        rest = rest[1:]
    while rest and not rest[-1].strip():
        rest = rest[:-1]

    footers: list[tuple[str, str]] = []
    body_lines = list(rest)
    # Footers are the trailing paragraph(s) that match the footer grammar; a
    # body line that merely looks like prose stays in the body.
    footer_start = len(rest)
    index = len(rest) - 1
    while index >= 0:
        line = rest[index]
        if not line.strip():
            break
        footer = _FOOTER_RE.match(line)
        if footer is None:
            break
        footer_start = index
        index -= 1
    if footer_start < len(rest):
        for line in rest[footer_start:]:
            footer = _FOOTER_RE.match(line)
            assert footer is not None
            footers.append((footer.group("token"), footer.group("value").strip()))
        body_lines = rest[:footer_start]
        while body_lines and not body_lines[-1].strip():
            body_lines = body_lines[:-1]

    body = "\n".join(body_lines).strip()
    breaking = match.group("breaking") is not None or any(
        token in _BREAKING_TOKENS for token, _ in footers
    )
    scope = match.group("scope")
    return ParsedCommit(
        raw_subject=raw_subject,
        conventional=True,
        type=match.group("type").lower(),
        scope=scope if scope else None,
        subject=match.group("subject").strip(),
        breaking=breaking,
        body=body,
        footers=tuple(footers),
    )


_BUMP_NONE, _BUMP_PATCH, _BUMP_MINOR, _BUMP_MAJOR = 0, 1, 2, 3


def _bump_level(commit: ParsedCommit, pre_1_0: bool) -> int:
    """Return the SemVer bump level a single commit requires.

    On ``0.x`` a breaking change bumps MINOR (the 0.x API is unstable, so the
    minor component carries breaking changes); otherwise it bumps MAJOR.
    ``feat`` bumps MINOR and ``fix`` bumps PATCH in both regimes.
    """
    if not commit.conventional:
        return _BUMP_NONE
    if commit.breaking:
        return _BUMP_MINOR if pre_1_0 else _BUMP_MAJOR
    if commit.type == "feat":
        return _BUMP_MINOR
    if commit.type == "fix":
        return _BUMP_PATCH
    return _BUMP_NONE


def _coerce_commits(commits: Iterable[str | ParsedCommit]) -> list[ParsedCommit]:
    if isinstance(commits, (str, bytes)):
        raise TypeError("commits must be an iterable of messages, not a single string")
    parsed: list[ParsedCommit] = []
    for item in commits:
        if isinstance(item, ParsedCommit):
            parsed.append(item)
        elif isinstance(item, str):
            parsed.append(parse_commit(item))
        else:
            raise TypeError("each commit must be a str or ParsedCommit")
    return parsed


def next_version(
    base_version: str, commits: Iterable[str | ParsedCommit]
) -> SemverVersion:
    """Return the next version after ``base_version`` for ``commits``.

    ``commits`` may hold raw commit messages or already parsed commits.  The
    highest bump required by any commit is applied and lower components are
    reset.  With no bump-worthy commits the base version is returned
    unchanged.  Pre-1.0 (``0.x``) bases treat breaking changes as MINOR bumps,
    so ``0.2.3`` with a breaking commit becomes ``0.3.0``.

    Raises :class:`TypeError` for malformed inputs and :class:`ValueError` for
    an invalid base version.
    """
    base = parse_version(base_version)
    parsed = _coerce_commits(commits)
    pre_1_0 = base.major == 0
    level = max((_bump_level(commit, pre_1_0) for commit in parsed), default=_BUMP_NONE)
    if level == _BUMP_MAJOR:
        return SemverVersion(base.major + 1, 0, 0)
    if level == _BUMP_MINOR:
        return SemverVersion(base.major, base.minor + 1, 0)
    if level == _BUMP_PATCH:
        return SemverVersion(base.major, base.minor, base.patch + 1)
    return base


def _format_entry(commit: ParsedCommit) -> str:
    if not commit.conventional:
        return f"- {commit.raw_subject}"
    scope = f"**{commit.scope}:** " if commit.scope else ""
    return f"- {scope}{commit.subject}"


def render_release_notes(
    commits: Iterable[str | ParsedCommit], version: str | None = None
) -> str:
    """Render deterministic grouped Markdown release notes for ``commits``.

    Sections appear in the fixed order Breaking changes, Features, Fixes,
    Other changes; empty sections are omitted.  Within a section entries keep
    the order of ``commits``.  Non-conventional commits and other types go
    under Other changes.  Breaking commits are listed under Breaking changes
    and not repeated in their type section.  When ``version`` is given it is
    used as the heading (``## <version>``), otherwise ``## Unreleased``.

    Raises :class:`TypeError` for malformed inputs.
    """
    if version is not None and not isinstance(version, str):
        raise TypeError("version must be a str or None")
    parsed = _coerce_commits(commits)
    breaking: list[str] = []
    features: list[str] = []
    fixes: list[str] = []
    other: list[str] = []
    for commit in parsed:
        entry = _format_entry(commit)
        if commit.breaking:
            breaking.append(entry)
        elif commit.conventional and commit.type == "feat":
            features.append(entry)
        elif commit.conventional and commit.type == "fix":
            fixes.append(entry)
        else:
            other.append(entry)

    heading = f"## {version.lstrip('v') if version else 'Unreleased'}"
    lines = [heading]
    for title, entries in (
        ("Breaking changes", breaking),
        ("Features", features),
        ("Fixes", fixes),
        ("Other changes", other),
    ):
        if entries:
            lines.append("")
            lines.append(f"### {title}")
            lines.append("")
            lines.extend(entries)
    return "\n".join(lines) + "\n"


def build_changelog(
    base_version: str, commits: Iterable[str | ParsedCommit]
) -> dict[str, object]:
    """Return the next version and its release notes for ``commits``.

    The result dict has ``version`` (a :class:`SemverVersion`), ``version_str``
    (``"MAJOR.MINOR.PATCH"``) and ``notes`` (the Markdown from
    :func:`render_release_notes` under that version heading).
    """
    materialized = _coerce_commits(commits)
    version = next_version(base_version, materialized)
    return {
        "version": version,
        "version_str": str(version),
        "notes": render_release_notes(materialized, str(version)),
    }
