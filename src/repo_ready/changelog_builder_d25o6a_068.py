"""Parse Conventional Commits and build the next SemVer release.

Pure standard library.

- :func:`parse_commit` turns one commit message into a :class:`Commit`.  The
  header ``type(scope)!: subject`` gives the type (lower-cased), the optional
  scope, the ``!`` breaking marker and the subject.  A ``BREAKING CHANGE:`` (or
  ``BREAKING-CHANGE:``) footer also marks the commit as breaking and its text
  becomes the breaking note.  A message whose first line is not a
  Conventional Commit header is kept as a non-conventional commit.
- :func:`bump_level` and :func:`next_version` compute the release bump: a
  breaking change bumps major, ``feat`` bumps minor, ``fix`` bumps patch and
  everything else (including non-conventional commits) bumps nothing.  Before
  1.0.0 (major version ``0``) a breaking change bumps minor instead of major.
- :func:`render_release_notes` renders grouped Markdown in the fixed order of
  :data:`SECTIONS`.  Entries within a section are sorted by scope, subject and
  type, so the output does not depend on the order of the input commits.
- :func:`build_release` combines all of the above.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass

__all__ = [
    "MAJOR",
    "MINOR",
    "PATCH",
    "SECTIONS",
    "Commit",
    "Release",
    "build_release",
    "bump_level",
    "next_version",
    "parse_commit",
    "render_release_notes",
]

#: Bump levels, from most to least significant.
MAJOR = "major"
MINOR = "minor"
PATCH = "patch"
_BUMP_RANK = {MAJOR: 3, MINOR: 2, PATCH: 1}

#: Release-note section titles, in render order.
SECTIONS: tuple[str, ...] = ("Breaking Changes", "Features", "Bug Fixes", "Other Changes")

_HEADER_RE = re.compile(
    r"^(?P<type>[A-Za-z][A-Za-z0-9-]*)"
    r"(?:\((?P<scope>[^()\r\n]+)\))?"
    r"(?P<bang>!)?"
    r": (?P<subject>\S.*)$"
)
_BREAKING_FOOTER_RE = re.compile(r"^BREAKING[ -]CHANGE: ?(?P<note>.*)$")
_FOOTER_RE = re.compile(r"^(?:[A-Za-z][A-Za-z0-9-]*|BREAKING[ -]CHANGE)(?:: | #)")
_VERSION_RE = re.compile(r"^(?P<prefix>v?)(?P<major>0|[1-9]\d*)\.(?P<minor>0|[1-9]\d*)\.(?P<patch>0|[1-9]\d*)$")


@dataclass(frozen=True)
class Commit:
    """One parsed commit message.

    ``type`` is empty and ``conventional`` is ``False`` when the header is not
    a Conventional Commit header; ``subject`` is then the raw first line.
    """

    type: str
    scope: str | None
    subject: str
    breaking: bool
    breaking_note: str | None
    conventional: bool


@dataclass(frozen=True)
class Release:
    """The next ``version``, the ``bump`` applied to reach it and its ``notes``."""

    version: str
    bump: str | None
    notes: str


def parse_commit(message: str) -> Commit:
    """Parse a single commit ``message`` into a :class:`Commit`."""
    if not isinstance(message, str):
        raise TypeError("commit message must be a string")
    lines = message.strip().splitlines()
    header = lines[0].strip() if lines else ""
    match = _HEADER_RE.match(header)
    if match is None:
        return Commit(
            type="",
            scope=None,
            subject=header,
            breaking=False,
            breaking_note=None,
            conventional=False,
        )
    scope = match.group("scope")
    note = _breaking_footer(lines[1:])
    return Commit(
        type=match.group("type").lower(),
        scope=scope.strip() if scope else None,
        subject=match.group("subject").strip(),
        breaking=bool(match.group("bang")) or note is not None,
        breaking_note=note or None,
        conventional=True,
    )


def _breaking_footer(lines: list[str]) -> str | None:
    """Return the ``BREAKING CHANGE`` footer text, or ``None`` if absent.

    The note continues over following lines until a blank line or the next
    footer token.
    """
    for index, line in enumerate(lines):
        match = _BREAKING_FOOTER_RE.match(line)
        if match is None:
            continue
        parts = [match.group("note").strip()]
        for continuation in lines[index + 1 :]:
            if not continuation.strip() or _FOOTER_RE.match(continuation):
                break
            parts.append(continuation.strip())
        return " ".join(part for part in parts if part)
    return None


def _commit_bump(commit: Commit) -> str | None:
    if commit.breaking:
        return MAJOR
    if commit.type == "feat":
        return MINOR
    if commit.type == "fix":
        return PATCH
    return None


def bump_level(commits: Iterable[Commit]) -> str | None:
    """Return the highest bump level required by ``commits``, or ``None``."""
    levels = [level for level in map(_commit_bump, commits) if level is not None]
    return max(levels, key=_BUMP_RANK.__getitem__, default=None)


def next_version(base_version: str, messages: Iterable[str]) -> str:
    """Return the version following ``base_version`` for commit ``messages``.

    ``base_version`` is ``MAJOR.MINOR.PATCH`` with an optional ``v`` prefix,
    which is preserved.  Anything else raises :class:`ValueError`.  When no
    commit requires a bump the base version is returned unchanged.
    """
    version, _ = _next_version(base_version, bump_level(parse_commit(m) for m in messages))
    return version


def _next_version(base_version: str, bump: str | None) -> tuple[str, str | None]:
    """Return the bumped version and the bump actually applied."""
    match = _VERSION_RE.match(base_version.strip()) if isinstance(base_version, str) else None
    if match is None:
        raise ValueError(f"invalid base version: {base_version!r}")
    major, minor, patch = (int(match.group(name)) for name in ("major", "minor", "patch"))
    if bump == MAJOR and major == 0:
        bump = MINOR
    if bump == MAJOR:
        major, minor, patch = major + 1, 0, 0
    elif bump == MINOR:
        minor, patch = minor + 1, 0
    elif bump == PATCH:
        patch += 1
    return f"{match.group('prefix')}{major}.{minor}.{patch}", bump


def _section(commit: Commit) -> str:
    if commit.breaking:
        return "Breaking Changes"
    if commit.type == "feat":
        return "Features"
    if commit.type == "fix":
        return "Bug Fixes"
    return "Other Changes"


def _entry(commit: Commit, section: str) -> str:
    text = commit.subject
    if commit.scope:
        text = f"**{commit.scope}:** {text}"
    if section == "Other Changes" and commit.conventional:
        text = f"{commit.type}: {text}"
    if commit.breaking_note and commit.breaking_note != commit.subject:
        text = f"{text} ({commit.breaking_note})"
    return f"- {text}"


def render_release_notes(version: str, commits: Iterable[Commit], date: str | None = None) -> str:
    """Render grouped Markdown release notes for ``version``.

    Empty sections are omitted; with no commits at all the body reads
    ``_No changes._``.  ``date`` is appended to the heading when given.
    """
    grouped: dict[str, list[Commit]] = {section: [] for section in SECTIONS}
    for commit in commits:
        grouped[_section(commit)].append(commit)

    heading = f"## {version}" + (f" ({date})" if date else "")
    lines = [heading]
    for section in SECTIONS:
        entries = sorted(grouped[section], key=lambda c: (c.scope or "", c.subject, c.type))
        if not entries:
            continue
        lines += ["", f"### {section}", ""]
        lines += [_entry(commit, section) for commit in entries]
    if len(lines) == 1:
        lines += ["", "_No changes._"]
    return "\n".join(lines) + "\n"


def build_release(base_version: str, messages: Iterable[str], date: str | None = None) -> Release:
    """Parse ``messages`` and build the next :class:`Release` after ``base_version``."""
    commits = [parse_commit(message) for message in messages]
    version, bump = _next_version(base_version, bump_level(commits))
    return Release(version=version, bump=bump, notes=render_release_notes(version, commits, date))
