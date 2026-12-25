"""Conventional Commits parser and deterministic SemVer changelog builder.

``parse_commit`` turns a full commit message into a :class:`Commit`,
``next_version`` derives the next semantic version from a base version and a
list of commits, and ``render_release_notes`` renders grouped Markdown.
``build_changelog`` runs all three on raw commit messages.

Version rules:

=====================  ==============  ===============
Highest change         base >= 1.0.0   base 0.x
=====================  ==============  ===============
breaking               major           minor
``feat``               minor           minor
anything else          patch           patch
no commits             unchanged       unchanged
=====================  ==============  ===============

A 0.x base therefore never reaches 1.0.0 automatically.  A pre-release base is
finalized instead of bumped when it already covers the change, so ``1.0.0-rc.1``
plus a feature is ``1.0.0`` while ``1.0.1-rc.1`` plus a feature is ``1.1.0``.
"""

from __future__ import annotations

import datetime
import re
from collections.abc import Iterable
from dataclasses import dataclass

__all__ = [
    "GROUP_TITLES",
    "Changelog",
    "Commit",
    "build_changelog",
    "next_version",
    "parse_commit",
    "parse_commits",
    "render_release_notes",
]

# ``type(scope)!: subject`` per https://www.conventionalcommits.org/.
_HEADER_RE = re.compile(
    r"(?P<type>[A-Za-z][A-Za-z0-9_-]*)"
    r"(?:\((?P<scope>[^()]*)\))?"
    r"(?P<bang>!)?"
    r":[ \t]+(?P<subject>\S.*)"
)
# The breaking token is case-sensitive, as the specification requires.
_BREAKING_FOOTER_RE = re.compile(
    r"BREAKING[ -]CHANGE(?::(?:[ \t]+|$)|[ \t]+(?=#))(?P<note>.*)"
)
_FOOTER_RE = re.compile(r"[A-Za-z][A-Za-z0-9-]*(?::[ \t]+|[ \t]+#)\S")

_PRERELEASE_ID = r"(?:0|[1-9][0-9]*|[0-9]*[A-Za-z-][0-9A-Za-z-]*)"
_SEMVER_RE = re.compile(
    r"v?(?P<version>"
    r"(?P<major>0|[1-9][0-9]*)\.(?P<minor>0|[1-9][0-9]*)\.(?P<patch>0|[1-9][0-9]*)"
    rf"(?P<prerelease>-{_PRERELEASE_ID}(?:\.{_PRERELEASE_ID})*)?"
    r"(?:\+[0-9A-Za-z-]+(?:\.[0-9A-Za-z-]+)*)?)"
)

# Display order of the release note groups.
GROUP_TITLES = ("Breaking Changes", "Features", "Fixes", "Other Changes")


@dataclass(frozen=True)
class Commit:
    """One parsed commit message.

    ``type`` is lower-cased, and ``None`` for a non-conventional commit, whose
    ``subject`` is then its whole first line.  ``scope`` is ``None`` when absent
    or blank.  ``breaking`` is true for a ``!`` marker or a breaking footer, and
    ``breaking_notes`` holds the footer descriptions.
    """

    type: str | None
    subject: str
    scope: str | None = None
    breaking: bool = False
    breaking_notes: tuple[str, ...] = ()

    @property
    def group(self) -> str:
        """Return the release note group title this commit belongs to."""
        if self.breaking:
            return "Breaking Changes"
        if self.type == "feat":
            return "Features"
        if self.type == "fix":
            return "Fixes"
        return "Other Changes"


@dataclass(frozen=True)
class Changelog:
    """The next version and its rendered Markdown release notes."""

    version: str
    notes: str


def parse_commit(message: str) -> Commit:
    """Parse a full commit ``message``.

    A first line that is not ``type(scope)!: subject`` gives a non-conventional
    commit with ``type`` ``None``.  ``BREAKING CHANGE`` and ``BREAKING-CHANGE``
    footers are honoured either way, even as the first line, so a marked
    breaking change is never lost.

    Raises ``TypeError`` for a non-string and ``ValueError`` for a blank message.
    """
    if not isinstance(message, str):
        raise TypeError(f"expected commit message str, got {type(message).__name__}")
    lines = message.strip().splitlines()
    if not lines:
        raise ValueError("commit message must not be blank")

    header = lines[0].strip()
    footers = _breaking_footers(lines)
    notes = tuple(note for note in footers if note)
    match = _HEADER_RE.fullmatch(header)
    if match is None:
        return Commit(None, header, breaking=bool(footers), breaking_notes=notes)
    return Commit(
        type=match.group("type").lower(),
        subject=match.group("subject"),
        scope=(match.group("scope") or "").strip() or None,
        breaking=match.group("bang") is not None or bool(footers),
        breaking_notes=notes,
    )


def parse_commits(messages: Iterable[str]) -> list[Commit]:
    """Parse ``messages`` in input order, skipping blank ones."""
    return [
        parse_commit(message)
        for message in messages
        if not isinstance(message, str) or message.strip()
    ]


def next_version(base_version: str, commits: Iterable[Commit]) -> str:
    """Return the version following ``base_version`` after ``commits``.

    See the module docstring for the bump rules.  A leading ``v`` is accepted
    and dropped.  Without commits the version is otherwise returned unchanged.

    Raises ``ValueError`` if ``base_version`` is not a semantic version and
    ``TypeError`` if an item is not a :class:`Commit`.
    """
    match = _match_version(base_version)
    major, minor, patch = (int(match.group(part)) for part in ("major", "minor", "patch"))
    prerelease = match.group("prerelease") is not None

    groups = {commit.group for commit in _checked(commits)}
    if not groups:
        return match.group("version")
    if "Breaking Changes" in groups and major > 0:
        if not (prerelease and minor == patch == 0):
            major, minor, patch = major + 1, 0, 0
    elif "Breaking Changes" in groups or "Features" in groups:
        if not (prerelease and patch == 0):
            minor, patch = minor + 1, 0
    elif not prerelease:
        patch += 1
    return f"{major}.{minor}.{patch}"


def render_release_notes(
    version: str, commits: Iterable[Commit], date: str | None = None
) -> str:
    """Render Markdown release notes for ``version``.

    Each commit appears once, under the first matching group of
    ``GROUP_TITLES``.  Empty groups are omitted and commits keep their input
    order within a group.  Breaking footer descriptions are nested below their
    commit.  ``date`` is an optional ``YYYY-MM-DD`` string; the clock is never
    read, so equal input always renders equal output.

    Raises ``ValueError`` for an invalid version or date and ``TypeError`` if an
    item is not a :class:`Commit`.
    """
    heading = f"## {_match_version(version).group('version')}"
    if date is not None:
        heading += f" - {_checked_date(date)}"

    grouped: dict[str, list[Commit]] = {title: [] for title in GROUP_TITLES}
    for commit in _checked(commits):
        grouped[commit.group].append(commit)

    blocks = [heading]
    for title, members in grouped.items():
        if members:
            blocks.append(f"### {title}")
            blocks.append("\n".join(_render_commit(commit) for commit in members))
    if len(blocks) == 1:
        blocks.append("_No notable changes._")
    return "\n\n".join(blocks) + "\n"


def build_changelog(
    base_version: str, messages: Iterable[str], date: str | None = None
) -> Changelog:
    """Parse ``messages`` and return the next version with its release notes."""
    commits = parse_commits(messages)
    version = next_version(base_version, commits)
    return Changelog(version, render_release_notes(version, commits, date))


def _breaking_footers(lines: list[str]) -> list[str]:
    """Return each breaking footer's text, which runs until the next footer."""
    footers: list[list[str]] = []
    in_breaking = False
    for line in lines:
        match = _BREAKING_FOOTER_RE.fullmatch(line)
        if match is not None:
            footers.append([match.group("note")])
            in_breaking = True
        elif _FOOTER_RE.match(line):
            in_breaking = False
        elif in_breaking:
            footers[-1].append(line)
    return [_one_line(" ".join(parts)) for parts in footers]


def _match_version(version: str) -> re.Match[str]:
    match = _SEMVER_RE.fullmatch(version.strip()) if isinstance(version, str) else None
    if match is None:
        raise ValueError(f"not a semantic version: {version!r}")
    return match


def _checked_date(date: str) -> str:
    try:
        # Newer Pythons parse other ISO forms too; only YYYY-MM-DD round-trips.
        valid = datetime.date.fromisoformat(date).isoformat() == date
    except (TypeError, ValueError):
        valid = False
    if not valid:
        raise ValueError(f"not an ISO date (YYYY-MM-DD): {date!r}")
    return date


def _checked(commits: Iterable[Commit]) -> list[Commit]:
    checked = list(commits)
    for commit in checked:
        if not isinstance(commit, Commit):
            raise TypeError(f"expected Commit, got {type(commit).__name__}")
    return checked


def _render_commit(commit: Commit) -> str:
    scope = f"**{_one_line(commit.scope)}:** " if commit.scope else ""
    lines = [f"- {scope}{_one_line(commit.subject)}"]
    lines += [f"  - {_one_line(note)}" for note in commit.breaking_notes]
    return "\n".join(lines)


def _one_line(text: str) -> str:
    return " ".join(text.split())
