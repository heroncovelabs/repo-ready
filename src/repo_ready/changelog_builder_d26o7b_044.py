"""Build release notes and the next SemVer version from full commit messages.

``parse_commit`` reads one Conventional Commit message, including its
``BREAKING CHANGE`` footers, ``next_version`` derives the next semantic version
from parsed commits, and ``render_release_notes`` renders grouped Markdown.
``build_changelog`` chains the three.

Output depends only on the arguments: commits keep their input order within a
group and the release date is never taken from the clock.  Messages that do not
follow the convention are kept, with no type, under "Other Changes".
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
# The breaking token is case-sensitive, unlike every other part of a message.
_BREAKING_FOOTER_RE = re.compile(r"BREAKING[ -]CHANGE(?::(?:[ \t]+|$)|[ ]#)(?P<note>.*)")
_FOOTER_RE = re.compile(r"[A-Za-z][A-Za-z0-9-]*(?::[ \t]+|[ ]#)\S.*")
_SEMVER_RE = re.compile(
    r"v?(?P<major>0|[1-9][0-9]*)\.(?P<minor>0|[1-9][0-9]*)\.(?P<patch>0|[1-9][0-9]*)"
    r"(?:-[0-9A-Za-z-]+(?:\.[0-9A-Za-z-]+)*)?"
    r"(?:\+[0-9A-Za-z-]+(?:\.[0-9A-Za-z-]+)*)?"
)
_DATE_RE = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}")

# Display order of the release note groups.
GROUP_TITLES = ("Breaking Changes", "Features", "Fixes", "Other Changes")


@dataclass(frozen=True)
class Commit:
    """One parsed commit message.

    ``type`` is lower-cased, or ``None`` for a non-conventional commit whose
    whole first line is the ``subject``.  ``scope`` is ``None`` when absent or
    blank.  ``breaking`` is true for a ``!`` marker or a breaking footer, and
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
    """Parse one full commit message.

    A breaking footer is a line after the header starting with
    ``BREAKING CHANGE:`` or ``BREAKING-CHANGE:``.  Its description continues
    over following lines up to a blank line or the next footer.  It marks the
    commit as breaking even if the header is non-conventional.

    Raises ``TypeError`` for a non-string and ``ValueError`` for a blank message.
    """
    if not isinstance(message, str):
        raise TypeError(f"expected str, got {type(message).__name__}")
    lines = message.strip().splitlines()
    if not lines:
        raise ValueError("commit message must not be blank")

    header = lines[0].strip()
    has_footer, notes = _breaking_footers(lines[1:])
    match = _HEADER_RE.fullmatch(header)
    if match is None:
        return Commit(None, header, breaking=has_footer, breaking_notes=notes)
    return Commit(
        type=match.group("type").lower(),
        subject=match.group("subject"),
        scope=(match.group("scope") or "").strip() or None,
        breaking=has_footer or match.group("bang") is not None,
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
    """Return the ``MAJOR.MINOR.PATCH`` version that follows ``base_version``.

    From 1.0.0 on, a breaking change bumps major, a feature bumps minor and any
    other commit bumps patch.  While major is 0 a breaking change bumps minor
    instead, so 1.0.0 is never reached automatically; features still bump minor
    and other commits patch.  Without commits the version is not bumped.

    A leading ``v`` and any pre-release or build metadata are accepted but
    dropped from the result.  Raises ``ValueError`` if ``base_version`` is not a
    semantic version and ``TypeError`` if an item is not a :class:`Commit`.
    """
    match = _SEMVER_RE.fullmatch(base_version.strip()) if isinstance(base_version, str) else None
    if match is None:
        raise ValueError(f"not a semantic version: {base_version!r}")
    major, minor, patch = (int(match.group(part)) for part in ("major", "minor", "patch"))

    groups = {commit.group for commit in _checked(commits)}
    if "Breaking Changes" in groups and major > 0:
        return f"{major + 1}.0.0"
    if "Breaking Changes" in groups or "Features" in groups:
        return f"{major}.{minor + 1}.0"
    if groups:
        return f"{major}.{minor}.{patch + 1}"
    return f"{major}.{minor}.{patch}"


def render_release_notes(
    version: str, commits: Iterable[Commit], date_iso: str | None = None
) -> str:
    """Render Markdown release notes for ``version``.

    Groups follow ``GROUP_TITLES`` and empty ones are omitted.  Each commit is
    listed once, in input order, with its breaking notes nested beneath it.

    Raises ``ValueError`` for a blank version or a ``date_iso`` that is not
    ``YYYY-MM-DD``, and ``TypeError`` if an item is not a :class:`Commit`.
    """
    if not isinstance(version, str) or not version.strip():
        raise ValueError("version must be a non-empty string")
    heading = f"## [{_one_line(version)}]"
    if date_iso is not None:
        heading += f" - {_checked_date(date_iso)}"

    grouped: dict[str, list[Commit]] = {title: [] for title in GROUP_TITLES}
    for commit in _checked(commits):
        grouped[commit.group].append(commit)

    lines = [heading, ""]
    if not any(grouped.values()):
        lines.append("_No notable changes._")
    for title, members in grouped.items():
        if not members:
            continue
        lines += [f"### {title}", ""]
        for commit in members:
            lines += _render_commit(commit)
        lines.append("")
    return "\n".join(lines).rstrip("\n") + "\n"


def build_changelog(
    base_version: str, messages: Iterable[str], date_iso: str | None = None
) -> Changelog:
    """Parse ``messages`` and return the next version with its release notes."""
    commits = parse_commits(messages)
    version = next_version(base_version, commits)
    return Changelog(version, render_release_notes(version, commits, date_iso))


def _breaking_footers(lines: list[str]) -> tuple[bool, tuple[str, ...]]:
    """Return whether a breaking footer exists, and the non-empty descriptions."""
    footers: list[list[str]] = []
    in_footer = False
    for raw in lines:
        line = raw.rstrip()
        match = _BREAKING_FOOTER_RE.fullmatch(line)
        if match is not None:
            footers.append([match.group("note")])
            in_footer = True
        elif not line or _FOOTER_RE.fullmatch(line):
            in_footer = False
        elif in_footer:
            footers[-1].append(line)
    notes = (_one_line(" ".join(parts)) for parts in footers)
    return bool(footers), tuple(note for note in notes if note)


def _checked(commits: Iterable[Commit]) -> list[Commit]:
    checked = list(commits)
    for commit in checked:
        if not isinstance(commit, Commit):
            raise TypeError(f"expected Commit, got {type(commit).__name__}")
    return checked


def _checked_date(date_iso: str) -> str:
    if isinstance(date_iso, str) and _DATE_RE.fullmatch(date_iso):
        try:
            return datetime.date.fromisoformat(date_iso).isoformat()
        except ValueError:
            pass
    raise ValueError(f"not an ISO date (YYYY-MM-DD): {date_iso!r}")


def _render_commit(commit: Commit) -> list[str]:
    scope = f"**{_one_line(commit.scope)}:** " if commit.scope else ""
    lines = [f"- {scope}{_one_line(commit.subject)}"]
    lines += [f"  - {_one_line(note)}" for note in commit.breaking_notes]
    return lines


def _one_line(text: str) -> str:
    return " ".join(text.split())
