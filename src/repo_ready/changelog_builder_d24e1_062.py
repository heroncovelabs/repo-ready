"""Conventional Commits parser and deterministic SemVer changelog builder.

``parse_commit`` turns a full commit message into a :class:`Commit`,
``next_version`` derives the next semantic version from a base version and a
list of commits, and ``render_release_notes`` renders grouped Markdown.
``build_changelog`` chains the three.

Version rules:

- breaking changes bump major, features bump minor, anything else bumps patch;
- while the base major version is 0, breaking changes bump minor instead, so
  1.0.0 is never reached implicitly;
- a pre-release base is finalized when it already covers the required bump
  (``1.3.0-rc.1`` plus a feature is ``1.3.0``);
- with no commits the base version is kept.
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
    "required_bump",
]

# ``type(scope)!: subject`` per https://www.conventionalcommits.org/.
_HEADER_RE = re.compile(
    r"(?P<type>[A-Za-z][A-Za-z0-9_-]*)"
    r"(?:\((?P<scope>[^()]*)\))?"
    r"(?P<bang>!)?"
    r":[ \t]+(?P<subject>\S.*)"
)
# Unlike other footer tokens, this one is case-sensitive and may contain a space.
_BREAKING_RE = re.compile(r"BREAKING[ -]CHANGE(?::(?:[ \t]+|$)|[ \t]+(?=#))(?P<value>.*)")
_FOOTER_RE = re.compile(
    r"(?P<token>[A-Za-z][A-Za-z0-9-]*)(?::[ \t]+(?=\S)|[ \t]+(?=#\S))(?P<value>.*)"
)
_NUMBER = r"(?:0|[1-9][0-9]*)"
_PRE_ID = r"(?:0|[1-9][0-9]*|[0-9]*[A-Za-z-][0-9A-Za-z-]*)"
_SEMVER_RE = re.compile(
    rf"v?(?P<version>(?P<major>{_NUMBER})\.(?P<minor>{_NUMBER})\.(?P<patch>{_NUMBER})"
    rf"(?:-(?P<pre>{_PRE_ID}(?:\.{_PRE_ID})*))?"
    r"(?:\+[0-9A-Za-z-]+(?:\.[0-9A-Za-z-]+)*)?)"
)
_DATE_RE = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}")

_BREAKING_TOKEN = "BREAKING CHANGE"

# Display order of the release note groups.
GROUP_TITLES = ("Breaking Changes", "Features", "Fixes", "Other Changes")


@dataclass(frozen=True)
class Commit:
    """One parsed commit message.

    ``type`` is lower-cased, or ``None`` for a non-conventional commit, whose
    ``subject`` is then the whole first line.  ``footers`` holds
    ``(token, value)`` pairs in message order; ``BREAKING-CHANGE`` is
    normalized to ``BREAKING CHANGE``.
    """

    subject: str
    type: str | None = None
    scope: str | None = None
    breaking: bool = False
    body: str = ""
    footers: tuple[tuple[str, str], ...] = ()

    @property
    def breaking_notes(self) -> tuple[str, ...]:
        """Return the non-empty ``BREAKING CHANGE`` footer descriptions."""
        return tuple(value for token, value in self.footers if token == _BREAKING_TOKEN and value)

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
    """The computed next version and its rendered Markdown release notes."""

    version: str
    notes: str


def parse_commit(message: str) -> Commit:
    """Parse a full commit message.

    Messages whose first line is not ``type(scope)!: subject`` are returned
    with ``type=None`` rather than rejected.  A ``BREAKING CHANGE`` footer
    marks any commit as breaking.  Raises ``TypeError`` for a non-string and
    ``ValueError`` for a blank message.
    """
    if not isinstance(message, str):
        raise TypeError(f"expected str, got {type(message).__name__}")
    lines = [line.rstrip() for line in message.strip().splitlines()]
    if not lines:
        raise ValueError("commit message must not be blank")

    body, footers = _split_body(lines[1:])
    breaking = any(token == _BREAKING_TOKEN for token, _ in footers)
    match = _HEADER_RE.fullmatch(lines[0])
    if match is None:
        return Commit(subject=lines[0], breaking=breaking, body=body, footers=footers)
    return Commit(
        subject=match["subject"],
        type=match["type"].lower(),
        scope=(match["scope"] or "").strip() or None,
        breaking=breaking or match["bang"] is not None,
        body=body,
        footers=footers,
    )


def parse_commits(messages: Iterable[str]) -> list[Commit]:
    """Parse ``messages`` in input order, skipping blank ones."""
    if isinstance(messages, str):
        raise TypeError("expected an iterable of messages, got str")
    return [
        parse_commit(message)
        for message in messages
        if not isinstance(message, str) or message.strip()
    ]


def required_bump(base_version: str, commits: Iterable[Commit]) -> str | None:
    """Return ``"major"``, ``"minor"``, ``"patch"``, or ``None`` without commits."""
    major = int(_match_version(base_version)["major"])
    groups = {commit.group for commit in _checked(commits)}
    if "Breaking Changes" in groups:
        return "major" if major > 0 else "minor"
    if "Features" in groups:
        return "minor"
    return "patch" if groups else None


def next_version(base_version: str, commits: Iterable[Commit]) -> str:
    """Return the version following ``base_version`` once ``commits`` are released.

    A leading ``v`` is accepted and dropped.  Raises ``ValueError`` if
    ``base_version`` is not a semantic version and ``TypeError`` if an item is
    not a :class:`Commit`.
    """
    match = _match_version(base_version)
    bump = required_bump(base_version, commits)
    if bump is None:
        return match["version"]
    major, minor, patch = (int(match[part]) for part in ("major", "minor", "patch"))
    prerelease = match["pre"] is not None
    if bump == "major":
        if not (prerelease and minor == patch == 0):
            major += 1
        return f"{major}.0.0"
    if bump == "minor":
        if not (prerelease and patch == 0):
            minor += 1
        return f"{major}.{minor}.0"
    if not prerelease:
        patch += 1
    return f"{major}.{minor}.{patch}"


def render_release_notes(version: str, commits: Iterable[Commit], date: str | None = None) -> str:
    """Render Markdown release notes for ``version``.

    Groups follow :data:`GROUP_TITLES`, empty groups are omitted, and commits
    keep their input order within a group.  Each commit appears once; breaking
    commits list their footer descriptions as nested items.  ``date`` is an
    optional ``YYYY-MM-DD`` string and is never taken from the clock.  Raises
    ``ValueError`` for an invalid version or date and ``TypeError`` if an item
    is not a :class:`Commit`.
    """
    heading = f"## {_match_version(version)['version']}"
    if date is not None:
        heading += f" - {_check_date(date)}"

    grouped: dict[str, list[Commit]] = {title: [] for title in GROUP_TITLES}
    for commit in _checked(commits):
        grouped[commit.group].append(commit)

    sections = [heading]
    for title, members in grouped.items():
        if members:
            items = "\n".join(_render_commit(commit) for commit in members)
            sections.append(f"### {title}\n\n{items}")
    if len(sections) == 1:
        sections.append("_No notable changes._")
    return "\n\n".join(sections) + "\n"


def build_changelog(
    base_version: str, messages: Iterable[str], date: str | None = None
) -> Changelog:
    """Parse ``messages`` and return the next version with its release notes."""
    commits = parse_commits(messages)
    version = next_version(base_version, commits)
    return Changelog(version=version, notes=render_release_notes(version, commits, date))


def _split_body(lines: list[str]) -> tuple[str, tuple[tuple[str, str], ...]]:
    """Split the lines after the header into body text and footers.

    The footer section starts at the first ``BREAKING CHANGE`` line, or at the
    end of the message without one, extended backwards over the paragraphs
    directly before it that open with a footer token.
    """
    start = next(
        (index for index, line in enumerate(lines) if _BREAKING_RE.fullmatch(line)), len(lines)
    )
    for index in range(start - 1, -1, -1):
        if lines[index] and (index == 0 or not lines[index - 1]):
            if _match_footer(lines[index]) is None:
                break
            start = index

    footers: list[tuple[str, list[str]]] = []
    for line in lines[start:]:
        footer = _match_footer(line)
        if footer is not None:
            footers.append((footer[0], [footer[1]]))
        else:
            footers[-1][1].append(line)
    return (
        "\n".join(lines[:start]).strip(),
        tuple((token, "\n".join(value).strip()) for token, value in footers),
    )


def _match_footer(line: str) -> tuple[str, str] | None:
    match = _BREAKING_RE.fullmatch(line)
    if match is not None:
        return _BREAKING_TOKEN, match["value"]
    match = _FOOTER_RE.fullmatch(line)
    return None if match is None else (match["token"], match["value"])


def _match_version(version: str) -> re.Match[str]:
    match = _SEMVER_RE.fullmatch(version.strip()) if isinstance(version, str) else None
    if match is None:
        raise ValueError(f"not a semantic version: {version!r}")
    return match


def _check_date(date: str) -> str:
    if isinstance(date, str) and _DATE_RE.fullmatch(date):
        try:
            return datetime.date.fromisoformat(date).isoformat()
        except ValueError:
            pass
    raise ValueError(f"not an ISO date (YYYY-MM-DD): {date!r}")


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
