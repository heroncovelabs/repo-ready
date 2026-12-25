"""Conventional Commits parser and deterministic SemVer changelog builder.

``parse_commit`` turns a full commit message into a :class:`ParsedCommit`,
``next_version`` derives the next semantic version, ``render_release_notes``
renders grouped Markdown, and ``build_release`` does all three at once.

Bump rules (the highest applicable one wins):

===================  ==============  =====
change               1.0.0 or later  0.x
===================  ==============  =====
breaking change      major           minor
``feat``             minor           minor
any other commit     patch           patch
no commits           none            none
===================  ==============  =====

Commits that are not Conventional Commits are kept, listed under Other Changes
and count as "any other commit".  A 0.x version is never promoted to 1.0.0.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass

__all__ = [
    "ParsedCommit",
    "Release",
    "build_release",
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
_FOOTER_RE = re.compile(
    r"(?P<token>BREAKING CHANGE|[A-Za-z][A-Za-z0-9-]*)"
    r"(?::(?=[ \t]|$)| #)"
    r"(?P<value>.*)"
)
_BREAKING_TOKENS = frozenset({"BREAKING CHANGE", "BREAKING-CHANGE"})
_SEMVER_RE = re.compile(
    r"v?(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)"
    r"(?:-(?P<prerelease>[0-9A-Za-z.-]+))?(?:\+[0-9A-Za-z.-]+)?"
)

# Version bump levels, ordered by precedence.
_NONE, _PATCH, _MINOR, _MAJOR = range(4)

# Display order of the release note groups.
_GROUP_TITLES = ("Breaking Changes", "Features", "Fixes", "Other Changes")


@dataclass(frozen=True)
class ParsedCommit:
    """One parsed commit message.

    ``type`` is lower-cased, and is ``None`` for a non-conventional commit, in
    which case ``subject`` is the whole first line.  ``scope`` is ``None`` when
    absent or blank.  ``breaking`` is true for a ``!`` marker or a
    ``BREAKING CHANGE`` footer; ``breaking_notes`` holds the footer texts.
    """

    type: str | None
    subject: str
    scope: str | None = None
    breaking: bool = False
    breaking_notes: tuple[str, ...] = ()


@dataclass(frozen=True)
class Release:
    """The next version and the Markdown release notes for it."""

    version: str
    notes: str


def parse_commit(message: str) -> ParsedCommit:
    """Parse one full commit ``message`` (header, body and footers).

    A ``BREAKING CHANGE`` (or ``BREAKING-CHANGE``) footer marks the commit as
    breaking, even if its header is non-conventional.  Footers start after a
    blank line; the token must be upper-case.

    Raises ``TypeError`` if ``message`` is not a string and ``ValueError`` if
    it is blank.
    """
    if not isinstance(message, str):
        raise TypeError(f"commit message must be str, got {type(message).__name__}")
    lines = message.strip().splitlines()
    if not lines:
        raise ValueError("commit message must not be blank")
    header = lines[0].strip()
    found, notes = _breaking_footers(lines)
    match = _HEADER_RE.fullmatch(header)
    if match is None:
        return ParsedCommit(None, header, breaking=found, breaking_notes=notes)
    return ParsedCommit(
        type=match.group("type").lower(),
        subject=match.group("subject").strip(),
        scope=(match.group("scope") or "").strip() or None,
        breaking=found or match.group("bang") is not None,
        breaking_notes=notes,
    )


def parse_commits(messages: Iterable[str]) -> list[ParsedCommit]:
    """Parse each of ``messages`` with :func:`parse_commit`, in input order.

    Raises ``TypeError`` if ``messages`` is a single string.
    """
    if isinstance(messages, str):
        raise TypeError("messages must be an iterable of strings, not a single str")
    return [parse_commit(message) for message in messages]


def next_version(base_version: str, commits: Iterable[ParsedCommit]) -> str:
    """Return the next ``MAJOR.MINOR.PATCH`` version after ``base_version``.

    See the module docstring for the bump rules.  A leading ``v`` and any
    build metadata are accepted but dropped from the result.

    A pre-release such as ``1.3.0-rc.1`` leads to a still unreleased
    ``1.3.0``.  That version is returned if its own level (major for ``X.0.0``,
    minor for ``X.Y.0``, otherwise patch) covers the bump the commits need, or
    if there are no commits.  Otherwise the core version is bumped as usual.

    Raises ``ValueError`` if ``base_version`` is not a semantic version and
    ``TypeError`` if a commit is not a :class:`ParsedCommit`.
    """
    match = _SEMVER_RE.fullmatch(base_version) if isinstance(base_version, str) else None
    if match is None:
        raise ValueError(f"not a semantic version: {base_version!r}")
    major, minor, patch = (int(match.group(index)) for index in (1, 2, 3))

    level = _bump_level(major, _checked(commits))
    if match.group("prerelease") is not None:
        pending = _PATCH if patch else _MINOR if minor else _MAJOR
        if level <= pending:
            level = _NONE
    if level == _MAJOR:
        return f"{major + 1}.0.0"
    if level == _MINOR:
        return f"{major}.{minor + 1}.0"
    if level == _PATCH:
        return f"{major}.{minor}.{patch + 1}"
    return f"{major}.{minor}.{patch}"


def render_release_notes(version: str, commits: Iterable[ParsedCommit]) -> str:
    """Render Markdown release notes for ``version``.

    Groups appear in the order Breaking Changes, Features, Fixes, Other
    Changes; empty groups are omitted.  Each commit is listed once and keeps
    its input order within its group.  Breaking footer texts are nested under
    their commit.

    Raises ``ValueError`` for a blank version and ``TypeError`` if a commit is
    not a :class:`ParsedCommit`.
    """
    if not isinstance(version, str) or not version.strip():
        raise ValueError("version must be a non-empty string")

    grouped: dict[str, list[ParsedCommit]] = {title: [] for title in _GROUP_TITLES}
    for commit in _checked(commits):
        grouped[_group(commit)].append(commit)

    lines = [f"## {_one_line(version)}", ""]
    if not any(grouped.values()):
        lines.append("_No changes._")
    for title in _GROUP_TITLES:
        if not grouped[title]:
            continue
        lines += [f"### {title}", ""]
        for commit in grouped[title]:
            scope = f"**{_one_line(commit.scope)}:** " if commit.scope else ""
            lines.append(f"- {scope}{_one_line(commit.subject)}")
            lines += [f"  - {_one_line(note)}" for note in commit.breaking_notes]
        lines.append("")
    return "\n".join(lines).rstrip("\n") + "\n"


def build_release(base_version: str, messages: Iterable[str]) -> Release:
    """Parse ``messages`` and return the next version with its release notes.

    Raises the same errors as :func:`parse_commits` and :func:`next_version`.
    """
    commits = parse_commits(messages)
    version = next_version(base_version, commits)
    return Release(version, render_release_notes(version, commits))


def _breaking_footers(lines: list[str]) -> tuple[bool, tuple[str, ...]]:
    """Return whether a breaking footer exists, and the non-empty footer texts."""
    found = False
    in_footers = False
    collecting = False
    values: list[list[str]] = []
    for previous, line in zip(lines, lines[1:]):
        match = _FOOTER_RE.fullmatch(line.rstrip())
        # ``BREAKING-CHANGE`` matches the generic hyphenated token pattern.
        if match is not None and (in_footers or not previous.strip()):
            in_footers = True
            collecting = match.group("token") in _BREAKING_TOKENS
            if collecting:
                found = True
                values.append([match.group("value")])
        elif collecting:
            values[-1].append(line)
    notes = (_one_line(" ".join(value)) for value in values)
    return found, tuple(note for note in notes if note)


def _bump_level(major: int, commits: list[ParsedCommit]) -> int:
    """Return the bump ``commits`` need on top of a released ``major`` line."""
    breaking = any(commit.breaking for commit in commits)
    if breaking and major > 0:
        return _MAJOR
    if breaking or any(commit.type == "feat" for commit in commits):
        return _MINOR
    return _PATCH if commits else _NONE


def _group(commit: ParsedCommit) -> str:
    if commit.breaking:
        return "Breaking Changes"
    if commit.type == "feat":
        return "Features"
    if commit.type == "fix":
        return "Fixes"
    return "Other Changes"


def _checked(commits: Iterable[ParsedCommit]) -> list[ParsedCommit]:
    checked = list(commits)
    for commit in checked:
        if not isinstance(commit, ParsedCommit):
            raise TypeError(f"expected ParsedCommit, got {type(commit).__name__}")
    return checked


def _one_line(text: str) -> str:
    return " ".join(text.split())
