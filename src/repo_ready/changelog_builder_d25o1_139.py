"""Conventional Commits parser and SemVer changelog / next-version builder.

``parse_commit`` turns a full commit message into a :class:`Commit`,
``next_version`` derives the next semantic version from a base version and
those commits, ``render_release_notes`` renders grouped Markdown release
notes, and ``build_release`` does all three in one call.

Version rules (the highest applicable bump wins):

=====================  =======  ===============
Commits contain        >= 1.0   0.x (pre-1.0)
=====================  =======  ===============
a breaking change      major    minor
a ``feat``             minor    minor
any other commit       patch    patch
no commits             none     none
=====================  =======  ===============

A 0.x version is never promoted to 1.0.0 automatically.

Pure standard library; the output depends only on the arguments.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass

__all__ = [
    "Commit",
    "Release",
    "build_release",
    "next_version",
    "parse_commit",
    "render_release_notes",
]

# ``type(scope)!: subject`` per https://www.conventionalcommits.org/.
_HEADER_RE = re.compile(
    r"(?P<type>[A-Za-z][A-Za-z0-9_-]*)"
    r"(?:\((?P<scope>[^()]*)\))?"
    r"(?P<bang>!)?"
    r":[ \t]+(?P<subject>\S.*)"
)
# A footer is ``token: value`` or ``token #value``.
_FOOTER_SEPARATOR = r"(?::(?=[ \t]|$)|[ \t](?=#))"
_FOOTER_RE = re.compile(rf"(?:BREAKING CHANGE|[A-Za-z][A-Za-z0-9-]*){_FOOTER_SEPARATOR}")
_BREAKING_RE = re.compile(rf"BREAKING[ -]CHANGE{_FOOTER_SEPARATOR}(?P<value>.*)")

_NUMBER = r"(?:0|[1-9][0-9]*)"
_PRERELEASE_ID = rf"(?:{_NUMBER}|[0-9]*[A-Za-z-][0-9A-Za-z-]*)"
_SEMVER_RE = re.compile(
    rf"v?(?P<major>{_NUMBER})\.(?P<minor>{_NUMBER})\.(?P<patch>{_NUMBER})"
    rf"(?:-{_PRERELEASE_ID}(?:\.{_PRERELEASE_ID})*)?"
    r"(?:\+[0-9A-Za-z-]+(?:\.[0-9A-Za-z-]+)*)?"
)

_FIX_TYPES = frozenset({"fix", "perf"})
_GROUP_TITLES = ("Breaking Changes", "Features", "Fixes", "Other Changes")


@dataclass(frozen=True)
class Commit:
    """One parsed commit message.

    ``type`` is lower-cased, and is ``None`` for a non-conventional commit,
    whose ``subject`` is then the whole first line.  ``scope`` is ``None`` when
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
    """The next version and its Markdown release notes."""

    version: str
    notes: str


def parse_commit(message: str) -> Commit:
    """Parse one full commit ``message`` (header, body and footers).

    A header that is not ``type(scope)!: subject`` yields a non-conventional
    commit instead of an error.  ``BREAKING CHANGE:`` (or ``BREAKING-CHANGE:``)
    counts only in the footer section, which starts at the first footer line
    that follows a blank line; it is honoured for non-conventional commits too.

    Raises ``TypeError`` if ``message`` is not a string and ``ValueError`` if
    it is blank.
    """
    if not isinstance(message, str):
        raise TypeError(f"commit message must be a string, got {type(message).__name__}")
    if not message.strip():
        raise ValueError("commit message must not be blank")
    header, *rest = message.strip().splitlines()
    header = header.strip()
    notes = _breaking_footers(rest)
    breaking = notes is not None
    match = _HEADER_RE.fullmatch(header)
    if match is None:
        return Commit(None, header, breaking=breaking, breaking_notes=notes or ())
    return Commit(
        type=match.group("type").lower(),
        subject=match.group("subject").strip(),
        scope=(match.group("scope") or "").strip() or None,
        breaking=breaking or match.group("bang") is not None,
        breaking_notes=notes or (),
    )


def next_version(base_version: str, commits: Iterable[Commit]) -> str:
    """Return the next ``MAJOR.MINOR.PATCH`` version after ``base_version``.

    See the module docstring for the bump rules.  A leading ``v`` and any
    pre-release or build metadata are accepted but dropped from the result.

    Raises ``ValueError`` if ``base_version`` is not a semantic version and
    ``TypeError`` if an item is not a :class:`Commit`.
    """
    match = _SEMVER_RE.fullmatch(base_version) if isinstance(base_version, str) else None
    if match is None:
        raise ValueError(f"not a semantic version: {base_version!r}")
    major, minor, patch = (int(match.group(part)) for part in ("major", "minor", "patch"))

    checked = _checked(commits)
    breaking = any(commit.breaking for commit in checked)
    if breaking and major > 0:
        return f"{major + 1}.0.0"
    if breaking or any(commit.type == "feat" for commit in checked):
        return f"{major}.{minor + 1}.0"
    if checked:
        return f"{major}.{minor}.{patch + 1}"
    return f"{major}.{minor}.{patch}"


def render_release_notes(version: str, commits: Iterable[Commit]) -> str:
    """Render Markdown release notes for ``version``.

    Commits are grouped under Breaking Changes, Features, Fixes (``fix`` and
    ``perf``) and Other Changes, in that order.  Each commit appears once,
    empty groups are omitted and input order is kept within a group.

    Raises ``ValueError`` for a blank version and ``TypeError`` if an item is
    not a :class:`Commit`.
    """
    if not isinstance(version, str) or not version.strip():
        raise ValueError("version must be a non-empty string")
    grouped: dict[str, list[Commit]] = {title: [] for title in _GROUP_TITLES}
    for commit in _checked(commits):
        grouped[_group(commit)].append(commit)

    lines = [f"## [{_one_line(version)}]", ""]
    if not any(grouped.values()):
        lines.append("_No notable changes._")
    for title in _GROUP_TITLES:
        if not grouped[title]:
            continue
        lines += [f"### {title}", ""]
        for commit in grouped[title]:
            lines += _render_commit(commit)
        lines.append("")
    return "\n".join(lines).rstrip("\n") + "\n"


def build_release(base_version: str, messages: Iterable[str]) -> Release:
    """Parse ``messages`` and return the next version with its release notes.

    Raises ``TypeError`` if ``messages`` is a single string or holds a
    non-string, and ``ValueError`` for a blank message or an invalid
    ``base_version``.
    """
    if isinstance(messages, str):
        raise TypeError("messages must be an iterable of strings, not a string")
    commits = [parse_commit(message) for message in messages]
    version = next_version(base_version, commits)
    return Release(version, render_release_notes(version, commits))


def _breaking_footers(lines: list[str]) -> tuple[str, ...] | None:
    """Return the breaking footer texts, or ``None`` if there is no such footer."""
    found = False
    notes: list[list[str]] = []
    current: list[str] | None = None
    in_footers = False
    previous_blank = False
    for raw in lines:
        line = raw.rstrip()
        is_footer = _FOOTER_RE.match(line) is not None
        in_footers = in_footers or (previous_blank and is_footer)
        previous_blank = not line
        if not in_footers:
            continue
        if is_footer:
            breaking = _BREAKING_RE.match(line)
            current = None
            if breaking is not None:
                found = True
                current = [breaking.group("value")]
                notes.append(current)
        elif current is not None:
            current.append(line)
    if not found:
        return None
    texts = (_one_line(" ".join(parts)) for parts in notes)
    return tuple(text for text in texts if text)


def _checked(commits: Iterable[Commit]) -> list[Commit]:
    checked = list(commits)
    for commit in checked:
        if not isinstance(commit, Commit):
            raise TypeError(f"expected Commit, got {type(commit).__name__}")
    return checked


def _group(commit: Commit) -> str:
    if commit.breaking:
        return "Breaking Changes"
    if commit.type == "feat":
        return "Features"
    if commit.type in _FIX_TYPES:
        return "Fixes"
    return "Other Changes"


def _render_commit(commit: Commit) -> list[str]:
    subject = _one_line(commit.subject)
    if commit.scope:
        subject = f"**{_one_line(commit.scope)}:** {subject}"
    return [f"- {subject}", *(f"  - {_one_line(note)}" for note in commit.breaking_notes)]


def _one_line(text: str) -> str:
    return " ".join(text.split())
