"""Conventional Commits parser and SemVer changelog / next-version builder.

:func:`parse_commit` turns a full commit message into a :class:`Commit`,
:func:`next_version` derives the next semantic version from a base version and
a commit list, :func:`render_release_notes` renders grouped Markdown release
notes, and :func:`build_changelog` does all of it in one call.

Version rules (the highest matching rule wins):

============================  ==========  ==========
commits contain               ``>=1.0.0``  ``0.y.z``
============================  ==========  ==========
a breaking change             major       minor
a ``feat``                    minor       minor
any other commit              patch       patch
no commits                    none        none
============================  ==========  ==========

A ``0.y.z`` version is never promoted to ``1.0.0`` automatically.
Non-conventional commits are kept: they count as "any other commit" and are
listed under Other Changes.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass

# ``type(scope)!: subject`` per https://www.conventionalcommits.org/.
_HEADER_RE = re.compile(
    r"^(?P<type>[A-Za-z][A-Za-z0-9_-]*)"
    r"(?:\((?P<scope>[^()]*)\))?"
    r"(?P<bang>!)?"
    r":[ \t]+(?P<subject>\S.*)$"
)
# A git trailer style footer line: ``Token: value`` or ``Token #value``.
_FOOTER_RE = re.compile(r"^(?:BREAKING CHANGE|[A-Za-z][A-Za-z0-9-]*)(?::(?:[ \t]|$)| #)")
_BREAKING_RE = re.compile(r"^BREAKING[ -]CHANGE:(?:[ \t]+(?P<value>.*))?$")

_NUMBER = r"(?:0|[1-9][0-9]*)"
_PRE_ID = rf"(?:{_NUMBER}|[0-9]*[A-Za-z-][0-9A-Za-z-]*)"
_SEMVER_RE = re.compile(
    rf"v?(?P<major>{_NUMBER})\.(?P<minor>{_NUMBER})\.(?P<patch>{_NUMBER})"
    rf"(?:-{_PRE_ID}(?:\.{_PRE_ID})*)?"
    r"(?:\+[0-9A-Za-z-]+(?:\.[0-9A-Za-z-]+)*)?"
)

FEATURE_TYPES = frozenset({"feat"})
FIX_TYPES = frozenset({"fix", "perf"})

# Display order of the release note groups.
GROUP_TITLES = ("Breaking Changes", "Features", "Fixes", "Other Changes")


@dataclass(frozen=True)
class Commit:
    """One parsed commit message.

    ``type`` is lower-cased and is ``None`` for a non-conventional commit, in
    which case ``subject`` is the whole first line.  ``scope`` is ``None`` when
    absent or blank.  ``breaking_notes`` holds the text of each non-empty
    ``BREAKING CHANGE`` footer, in message order.
    """

    subject: str
    type: str | None = None
    scope: str | None = None
    breaking: bool = False
    breaking_notes: tuple[str, ...] = ()

    @property
    def conventional(self) -> bool:
        """Return whether the header followed the Conventional Commits form."""
        return self.type is not None

    @property
    def group(self) -> str:
        """Return the release note group title this commit belongs to."""
        if self.breaking:
            return "Breaking Changes"
        if self.type in FEATURE_TYPES:
            return "Features"
        if self.type in FIX_TYPES:
            return "Fixes"
        return "Other Changes"


@dataclass(frozen=True)
class Changelog:
    """The next version and the Markdown release notes for it."""

    version: str
    notes: str


def parse_commit(message: str) -> Commit:
    """Parse one full commit ``message`` (header, body and footers).

    A commit is breaking when the header has a ``!`` marker or a footer starts
    with ``BREAKING CHANGE:`` (or ``BREAKING-CHANGE:``).  As the specification
    requires, footers begin after a blank line, so the same words in the header
    paragraph or in body prose are ignored.  Footers are honoured even when the
    header is non-conventional, so a declared breaking change is not lost.

    Raises ``TypeError`` if ``message`` is not a string and ``ValueError`` if it
    is blank.
    """
    if not isinstance(message, str):
        raise TypeError(f"expected str, got {type(message).__name__}")
    lines = message.strip().splitlines()
    if not lines:
        raise ValueError("commit message must not be blank")
    header = lines[0].strip()
    footer_found, notes = _breaking_footers(lines[1:])
    match = _HEADER_RE.match(header)
    if match is None:
        return Commit(subject=header, breaking=footer_found, breaking_notes=notes)
    return Commit(
        subject=match.group("subject").strip(),
        type=match.group("type").lower(),
        scope=(match.group("scope") or "").strip() or None,
        breaking=footer_found or match.group("bang") is not None,
        breaking_notes=notes,
    )


def next_version(base_version: str, commits: Iterable[str | Commit]) -> str:
    """Return the ``MAJOR.MINOR.PATCH`` version that follows ``base_version``.

    ``commits`` holds raw messages or :class:`Commit` values; blank messages
    are ignored.  See the module docstring for the bump rules.  A leading ``v``
    and any pre-release or build metadata on ``base_version`` are accepted but
    dropped from the result.

    Raises ``ValueError`` if ``base_version`` is not a semantic version and
    ``TypeError`` if ``commits`` is a single string or holds other types.
    """
    match = _SEMVER_RE.fullmatch(base_version.strip()) if isinstance(base_version, str) else None
    if match is None:
        raise ValueError(f"not a semantic version: {base_version!r}")
    major, minor, patch = (int(match.group(part)) for part in ("major", "minor", "patch"))

    groups = {commit.group for commit in _coerce(commits)}
    if "Breaking Changes" in groups and major > 0:
        return f"{major + 1}.0.0"
    if "Breaking Changes" in groups or "Features" in groups:
        return f"{major}.{minor + 1}.0"
    if groups:
        return f"{major}.{minor}.{patch + 1}"
    return f"{major}.{minor}.{patch}"


def render_release_notes(version: str, commits: Iterable[str | Commit]) -> str:
    """Render Markdown release notes for ``version``.

    Groups appear as Breaking Changes, Features, Fixes, then Other Changes,
    with empty groups omitted and input order kept within a group.  Each commit
    is listed once; ``BREAKING CHANGE`` footer text is nested under its commit.

    Raises ``ValueError`` for a blank version and ``TypeError`` if ``commits``
    is a single string or holds other types.
    """
    if not isinstance(version, str) or not version.strip():
        raise ValueError("version must be a non-empty string")
    grouped: dict[str, list[Commit]] = {title: [] for title in GROUP_TITLES}
    for commit in _coerce(commits):
        grouped[commit.group].append(commit)

    lines = [f"## {_one_line(version)}", ""]
    if not any(grouped.values()):
        lines.append("_No notable changes._")
    for title in GROUP_TITLES:
        if not grouped[title]:
            continue
        lines += [f"### {title}", ""]
        for commit in grouped[title]:
            lines += _render_commit(commit)
        lines.append("")
    return "\n".join(lines).rstrip("\n") + "\n"


def build_changelog(base_version: str, commits: Iterable[str | Commit]) -> Changelog:
    """Compute the next version and render its release notes.

    Raises the same errors as :func:`next_version`.
    """
    parsed = _coerce(commits)
    version = next_version(base_version, parsed)
    return Changelog(version=version, notes=render_release_notes(version, parsed))


def _coerce(commits: Iterable[str | Commit]) -> list[Commit]:
    if isinstance(commits, str):
        raise TypeError("commits must be an iterable of messages, not a single string")
    parsed: list[Commit] = []
    for item in commits:
        if isinstance(item, Commit):
            parsed.append(item)
        elif not isinstance(item, str) or item.strip():
            parsed.append(parse_commit(item))
    return parsed


def _breaking_footers(lines: list[str]) -> tuple[bool, tuple[str, ...]]:
    """Return whether a breaking footer exists, and the footer texts."""
    found = False
    notes: list[list[str]] = []
    in_footers = False
    collecting = False
    previous_blank = False
    for line in lines:
        if not in_footers:
            in_footers = previous_blank and _FOOTER_RE.match(line) is not None
            previous_blank = not line.strip()
            if not in_footers:
                continue
        breaking = _BREAKING_RE.match(line)
        if breaking is not None:
            found = collecting = True
            notes.append([breaking.group("value") or ""])
        elif _FOOTER_RE.match(line):
            collecting = False
        elif collecting:
            notes[-1].append(line)
    texts = (_one_line(" ".join(parts)) for parts in notes)
    return found, tuple(text for text in texts if text)


def _render_commit(commit: Commit) -> list[str]:
    subject = _one_line(commit.subject)
    prefix = f"**{_one_line(commit.scope)}:** " if commit.scope else ""
    notes = [f"  - {_one_line(note)}" for note in commit.breaking_notes]
    return [f"- {prefix}{subject}", *notes]


def _one_line(text: str) -> str:
    return " ".join(text.split())
