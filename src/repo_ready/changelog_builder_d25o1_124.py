"""Conventional Commits parser with SemVer and changelog builder.

``parse_commit`` turns a full commit message into a :class:`ParsedCommit`,
``next_version`` derives the next semantic version from a base version and a
list of commits, ``render_release_notes`` renders grouped Markdown, and
``build_release`` does both of the latter at once.

Version bump rules (the highest applicable one wins):

========================  ==========  ==========
commits contain           base >= 1   base 0.x
========================  ==========  ==========
a breaking change         major       minor
a ``feat``                minor       minor
any other commit          patch       patch
no commits                unchanged   unchanged
========================  ==========  ==========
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
    "render_release_notes",
]

# ``type(scope)!: subject`` per https://www.conventionalcommits.org/.
_HEADER_RE = re.compile(
    r"(?P<type>[A-Za-z][A-Za-z0-9_-]*)"
    r"(?:\((?P<scope>[^()]*)\))?"
    r"(?P<bang>!)?"
    r":[ \t]+(?P<subject>\S.*)"
)
# A footer is ``Token: value`` or ``Token #value``.
_FOOTER_RE = re.compile(
    r"(?P<token>BREAKING CHANGE|BREAKING-CHANGE|[A-Za-z][A-Za-z0-9-]*)"
    r"(?::(?=[ \t]|$)|[ \t](?=#))"
    r"(?P<value>.*)"
)
_BREAKING_TOKENS = frozenset({"BREAKING CHANGE", "BREAKING-CHANGE"})
_NUMBER = r"(?:0|[1-9][0-9]*)"
_SEMVER_RE = re.compile(
    rf"v?(?P<major>{_NUMBER})\.(?P<minor>{_NUMBER})\.(?P<patch>{_NUMBER})"
    r"(?:-[0-9A-Za-z.-]+)?(?:\+[0-9A-Za-z.-]+)?"
)

# Display order of the release note groups.
_GROUP_TITLES = ("Breaking Changes", "Features", "Fixes", "Other Changes")


@dataclass(frozen=True)
class ParsedCommit:
    """One parsed commit message.

    ``type`` is lower-cased and is ``None`` for a non-conventional commit, in
    which case ``subject`` is the whole first line.  ``scope`` is ``None`` when
    absent or blank.  ``breaking`` is true for a ``!`` marker or a
    ``BREAKING CHANGE`` footer; ``breaking_notes`` holds the footer texts.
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


@dataclass(frozen=True)
class Release:
    """The next version and its Markdown release notes."""

    version: str
    notes: str


def parse_commit(message: str) -> ParsedCommit:
    """Parse a full commit ``message`` (header, body and footers).

    A non-conventional header does not raise; a ``BREAKING CHANGE`` footer is
    honoured for such commits too.

    Raises ``TypeError`` if ``message`` is not a string and ``ValueError`` if
    it is blank.
    """
    if not isinstance(message, str):
        raise TypeError(f"commit message must be a string, got {type(message).__name__}")
    if not message.strip():
        raise ValueError("commit message must not be blank")

    header, *rest = message.strip().splitlines()
    header = header.strip()
    found, notes = _breaking_footers(rest)

    match = _HEADER_RE.fullmatch(header)
    if match is None:
        return ParsedCommit(subject=header, breaking=found, breaking_notes=notes)
    return ParsedCommit(
        subject=match.group("subject").strip(),
        type=match.group("type").lower(),
        scope=(match.group("scope") or "").strip() or None,
        breaking=found or match.group("bang") is not None,
        breaking_notes=notes,
    )


def next_version(base_version: str, commits: Iterable[str | ParsedCommit]) -> str:
    """Return the ``MAJOR.MINOR.PATCH`` version following ``base_version``.

    ``commits`` holds raw messages and/or :class:`ParsedCommit` values.  A
    leading ``v`` and any pre-release or build metadata on ``base_version`` are
    accepted but dropped from the result.  See the module docstring for the
    bump rules; a 0.x version is never promoted to 1.0.0.

    Raises ``ValueError`` for an invalid version or blank message and
    ``TypeError`` for wrongly typed input.
    """
    if not isinstance(base_version, str):
        raise TypeError(f"version must be a string, got {type(base_version).__name__}")
    match = _SEMVER_RE.fullmatch(base_version)
    if match is None:
        raise ValueError(f"not a semantic version: {base_version!r}")
    major, minor, patch = (int(match.group(part)) for part in ("major", "minor", "patch"))

    parsed = _parse_all(commits)
    breaking = any(commit.breaking for commit in parsed)
    if breaking and major > 0:
        return f"{major + 1}.0.0"
    if breaking or any(commit.type == "feat" for commit in parsed):
        return f"{major}.{minor + 1}.0"
    if parsed:
        return f"{major}.{minor}.{patch + 1}"
    return f"{major}.{minor}.{patch}"


def render_release_notes(version: str, commits: Iterable[str | ParsedCommit]) -> str:
    """Render Markdown release notes for ``version``.

    Groups appear as Breaking Changes, Features, Fixes, then Other Changes;
    empty groups are omitted and input order is kept within a group.  Each
    commit is listed once; breaking footer texts are nested under it.

    Raises ``ValueError`` for a blank version or message and ``TypeError`` for
    wrongly typed input.
    """
    if not isinstance(version, str):
        raise TypeError(f"version must be a string, got {type(version).__name__}")
    if not version.strip():
        raise ValueError("version must not be blank")

    grouped: dict[str, list[ParsedCommit]] = {title: [] for title in _GROUP_TITLES}
    for commit in _parse_all(commits):
        grouped[_group(commit)].append(commit)

    lines = [f"## {_one_line(version)}", ""]
    if not any(grouped.values()):
        lines.append("_No changes._")
    for title, entries in grouped.items():
        if not entries:
            continue
        lines += [f"### {title}", ""]
        for commit in entries:
            prefix = f"**{_one_line(commit.scope)}:** " if commit.scope else ""
            lines.append(f"- {prefix}{_one_line(commit.subject)}")
            lines += [f"  - {note}" for note in commit.breaking_notes]
        lines.append("")
    return "\n".join(lines).rstrip("\n") + "\n"


def build_release(base_version: str, commits: Iterable[str | ParsedCommit]) -> Release:
    """Return the next version after ``base_version`` with its release notes.

    Raises the same errors as :func:`next_version`.
    """
    parsed = _parse_all(commits)
    version = next_version(base_version, parsed)
    return Release(version=version, notes=render_release_notes(version, parsed))


def _breaking_footers(lines: list[str]) -> tuple[bool, tuple[str, ...]]:
    """Scan the lines after the header for breaking change footers.

    The footer section starts at the first footer line preceded by a blank
    line.  A footer value runs until the next footer line.
    """
    found = False
    footers: list[list[str]] = []  # one [token, value line, ...] per footer
    previous_blank = False
    for line in lines:
        match = _FOOTER_RE.match(line)
        if match and (footers or previous_blank):
            found = found or match.group("token") in _BREAKING_TOKENS
            footers.append([match.group("token"), match.group("value")])
        elif footers:
            footers[-1].append(line)
        previous_blank = not line.strip()

    notes = (_one_line(" ".join(f[1:])) for f in footers if f[0] in _BREAKING_TOKENS)
    return found, tuple(note for note in notes if note)


def _parse_all(commits: Iterable[str | ParsedCommit]) -> list[ParsedCommit]:
    if isinstance(commits, str):
        raise TypeError("commits must be an iterable of commits, not a single string")
    return [c if isinstance(c, ParsedCommit) else parse_commit(c) for c in commits]


def _group(commit: ParsedCommit) -> str:
    if commit.breaking:
        return "Breaking Changes"
    if commit.type == "feat":
        return "Features"
    if commit.type == "fix":
        return "Fixes"
    return "Other Changes"


def _one_line(text: str) -> str:
    return " ".join(text.split())
