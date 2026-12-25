"""Conventional Commits parser and SemVer changelog / next-version builder.

``parse_commit`` turns a full commit message into a :class:`ParsedCommit`,
``next_version`` derives the next semantic version from a base version and a
commit list, ``render_release_notes`` renders grouped Markdown, and
``build_release`` does the last two together.

Version rules:

- From ``1.0.0`` on: a breaking change bumps major, otherwise a ``feat`` bumps
  minor, otherwise any other commit (including non-conventional ones) bumps
  patch.
- Before ``1.0.0`` (``0.x``): a breaking change or a ``feat`` bumps minor, any
  other commit bumps patch.  The major version never leaves ``0``
  automatically.
- With no commits the base ``MAJOR.MINOR.PATCH`` is kept.

Pure standard library; no clock, network or randomness.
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
# ``Token: value`` or ``Token #value``; BREAKING CHANGE is the only spaced token.
_FOOTER_RE = re.compile(
    r"(?P<token>BREAKING CHANGE|[A-Za-z][A-Za-z0-9-]*)(?::(?:[ \t]+|$)| #)(?P<value>.*)"
)
_BREAKING_TOKENS = frozenset({"BREAKING CHANGE", "BREAKING-CHANGE"})

_IDENTIFIER = r"(?:0|[1-9][0-9]*|[0-9]*[A-Za-z-][0-9A-Za-z-]*)"
_SEMVER_RE = re.compile(
    r"v?(?P<major>0|[1-9][0-9]*)\.(?P<minor>0|[1-9][0-9]*)\.(?P<patch>0|[1-9][0-9]*)"
    rf"(?:-{_IDENTIFIER}(?:\.{_IDENTIFIER})*)?"
    r"(?:\+[0-9A-Za-z-]+(?:\.[0-9A-Za-z-]+)*)?"
)

# Section titles in display order.
_SECTIONS = ("Breaking Changes", "Features", "Fixes", "Other Changes")


@dataclass(frozen=True)
class ParsedCommit:
    """One parsed commit message.

    For a Conventional Commit, ``type`` is lower-cased and ``scope`` is
    ``None`` when absent or blank.  A non-conventional commit has ``type``
    ``None``, its first line as ``subject`` and is never breaking.
    ``breaking_changes`` holds the text of each ``BREAKING CHANGE`` footer.
    """

    type: str | None
    subject: str
    scope: str | None = None
    breaking: bool = False
    breaking_changes: tuple[str, ...] = ()

    @property
    def conventional(self) -> bool:
        """Return whether the header followed the Conventional Commits form."""
        return self.type is not None


@dataclass(frozen=True)
class Release:
    """The next version together with its rendered release notes."""

    version: str
    notes: str
    commits: tuple[ParsedCommit, ...]


def parse_commit(message: str) -> ParsedCommit:
    """Parse one full commit ``message`` (header, body and footers).

    ``BREAKING CHANGE:`` / ``BREAKING-CHANGE:`` footers must be upper-case and
    sit in the footer section, which starts at the first footer line that
    follows a blank line.

    Raises ``TypeError`` if ``message`` is not a string and ``ValueError`` if
    it is blank.
    """
    if not isinstance(message, str):
        raise TypeError(f"commit message must be str, got {type(message).__name__}")
    lines = message.strip().splitlines()
    if not lines:
        raise ValueError("commit message must not be blank")

    header = lines[0].strip()
    match = _HEADER_RE.fullmatch(header)
    if match is None:
        return ParsedCommit(type=None, subject=header)

    breaking_changes = _breaking_footers(lines[1:])
    return ParsedCommit(
        type=match.group("type").lower(),
        subject=match.group("subject").strip(),
        scope=(match.group("scope") or "").strip() or None,
        breaking=match.group("bang") is not None or bool(breaking_changes),
        breaking_changes=breaking_changes,
    )


def next_version(base_version: str, commits: Iterable[str | ParsedCommit]) -> str:
    """Return the ``MAJOR.MINOR.PATCH`` version following ``base_version``.

    ``commits`` may mix raw messages and :class:`ParsedCommit` values.  A
    leading ``v``, pre-release and build metadata are accepted on the base
    version but dropped from the result.

    Raises ``ValueError`` for an invalid version or blank message and
    ``TypeError`` for a wrongly typed commit list or item.
    """
    major, minor, patch = _parse_version(base_version)
    parsed = _parse_all(commits)

    breaking = any(commit.breaking for commit in parsed)
    feature = any(commit.type == "feat" for commit in parsed)
    if breaking and major > 0:
        return f"{major + 1}.0.0"
    if breaking or feature:
        return f"{major}.{minor + 1}.0"
    if parsed:
        return f"{major}.{minor}.{patch + 1}"
    return f"{major}.{minor}.{patch}"


def render_release_notes(version: str, commits: Iterable[str | ParsedCommit]) -> str:
    """Render Markdown release notes for ``version``.

    Sections appear as Breaking Changes, Features, Fixes, Other Changes, with
    empty ones omitted.  Each commit is listed once, in input order within its
    section; ``BREAKING CHANGE`` texts are nested under their commit.

    Raises ``ValueError`` for an invalid version or blank message and
    ``TypeError`` for a wrongly typed commit list or item.
    """
    major, minor, patch = _parse_version(version)
    title = version.strip().removeprefix("v")

    sections: dict[str, list[str]] = {name: [] for name in _SECTIONS}
    for commit in _parse_all(commits):
        sections[_section(commit)].extend(_render_commit(commit))

    lines = [f"## {title}", ""]
    if not any(sections.values()):
        lines.append("_No notable changes._")
    for name, entries in sections.items():
        if entries:
            lines += [f"### {name}", "", *entries, ""]
    return "\n".join(lines).rstrip("\n") + "\n"


def build_release(base_version: str, commits: Iterable[str | ParsedCommit]) -> Release:
    """Compute the next version and render its notes from one commit list.

    Raises the same errors as :func:`next_version`.
    """
    parsed = _parse_all(commits)
    version = next_version(base_version, parsed)
    return Release(version, render_release_notes(version, parsed), parsed)


def _breaking_footers(lines: list[str]) -> tuple[str, ...]:
    """Return the breaking-change texts from the lines following the header."""
    footers: list[tuple[str, list[str]]] = []
    previous_blank = False
    for line in lines:
        match = _FOOTER_RE.fullmatch(line.rstrip())
        if match and (footers or previous_blank):
            footers.append((match.group("token"), [match.group("value")]))
        elif footers:
            footers[-1][1].append(line)
        previous_blank = not line.strip()

    texts = (
        _one_line(" ".join(value)) for token, value in footers if token in _BREAKING_TOKENS
    )
    return tuple(text for text in texts if text)


def _parse_version(version: str) -> tuple[int, int, int]:
    match = _SEMVER_RE.fullmatch(version.strip()) if isinstance(version, str) else None
    if match is None:
        raise ValueError(f"not a semantic version: {version!r}")
    major, minor, patch = (int(match.group(part)) for part in ("major", "minor", "patch"))
    return major, minor, patch


def _parse_all(commits: Iterable[str | ParsedCommit]) -> tuple[ParsedCommit, ...]:
    # A bare string is iterable, but would be read as one commit per character.
    if isinstance(commits, str):
        raise TypeError("commits must be an iterable of commits, not a single str")
    return tuple(
        commit if isinstance(commit, ParsedCommit) else parse_commit(commit)
        for commit in commits
    )


def _section(commit: ParsedCommit) -> str:
    if commit.breaking:
        return "Breaking Changes"
    if commit.type == "feat":
        return "Features"
    if commit.type == "fix":
        return "Fixes"
    return "Other Changes"


def _render_commit(commit: ParsedCommit) -> list[str]:
    scope = f"**{_one_line(commit.scope)}:** " if commit.scope else ""
    lines = [f"- {scope}{_one_line(commit.subject)}"]
    lines += [f"  - {_one_line(text)}" for text in commit.breaking_changes]
    return lines


def _one_line(text: str) -> str:
    return " ".join(text.split())
