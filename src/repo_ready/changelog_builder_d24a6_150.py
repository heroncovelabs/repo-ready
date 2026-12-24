"""Build release notes and the next SemVer version from full commit messages.

``parse_commit`` reads a whole commit message (header, body, and footers) per
https://www.conventionalcommits.org/, ``next_version`` derives the next
semantic version, ``render_release_notes`` renders grouped Markdown, and
``build_release`` combines the three.

Version rules:

- From 1.0.0 on, a breaking change bumps major, a feature bumps minor, and any
  other commit bumps patch.
- Before 1.0.0, a breaking change bumps minor instead of major, so 1.0.0 is
  never reached automatically.  Other bumps are unchanged.
- A pre-release base such as ``1.0.0-rc.1`` is finalized to ``1.0.0`` when that
  release already covers the required bump.
- Without commits the base version is kept.

Output depends only on the arguments: no clock, environment, or git access.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass

__all__ = [
    "SECTION_TITLES",
    "Commit",
    "Release",
    "build_release",
    "next_version",
    "parse_commit",
    "parse_commits",
    "render_release_notes",
]

# Display order of the release note sections.
SECTION_TITLES = ("Breaking Changes", "Features", "Fixes", "Other Changes")

_HEADER_RE = re.compile(
    r"(?P<type>[A-Za-z][A-Za-z0-9_-]*)"
    r"(?:\((?P<scope>[^()]*)\))?"
    r"(?P<bang>!)?"
    r":[ \t]+(?P<subject>\S.*)"
)
# The breaking token is case-sensitive, unlike every other part of a message.
_BREAKING_FOOTER_RE = re.compile(r"BREAKING[ -]CHANGE:(?:[ \t]+(?P<note>.*))?")
_FOOTER_RE = re.compile(r"[A-Za-z][A-Za-z0-9-]*(?::[ \t]+|[ \t]+#)\S.*")

_PRERELEASE_ID = r"(?:0|[1-9][0-9]*|[0-9]*[A-Za-z-][0-9A-Za-z-]*)"
_SEMVER_RE = re.compile(
    r"v?(?P<version>"
    r"(?P<major>0|[1-9][0-9]*)\.(?P<minor>0|[1-9][0-9]*)\.(?P<patch>0|[1-9][0-9]*)"
    rf"(?:-(?P<prerelease>{_PRERELEASE_ID}(?:\.{_PRERELEASE_ID})*))?"
    r"(?:\+[0-9A-Za-z-]+(?:\.[0-9A-Za-z-]+)*)?"
    r")"
)


@dataclass(frozen=True)
class Commit:
    """One parsed commit message.

    ``type`` is lower-cased, or ``None`` for a non-conventional commit, whose
    ``subject`` is its whole first line.  ``breaking`` is true for a ``!``
    marker or a breaking footer; ``breaking_notes`` holds the footer texts.
    """

    type: str | None
    subject: str
    scope: str | None = None
    breaking: bool = False
    breaking_notes: tuple[str, ...] = ()

    @property
    def section(self) -> str:
        """Return the release note section this commit belongs to."""
        if self.breaking:
            return "Breaking Changes"
        if self.type == "feat":
            return "Features"
        if self.type == "fix":
            return "Fixes"
        return "Other Changes"


@dataclass(frozen=True)
class Release:
    """The computed version and its rendered Markdown notes."""

    version: str
    notes: str


def parse_commit(message: str) -> Commit:
    """Parse one full commit ``message``.

    Breaking footers are honoured on non-conventional commits too, so that a
    breaking change is never released as a patch.  Raises ``TypeError`` if
    ``message`` is not a string and ``ValueError`` if it is blank.
    """
    if not isinstance(message, str):
        raise TypeError(f"expected a commit message string, got {type(message).__name__}")
    lines = message.replace("\r\n", "\n").replace("\r", "\n").strip().split("\n")
    header = lines[0].strip()
    if not header:
        raise ValueError("commit message must not be blank")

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


def parse_commits(commits: Iterable[str | Commit]) -> list[Commit]:
    """Parse ``commits`` in input order, skipping blank messages.

    Already parsed :class:`Commit` values are passed through.  Raises
    ``TypeError`` for a bare string or for items of any other type.
    """
    if isinstance(commits, str):
        raise TypeError("expected an iterable of commits, got a single string")
    parsed: list[Commit] = []
    for commit in commits:
        if isinstance(commit, Commit):
            parsed.append(commit)
        elif not isinstance(commit, str) or commit.strip():
            parsed.append(parse_commit(commit))
    return parsed


def next_version(base_version: str, commits: Iterable[str | Commit]) -> str:
    """Return the version following ``base_version`` given ``commits``.

    See the module docstring for the bump rules.  A leading ``v`` is accepted
    and dropped.  Raises ``ValueError`` if ``base_version`` is not a semantic
    version.
    """
    match = _match_version(base_version)
    major, minor, patch = (int(match.group(part)) for part in ("major", "minor", "patch"))
    prerelease = match.group("prerelease") is not None

    sections = {commit.section for commit in parse_commits(commits)}
    if not sections:
        return match.group("version")
    if "Breaking Changes" in sections and major > 0:
        if not (prerelease and minor == patch == 0):
            major, minor, patch = major + 1, 0, 0
    elif "Breaking Changes" in sections or "Features" in sections:
        if not (prerelease and patch == 0):
            minor, patch = minor + 1, 0
    elif not prerelease:
        patch += 1
    return f"{major}.{minor}.{patch}"


def render_release_notes(version: str, commits: Iterable[str | Commit]) -> str:
    """Render Markdown release notes for ``version``.

    Sections follow :data:`SECTION_TITLES`, empty ones are omitted, and
    commits keep their input order within a section.  Each commit is listed
    once, with breaking footer texts nested below it.  Raises ``ValueError``
    if ``version`` is not a semantic version.
    """
    heading = _match_version(version).group("version")
    grouped: dict[str, list[Commit]] = {title: [] for title in SECTION_TITLES}
    for commit in parse_commits(commits):
        grouped[commit.section].append(commit)

    blocks = [f"## {heading}"]
    for title, members in grouped.items():
        if members:
            blocks.append(f"### {title}")
            blocks.append("\n".join(_render_commit(commit) for commit in members))
    if len(blocks) == 1:
        blocks.append("_No notable changes._")
    return "\n\n".join(blocks) + "\n"


def build_release(base_version: str, commits: Iterable[str | Commit]) -> Release:
    """Compute the next version and render its release notes."""
    parsed = parse_commits(commits)
    version = next_version(base_version, parsed)
    return Release(version=version, notes=render_release_notes(version, parsed))


def _match_version(version: str) -> re.Match[str]:
    match = _SEMVER_RE.fullmatch(version.strip()) if isinstance(version, str) else None
    if match is None:
        raise ValueError(f"not a semantic version: {version!r}")
    return match


def _breaking_footers(lines: list[str]) -> tuple[bool, tuple[str, ...]]:
    """Return whether a breaking footer exists, and the non-empty footer texts.

    A footer text continues over following lines until the next footer.
    """
    footers: list[list[str]] = []
    in_breaking = False
    for line in lines:
        match = _BREAKING_FOOTER_RE.fullmatch(line)
        if match is not None:
            footers.append([match.group("note") or ""])
            in_breaking = True
        elif _FOOTER_RE.fullmatch(line):
            in_breaking = False
        elif in_breaking:
            footers[-1].append(line)
    notes = (_one_line(" ".join(footer)) for footer in footers)
    return bool(footers), tuple(note for note in notes if note)


def _render_commit(commit: Commit) -> str:
    scope = f"**{_one_line(commit.scope)}:** " if commit.scope else ""
    lines = [f"- {scope}{_one_line(commit.subject)}"]
    lines += [f"  - {_one_line(note)}" for note in commit.breaking_notes]
    return "\n".join(lines)


def _one_line(text: str) -> str:
    return " ".join(text.split())
