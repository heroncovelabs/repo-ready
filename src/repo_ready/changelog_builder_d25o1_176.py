"""Conventional Commits parser and SemVer changelog/next-version builder.

``parse_commit`` turns a full commit message into a :class:`ParsedCommit`,
``next_version`` derives the next semantic version from a base version and a
commit list, ``render_release_notes`` renders grouped Markdown, and
``build_changelog`` does both at once.  Every function is deterministic:
entries keep their input order within a group.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass

# ``type(scope)!: subject`` per https://www.conventionalcommits.org/.
_HEADER_RE = re.compile(
    r"(?P<type>[A-Za-z][A-Za-z0-9_-]*)"
    r"(?:\((?P<scope>[^()]*)\))?"
    r"(?P<bang>!)?"
    r":[ \t]+(?P<subject>\S.*)"
)
_BREAKING_RE = re.compile(r"BREAKING[ -]CHANGE:(?:[ \t]+|$)(?P<value>.*)")
# Any footer: ``Token: value`` or ``Token #value``.
_FOOTER_RE = re.compile(r"(?:BREAKING CHANGE|[A-Za-z][A-Za-z0-9-]*)(?::(?:[ \t]|$)| #)")
_SEMVER_RE = re.compile(
    r"v?(?P<major>0|[1-9][0-9]*)\.(?P<minor>0|[1-9][0-9]*)\.(?P<patch>0|[1-9][0-9]*)"
    r"(?:-[0-9A-Za-z.-]+)?(?:\+[0-9A-Za-z.-]+)?"
)

# Display order of the release note groups.
GROUP_TITLES = ("Breaking Changes", "Features", "Fixes", "Other Changes")


@dataclass(frozen=True)
class ParsedCommit:
    """One parsed commit message.

    ``type`` is lower-cased, and ``None`` for a non-conventional commit, whose
    ``subject`` is then its whole first line.  ``scope`` is ``None`` when absent
    or blank.  ``breaking_notes`` holds the text of each ``BREAKING CHANGE``
    footer.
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
        if self.type in ("fix", "perf"):
            return "Fixes"
        return "Other Changes"


@dataclass(frozen=True)
class Changelog:
    """The next version together with its rendered release notes."""

    version: str
    notes: str


def parse_commit(message: str) -> ParsedCommit:
    """Parse one full commit ``message`` (header, body and footers).

    A header that is not ``type(scope)!: subject`` yields a non-conventional
    commit rather than an error.  A commit is breaking if the header has ``!``
    or the message has a ``BREAKING CHANGE:`` (or ``BREAKING-CHANGE:``) footer.

    Raises ``TypeError`` if ``message`` is not a string and ``ValueError`` if it
    is blank.
    """
    if not isinstance(message, str):
        raise TypeError(f"commit message must be a str, got {type(message).__name__}")
    if not message.strip():
        raise ValueError("commit message must not be blank")
    lines = message.strip().splitlines()
    header = lines[0].strip()
    has_footer, notes = _breaking_footers(lines[1:])
    match = _HEADER_RE.fullmatch(header)
    if match is None:
        return ParsedCommit(
            type=None, subject=header, breaking=has_footer, breaking_notes=notes
        )
    return ParsedCommit(
        type=match.group("type").lower(),
        subject=match.group("subject").strip(),
        scope=(match.group("scope") or "").strip() or None,
        breaking=has_footer or match.group("bang") is not None,
        breaking_notes=notes,
    )


def next_version(base_version: str, commits: Iterable[str | ParsedCommit]) -> str:
    """Return the next ``MAJOR.MINOR.PATCH`` version after ``base_version``.

    From 1.0.0 on, a breaking commit bumps major, else a feature bumps minor,
    else any commit bumps patch.  Before 1.0.0 (major 0), breaking changes and
    features both bump minor and anything else bumps patch, so 1.0.0 is never
    reached automatically.  With no commits the version is not bumped.  A
    leading ``v`` and pre-release or build metadata are accepted but dropped.

    Raises ``ValueError`` for an invalid version or blank message and
    ``TypeError`` for a wrongly typed commit list or item.
    """
    match = (
        _SEMVER_RE.fullmatch(base_version.strip())
        if isinstance(base_version, str)
        else None
    )
    if match is None:
        raise ValueError(f"not a semantic version: {base_version!r}")
    major, minor, patch = (int(match.group(part)) for part in ("major", "minor", "patch"))

    groups = {commit.group for commit in _parsed(commits)}
    if "Breaking Changes" in groups and major > 0:
        return f"{major + 1}.0.0"
    if "Breaking Changes" in groups or "Features" in groups:
        return f"{major}.{minor + 1}.0"
    if groups:
        return f"{major}.{minor}.{patch + 1}"
    return f"{major}.{minor}.{patch}"


def render_release_notes(version: str, commits: Iterable[str | ParsedCommit]) -> str:
    """Render Markdown release notes for ``version``.

    Groups appear as Breaking Changes, Features, Fixes, then Other Changes
    (empty groups omitted).  Breaking footer text is nested under its commit.

    Raises ``ValueError`` for a blank version or message and ``TypeError`` for
    a wrongly typed commit list or item.
    """
    if not isinstance(version, str) or not version.strip():
        raise ValueError("version must be a non-empty string")
    parsed = _parsed(commits)

    lines = [f"## {_one_line(version)}", ""]
    if not parsed:
        lines.append("_No notable changes._")
    for title in GROUP_TITLES:
        members = [commit for commit in parsed if commit.group == title]
        if not members:
            continue
        lines += [f"### {title}", ""]
        for commit in members:
            lines += _render_commit(commit)
        lines.append("")
    return "\n".join(lines).rstrip("\n") + "\n"


def build_changelog(base_version: str, commits: Iterable[str | ParsedCommit]) -> Changelog:
    """Compute the next version and render its release notes.

    Raises the same errors as :func:`next_version`.
    """
    parsed = _parsed(commits)
    version = next_version(base_version, parsed)
    return Changelog(version=version, notes=render_release_notes(version, parsed))


def _breaking_footers(lines: list[str]) -> tuple[bool, tuple[str, ...]]:
    """Return whether ``lines`` hold a breaking footer, and the footer texts.

    Footers begin at the first footer-like line that follows a blank line, so
    ``BREAKING CHANGE:`` inside a body paragraph is not a footer.
    """
    notes: list[list[str]] = []
    in_footers = False
    in_breaking = False
    previous_blank = False
    for line in lines:
        text = line.rstrip()
        if (in_footers or previous_blank) and _FOOTER_RE.match(text):
            in_footers = True
            match = _BREAKING_RE.match(text)
            in_breaking = match is not None
            if match is not None:
                notes.append([match.group("value")])
        elif in_breaking:
            notes[-1].append(text)
        previous_blank = not text
    joined = (_one_line(" ".join(note)) for note in notes)
    return bool(notes), tuple(note for note in joined if note)


def _parsed(commits: Iterable[str | ParsedCommit]) -> list[ParsedCommit]:
    if isinstance(commits, str):
        raise TypeError("commits must be an iterable of commits, not a single str")
    return [
        commit if isinstance(commit, ParsedCommit) else parse_commit(commit)
        for commit in commits
    ]


def _render_commit(commit: ParsedCommit) -> list[str]:
    subject = _one_line(commit.subject)
    if commit.scope:
        subject = f"**{_one_line(commit.scope)}:** {subject}"
    return [f"- {subject}"] + [f"  - {_one_line(note)}" for note in commit.breaking_notes]


def _one_line(text: str) -> str:
    return " ".join(text.split())
