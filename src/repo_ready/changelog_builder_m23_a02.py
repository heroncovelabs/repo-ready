"""Conventional Commits parser and SemVer changelog / next-version builder.

``parse_commit`` turns a full commit message into a :class:`Commit`,
``next_version`` computes the following semantic version, and
``render_release_notes`` renders Markdown notes grouped into Breaking Changes,
Features, Fixes, and Other Changes.  ``build_changelog`` does all three.

Version bump rules:

==================  ===========  =====
Highest change      1.x and up   0.x
==================  ===========  =====
breaking            major        minor
feature (``feat``)  minor        minor
any other commit    patch        patch
no commits          none         none
==================  ===========  =====

A 0.x version is never promoted to 1.0.0 automatically.  Messages that do not
follow Conventional Commits are kept, listed under Other Changes, and count as
"any other commit".

Pure standard library; no network, clock, or randomness.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass

__all__ = [
    "Commit",
    "Release",
    "build_changelog",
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
# The breaking-change token must be upper case; ``BREAKING-CHANGE`` is a synonym.
_BREAKING_RE = re.compile(r"BREAKING[ -]CHANGE(?::(?=[ \t]|$)| #)(?P<value>.*)")
# Any footer (``Token: value`` or ``Token #value``) ends the previous footer.
_FOOTER_RE = re.compile(r"(?:BREAKING CHANGE|[A-Za-z0-9-]+)(?::(?:[ \t]|$)| #)")
_SEMVER_RE = re.compile(
    r"v?(?P<major>0|[1-9][0-9]*)\.(?P<minor>0|[1-9][0-9]*)\.(?P<patch>0|[1-9][0-9]*)"
    r"(?:-[0-9A-Za-z.-]+)?(?:\+[0-9A-Za-z.-]+)?"
)

_FEATURE_TYPES = frozenset({"feat"})
_FIX_TYPES = frozenset({"fix", "perf"})

# Display order of the release-note groups.
_GROUP_TITLES = ("Breaking Changes", "Features", "Fixes", "Other Changes")


@dataclass(frozen=True)
class Commit:
    """One parsed commit message.

    ``type`` is lower-cased, and is ``None`` for a non-conventional message, in
    which case ``subject`` is the whole first line.  ``scope`` is ``None`` when
    absent or blank.  ``breaking`` is true for a ``!`` marker or a
    ``BREAKING CHANGE`` footer; ``breaking_notes`` holds the footer texts.
    """

    type: str | None
    subject: str
    scope: str | None = None
    breaking: bool = False
    breaking_notes: tuple[str, ...] = ()

    @property
    def conventional(self) -> bool:
        """Return whether the header followed Conventional Commits."""
        return self.type is not None

    @property
    def group(self) -> str:
        """Return the release-note group title this commit belongs to."""
        if self.breaking:
            return "Breaking Changes"
        if self.type in _FEATURE_TYPES:
            return "Features"
        if self.type in _FIX_TYPES:
            return "Fixes"
        return "Other Changes"


@dataclass(frozen=True)
class Release:
    """The next version and its Markdown release notes."""

    version: str
    notes: str


def parse_commit(message: str) -> Commit:
    """Parse one full commit ``message`` (header, body, and footers).

    Footers are only recognised after a blank line.  A footer value may span
    several lines and ends at the next footer; its whitespace is collapsed.
    Raises ``TypeError`` if ``message`` is not a string.
    """
    if not isinstance(message, str):
        raise TypeError(f"expected str, got {type(message).__name__}")
    lines = message.strip().splitlines() or [""]
    header = lines[0].strip()
    has_footer, notes = _breaking_footers(lines[1:])
    match = _HEADER_RE.fullmatch(header)
    if match is None:
        return Commit(None, header, breaking=has_footer, breaking_notes=notes)
    return Commit(
        type=match.group("type").lower(),
        subject=match.group("subject").strip(),
        scope=(match.group("scope") or "").strip() or None,
        breaking=has_footer or match.group("bang") is not None,
        breaking_notes=notes,
    )


def next_version(base_version: str, commits: Iterable[str | Commit]) -> str:
    """Return the ``MAJOR.MINOR.PATCH`` version following ``base_version``.

    See the module docstring for the bump rules.  A leading ``v`` and any
    pre-release or build metadata are accepted but dropped from the result.

    Raises ``ValueError`` if ``base_version`` is not a semantic version and
    ``TypeError`` if ``commits`` is a single string or holds an item that is
    neither a string nor a :class:`Commit`.
    """
    match = (
        _SEMVER_RE.fullmatch(base_version.strip()) if isinstance(base_version, str) else None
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


def render_release_notes(version: str, commits: Iterable[str | Commit]) -> str:
    """Render Markdown release notes for ``version``.

    Groups appear as Breaking Changes, Features, Fixes, then Other Changes;
    empty groups are omitted and commits keep their input order within a group.
    Breaking-change footer texts are nested below their commit.

    Raises ``ValueError`` for a blank version and ``TypeError`` as described in
    :func:`next_version`.
    """
    if not isinstance(version, str) or not version.strip():
        raise ValueError("version must be a non-empty string")
    grouped: dict[str, list[Commit]] = {title: [] for title in _GROUP_TITLES}
    for commit in _parsed(commits):
        grouped[commit.group].append(commit)

    lines = [f"## {_one_line(version)}", ""]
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


def build_changelog(base_version: str, commits: Iterable[str | Commit]) -> Release:
    """Compute the next version and render its release notes.

    ``commits`` may be any iterable, including a one-shot generator.  Raises the
    same errors as :func:`next_version`.
    """
    parsed = _parsed(commits)
    version = next_version(base_version, parsed)
    return Release(version=version, notes=render_release_notes(version, parsed))


def _breaking_footers(lines: list[str]) -> tuple[bool, tuple[str, ...]]:
    """Return whether a breaking footer exists, and the non-empty footer texts."""
    found = False
    after_blank = False
    footers: list[list[str]] = []
    current: list[str] | None = None
    for line in lines:
        if not line.strip():
            after_blank = True
            continue
        match = _BREAKING_RE.match(line) if after_blank else None
        if match is not None:
            found = True
            current = [match.group("value")]
            footers.append(current)
        elif _FOOTER_RE.match(line):
            current = None
        elif current is not None:
            current.append(line)
    notes = (_one_line(" ".join(parts)) for parts in footers)
    return found, tuple(note for note in notes if note)


def _parsed(commits: Iterable[str | Commit]) -> list[Commit]:
    if isinstance(commits, str):
        raise TypeError("commits must be an iterable of messages, not a single str")
    return [item if isinstance(item, Commit) else parse_commit(item) for item in commits]


def _render_commit(commit: Commit) -> list[str]:
    subject = _one_line(commit.subject) or "(no subject)"
    if commit.scope:
        subject = f"**{_one_line(commit.scope)}:** {subject}"
    return [f"- {subject}"] + [f"  - {_one_line(note)}" for note in commit.breaking_notes]


def _one_line(text: str) -> str:
    return " ".join(text.split())
