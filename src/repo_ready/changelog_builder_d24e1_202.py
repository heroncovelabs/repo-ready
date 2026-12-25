"""Parse Conventional Commits and build SemVer release notes.

Pure standard library.  :func:`parse_commit` turns one commit message into a
:class:`Commit`; :func:`compute_bump` and :func:`next_version` derive the next
SemVer version from a base version and a list of commits; and
:func:`render_release_notes` renders grouped Markdown.  :func:`build_release`
chains all three for raw commit messages.

Bump rules (``X.Y.Z`` with ``X >= 1``):

- any breaking change (``!`` after the type/scope or a ``BREAKING CHANGE:`` /
  ``BREAKING-CHANGE:`` footer) bumps the major version;
- otherwise any ``feat`` bumps the minor version;
- otherwise any ``fix`` or ``perf`` bumps the patch version;
- otherwise (only other types or non-conventional commits) there is no bump.

Before 1.0.0 (``0.Y.Z``) the public API is not yet stable, so every level
shifts down by one: breaking changes bump the minor version and features bump
the patch version.  A release never leaves 0.x on its own.

Release notes group commits into :data:`SECTIONS` in that order; a breaking
commit is listed only under breaking changes.  Within a section entries are
sorted by type, scope and subject, so the same commits always render the same
Markdown regardless of input order.  Empty sections are omitted.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass

__all__ = [
    "MAJOR",
    "MINOR",
    "PATCH",
    "SECTIONS",
    "Commit",
    "Release",
    "build_release",
    "compute_bump",
    "next_version",
    "parse_commit",
    "render_release_notes",
]

#: Bump levels returned by :func:`compute_bump`.
MAJOR = "major"
MINOR = "minor"
PATCH = "patch"

#: Release notes section titles, in render order.
BREAKING_SECTION = "Breaking Changes"
FEATURES_SECTION = "Features"
FIXES_SECTION = "Bug Fixes"
OTHER_SECTION = "Other Changes"
SECTIONS: tuple[str, ...] = (BREAKING_SECTION, FEATURES_SECTION, FIXES_SECTION, OTHER_SECTION)

_PATCH_TYPES = frozenset({"fix", "perf"})

_HEADER_RE = re.compile(
    r"^(?P<type>[A-Za-z][A-Za-z0-9_-]*)"
    r"(?:\((?P<scope>[^()\s][^()]*)\))?"
    r"(?P<bang>!)?: (?P<subject>\S.*)$"
)
_BREAKING_FOOTER_RE = re.compile(r"^BREAKING[ -]CHANGE: (?P<note>\S.*)$")
_FOOTER_TOKEN_RE = re.compile(r"^(?:[A-Za-z0-9-]+|BREAKING CHANGE)(?:: | #)")
_VERSION_RE = re.compile(r"^v?(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)$")


@dataclass(frozen=True)
class Commit:
    """One parsed commit.

    ``type`` and ``scope`` are ``None`` for non-conventional commits, whose
    ``subject`` is their first line.  ``breaking_notes`` holds the text of
    every breaking-change footer.
    """

    subject: str
    type: str | None = None
    scope: str | None = None
    breaking: bool = False
    breaking_notes: tuple[str, ...] = ()

    @property
    def conventional(self) -> bool:
        return self.type is not None


@dataclass(frozen=True)
class Release:
    """Result of :func:`build_release`."""

    version: str
    bump: str | None
    notes: str


def parse_commit(message: str) -> Commit:
    """Parse a commit message; non-conventional messages are kept verbatim.

    Raises :class:`TypeError` for non-strings and :class:`ValueError` for
    blank messages.
    """
    if not isinstance(message, str):
        raise TypeError(f"commit message must be a string, got {type(message).__name__}")
    lines = message.strip().splitlines()
    if not lines:
        raise ValueError("commit message is empty")
    header = lines[0].strip()
    match = _HEADER_RE.match(header)
    if match is None:
        return Commit(subject=header)
    notes = _breaking_notes(lines[1:])
    scope = match.group("scope")
    return Commit(
        subject=match.group("subject").strip(),
        type=match.group("type").lower(),
        scope=scope.strip() if scope is not None else None,
        breaking=match.group("bang") is not None or bool(notes),
        breaking_notes=notes,
    )


def _breaking_notes(lines: list[str]) -> tuple[str, ...]:
    """Collect breaking-change footers, joining their continuation lines."""
    notes: list[list[str]] = []
    in_note = False
    for line in lines:
        stripped = line.strip()
        footer = _BREAKING_FOOTER_RE.match(stripped)
        if footer is not None:
            notes.append([footer.group("note")])
            in_note = True
        elif in_note and stripped and not _FOOTER_TOKEN_RE.match(stripped):
            notes[-1].append(stripped)
        else:
            in_note = False
    return tuple(" ".join(parts) for parts in notes)


def compute_bump(base_version: str, commits: Iterable[Commit]) -> str | None:
    """Return :data:`MAJOR`, :data:`MINOR`, :data:`PATCH` or ``None``."""
    major, _, _ = _parse_version(base_version)
    commits = list(commits)
    if any(commit.breaking for commit in commits):
        level = MAJOR
    elif any(commit.type == "feat" for commit in commits):
        level = MINOR
    elif any(commit.type in _PATCH_TYPES for commit in commits):
        level = PATCH
    else:
        return None
    if major == 0:
        return {MAJOR: MINOR, MINOR: PATCH, PATCH: PATCH}[level]
    return level


def next_version(base_version: str, commits: Iterable[Commit]) -> str:
    """Return the version following ``base_version`` for ``commits``.

    ``base_version`` is ``MAJOR.MINOR.PATCH`` with an optional ``v`` prefix,
    which is not carried over.  Returns the base unchanged when nothing
    warrants a release.
    """
    major, minor, patch = _parse_version(base_version)
    bump = compute_bump(base_version, commits)
    if bump == MAJOR:
        major, minor, patch = major + 1, 0, 0
    elif bump == MINOR:
        minor, patch = minor + 1, 0
    elif bump == PATCH:
        patch += 1
    return f"{major}.{minor}.{patch}"


def _parse_version(version: str) -> tuple[int, int, int]:
    if not isinstance(version, str):
        raise TypeError(f"version must be a string, got {type(version).__name__}")
    match = _VERSION_RE.match(version.strip())
    if match is None:
        raise ValueError(f"invalid SemVer version: {version!r}")
    major, minor, patch = (int(part) for part in match.groups())
    return major, minor, patch


def render_release_notes(version: str, commits: Iterable[Commit]) -> str:
    """Render grouped Markdown release notes for ``version``."""
    sections: dict[str, list[tuple[tuple[str, str, str], list[str]]]] = {
        title: [] for title in SECTIONS
    }
    for commit in commits:
        sections[_section(commit)].append((_sort_key(commit), _entry(commit)))
    out = [f"## {version}"]
    for title in SECTIONS:
        entries = sorted(sections[title])
        if not entries:
            continue
        out.extend(["", f"### {title}", ""])
        for _, lines in entries:
            out.extend(lines)
    if len(out) == 1:
        out.extend(["", "_No changes._"])
    return "\n".join(out) + "\n"


def _section(commit: Commit) -> str:
    if commit.breaking:
        return BREAKING_SECTION
    if commit.type == "feat":
        return FEATURES_SECTION
    if commit.type == "fix":
        return FIXES_SECTION
    return OTHER_SECTION


def _sort_key(commit: Commit) -> tuple[str, str, str]:
    return (commit.type or "", commit.scope or "", commit.subject)


def _entry(commit: Commit) -> list[str]:
    text = commit.subject
    if commit.scope is not None:
        text = f"**{commit.scope}:** {text}"
    if commit.type is not None and _section(commit) == OTHER_SECTION:
        text = f"{commit.type}: {text}"
    return [f"- {text}"] + [f"  - {note}" for note in commit.breaking_notes]


def build_release(base_version: str, messages: Iterable[str]) -> Release:
    """Parse ``messages`` and return the next version with its release notes."""
    commits = [parse_commit(message) for message in messages]
    version = next_version(base_version, commits)
    return Release(
        version=version,
        bump=compute_bump(base_version, commits),
        notes=render_release_notes(version, commits),
    )
