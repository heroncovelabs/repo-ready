"""Parse Conventional Commits and build the next SemVer release.

Pure standard library.  :func:`parse_commit` turns one commit message into a
:class:`ConventionalCommit`; messages whose header does not follow the
``type(scope)!: subject`` grammar are kept as non-conventional commits so no
change is silently dropped.

:func:`next_version` derives the next ``MAJOR.MINOR.PATCH`` version from a
base version and the commit messages since it:

- a breaking change (``!`` after the type/scope or a ``BREAKING CHANGE:`` /
  ``BREAKING-CHANGE:`` footer) bumps the major version,
- a ``feat`` commit bumps the minor version,
- a ``fix`` commit bumps the patch version,
- anything else leaves the version unchanged.

Before 1.0.0 the public API is not considered stable, so every bump shifts
down one level: a breaking change bumps the minor version and a feature bumps
the patch version.

:func:`render_release_notes` renders grouped Markdown release notes with the
sections in :data:`SECTIONS` order.  Entries within a section are sorted by
scope and subject, so the output does not depend on commit order.
:func:`build_release` combines both steps.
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
    "ConventionalCommit",
    "Release",
    "build_release",
    "determine_bump",
    "next_version",
    "parse_commit",
    "render_release_notes",
]

#: Bump levels, from most to least significant.
MAJOR = "major"
MINOR = "minor"
PATCH = "patch"
_LEVELS = (MAJOR, MINOR, PATCH)

#: Release note section titles, in render order.
BREAKING_SECTION = "Breaking Changes"
FEATURES_SECTION = "Features"
FIXES_SECTION = "Bug Fixes"
OTHER_SECTION = "Other Changes"
SECTIONS = (BREAKING_SECTION, FEATURES_SECTION, FIXES_SECTION, OTHER_SECTION)

_HEADER_RE = re.compile(
    r"^(?P<type>[A-Za-z][A-Za-z0-9-]*)"
    r"(?:\((?P<scope>[^()\s][^()]*)\))?"
    r"(?P<bang>!)?: (?P<subject>\S.*)$"
)
_BREAKING_FOOTER_RE = re.compile(r"^BREAKING[ -]CHANGE: ?(?P<note>.*)$")
_FOOTER_RE = re.compile(r"^(?:BREAKING[ -]CHANGE|[A-Za-z][A-Za-z0-9-]*)(?:: | #)")
_VERSION_RE = re.compile(r"^(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)$")


@dataclass(frozen=True)
class ConventionalCommit:
    """One parsed commit message.

    ``type`` and ``scope`` are ``None`` for non-conventional commits, whose
    ``subject`` is the raw header line.  ``breaking_note`` holds the text of a
    ``BREAKING CHANGE`` footer, if any.
    """

    type: str | None
    scope: str | None
    subject: str
    breaking: bool = False
    breaking_note: str | None = None

    @property
    def conventional(self) -> bool:
        return self.type is not None


@dataclass(frozen=True)
class Release:
    """The outcome of :func:`build_release`."""

    version: str
    bump: str | None
    notes: str


def parse_commit(message: str) -> ConventionalCommit:
    """Parse one commit message; raise :class:`ValueError` if it is empty."""
    if not isinstance(message, str):
        raise TypeError("commit message must be a string")
    lines = message.strip().splitlines()
    if not lines:
        raise ValueError("commit message is empty")
    header = lines[0].strip()
    match = _HEADER_RE.match(header)
    if match is None:
        return ConventionalCommit(type=None, scope=None, subject=header)
    note = _breaking_note(lines[1:])
    scope = match["scope"]
    return ConventionalCommit(
        type=match["type"].lower(),
        scope=scope.strip() if scope else None,
        subject=match["subject"].strip(),
        breaking=bool(match["bang"]) or note is not None,
        breaking_note=note or None,
    )


def _breaking_note(body: list[str]) -> str | None:
    """Return the ``BREAKING CHANGE`` footer text, or ``None`` if absent.

    The note continues over following lines until a blank line or the next
    footer token.  An empty note is returned as ``""``.
    """
    for index, line in enumerate(body):
        match = _BREAKING_FOOTER_RE.match(line)
        if match is None:
            continue
        parts = [match["note"].strip()]
        for continuation in body[index + 1 :]:
            if not continuation.strip() or _FOOTER_RE.match(continuation):
                break
            parts.append(continuation.strip())
        return " ".join(part for part in parts if part)
    return None


def _bump_for(commit: ConventionalCommit) -> str | None:
    if commit.breaking:
        return MAJOR
    if commit.type == "feat":
        return MINOR
    if commit.type == "fix":
        return PATCH
    return None


def determine_bump(messages: Iterable[str]) -> str | None:
    """Return the most significant bump the commits require, or ``None``."""
    bumps = {_bump_for(parse_commit(message)) for message in messages}
    return next((level for level in _LEVELS if level in bumps), None)


def _parse_version(version: str) -> tuple[int, int, int]:
    match = _VERSION_RE.match(version) if isinstance(version, str) else None
    if match is None:
        raise ValueError(f"invalid version {version!r}; expected MAJOR.MINOR.PATCH")
    major, minor, patch = (int(part) for part in match.groups())
    return major, minor, patch


def next_version(base_version: str, messages: Iterable[str]) -> str:
    """Return the version following ``base_version`` for the given commits."""
    return _next_version(base_version, determine_bump(messages))


def _next_version(base_version: str, bump: str | None) -> str:
    major, minor, patch = _parse_version(base_version)
    if major == 0 and bump is not None and bump != PATCH:
        bump = _LEVELS[_LEVELS.index(bump) + 1]
    if bump == MAJOR:
        return f"{major + 1}.0.0"
    if bump == MINOR:
        return f"{major}.{minor + 1}.0"
    if bump == PATCH:
        return f"{major}.{minor}.{patch + 1}"
    return base_version


def _section_for(commit: ConventionalCommit) -> str:
    if commit.breaking:
        return BREAKING_SECTION
    if commit.type == "feat":
        return FEATURES_SECTION
    if commit.type == "fix":
        return FIXES_SECTION
    return OTHER_SECTION


def _entry(commit: ConventionalCommit, section: str) -> str:
    if not commit.conventional:
        return f"- {commit.subject}"
    if section == OTHER_SECTION:
        scope = f"({commit.scope})" if commit.scope else ""
        text = f"{commit.type}{scope}: {commit.subject}"
    elif commit.scope:
        text = f"**{commit.scope}:** {commit.subject}"
    else:
        text = commit.subject
    if commit.breaking_note:
        text = f"{text} ({commit.breaking_note})"
    return f"- {text}"


def _sort_key(commit: ConventionalCommit) -> tuple[bool, str, str, str]:
    return (not commit.conventional, commit.type or "", commit.scope or "", commit.subject)


def render_release_notes(version: str, messages: Iterable[str]) -> str:
    """Render Markdown release notes for ``version`` from the commit messages."""
    grouped: dict[str, list[ConventionalCommit]] = {section: [] for section in SECTIONS}
    for message in messages:
        commit = parse_commit(message)
        grouped[_section_for(commit)].append(commit)

    lines = [f"## {version}"]
    for section in SECTIONS:
        commits = sorted(grouped[section], key=_sort_key)
        if commits:
            lines += ["", f"### {section}", ""]
            lines += [_entry(commit, section) for commit in commits]
    if len(lines) == 1:
        lines += ["", "_No changes._"]
    return "\n".join(lines) + "\n"


def build_release(base_version: str, messages: Iterable[str]) -> Release:
    """Compute the next version and its release notes in one step."""
    messages = list(messages)
    bump = determine_bump(messages)
    version = _next_version(base_version, bump)
    return Release(version=version, bump=bump, notes=render_release_notes(version, messages))
