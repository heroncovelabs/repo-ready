"""Parse Conventional Commits and build SemVer release notes from them.

Pure standard library.  :func:`parse_commit` turns one commit message into a
:class:`ConventionalCommit` (or ``None`` when the header does not follow the
``type(scope)!: subject`` grammar).  :func:`next_version` derives the next
version from a base ``MAJOR.MINOR.PATCH`` version and a list of messages:

- a breaking change (``!`` or a ``BREAKING CHANGE:`` footer) bumps major,
- a ``feat`` bumps minor,
- a ``fix`` or ``perf`` bumps patch,
- anything else (other types, non-conventional messages) leaves it unchanged.

Before 1.0.0 the public API is unstable, so every bump shifts down one level:
breaking changes bump minor and features bump patch.

:func:`render_release_notes` groups the commits into Markdown sections in
:data:`SECTIONS` order and sorts each section's entries, so the output only
depends on the set of commits, not on their order.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass

__all__ = [
    "BUMP_MAJOR",
    "BUMP_MINOR",
    "BUMP_NONE",
    "BUMP_PATCH",
    "SECTIONS",
    "ConventionalCommit",
    "Release",
    "build_release",
    "bump_level",
    "next_version",
    "parse_commit",
    "render_release_notes",
]

BUMP_NONE = "none"
BUMP_PATCH = "patch"
BUMP_MINOR = "minor"
BUMP_MAJOR = "major"
_BUMP_RANK = {BUMP_NONE: 0, BUMP_PATCH: 1, BUMP_MINOR: 2, BUMP_MAJOR: 3}

#: Release note section titles, in render order.
SECTION_BREAKING = "Breaking Changes"
SECTION_FEATURES = "Features"
SECTION_FIXES = "Bug Fixes"
SECTION_OTHER = "Other Changes"
SECTIONS: tuple[str, ...] = (SECTION_BREAKING, SECTION_FEATURES, SECTION_FIXES, SECTION_OTHER)

_PATCH_TYPES = frozenset({"fix", "perf"})

_HEADER_RE = re.compile(
    r"^(?P<type>[A-Za-z][A-Za-z0-9-]*)"
    r"(?:\((?P<scope>[^()\s][^()]*)\))?"
    r"(?P<bang>!)?: (?P<subject>\S.*)$"
)
_BREAKING_FOOTER_RE = re.compile(r"^BREAKING[ -]CHANGE: (?P<note>\S.*)$")
_FOOTER_RE = re.compile(r"^(?:[A-Za-z][A-Za-z0-9-]*|BREAKING CHANGE)(?:: | #)")
_VERSION_RE = re.compile(r"^(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)$")


@dataclass(frozen=True)
class ConventionalCommit:
    """One parsed commit header plus its breaking-change information."""

    type: str
    scope: str | None
    subject: str
    breaking: bool = False
    breaking_note: str | None = None


@dataclass(frozen=True)
class Release:
    """The outcome of :func:`build_release`.

    ``bump`` is the level the commits ask for; before 1.0.0 ``version`` is
    shifted down one level from it.
    """

    version: str
    bump: str
    notes: str


def parse_commit(message: str) -> ConventionalCommit | None:
    """Parse ``message``; return ``None`` if its header is not conventional."""
    lines = message.strip().splitlines()
    if not lines:
        return None
    match = _HEADER_RE.match(lines[0].strip())
    if match is None:
        return None
    note = _breaking_footer(lines[1:])
    scope = match.group("scope")
    return ConventionalCommit(
        type=match.group("type").lower(),
        scope=scope.strip() if scope else None,
        subject=match.group("subject").strip(),
        breaking=bool(match.group("bang")) or note is not None,
        breaking_note=note,
    )


def _breaking_footer(lines: Sequence[str]) -> str | None:
    """Return the ``BREAKING CHANGE`` footer text, joining continuation lines."""
    for index, line in enumerate(lines):
        match = _BREAKING_FOOTER_RE.match(line.strip())
        if match is None:
            continue
        parts = [match.group("note").strip()]
        for continuation in lines[index + 1 :]:
            text = continuation.strip()
            if not text or _FOOTER_RE.match(text):
                break
            parts.append(text)
        return " ".join(parts)
    return None


def bump_level(commits: Sequence[ConventionalCommit | None]) -> str:
    """Return the highest bump (``major``/``minor``/``patch``/``none``) required."""
    level = BUMP_NONE
    for commit in commits:
        if commit is None:
            continue
        if commit.breaking:
            return BUMP_MAJOR
        if commit.type == "feat":
            level = BUMP_MINOR
        elif commit.type in _PATCH_TYPES and level == BUMP_NONE:
            level = BUMP_PATCH
    return level


def _parse_version(version: str) -> tuple[int, int, int]:
    match = _VERSION_RE.match(version)
    if match is None:
        raise ValueError(f"not a MAJOR.MINOR.PATCH version: {version!r}")
    major, minor, patch = (int(part) for part in match.groups())
    return major, minor, patch


def _apply_bump(version: str, bump: str) -> str:
    major, minor, patch = _parse_version(version)
    if major == 0 and bump != BUMP_NONE:
        # Pre-1.0: breaking changes bump minor, everything else bumps patch.
        bump = BUMP_MINOR if bump == BUMP_MAJOR else BUMP_PATCH
    if bump == BUMP_MAJOR:
        return f"{major + 1}.0.0"
    if bump == BUMP_MINOR:
        return f"{major}.{minor + 1}.0"
    if bump == BUMP_PATCH:
        return f"{major}.{minor}.{patch + 1}"
    return f"{major}.{minor}.{patch}"


def next_version(base_version: str, messages: Sequence[str]) -> str:
    """Return the version that follows ``base_version`` given ``messages``."""
    return _apply_bump(base_version, bump_level([parse_commit(m) for m in messages]))


def _label(commit: ConventionalCommit, text: str) -> str:
    return f"**{commit.scope}:** {text}" if commit.scope else text


def render_release_notes(version: str, messages: Sequence[str], date: str | None = None) -> str:
    """Render grouped Markdown release notes for ``messages``."""
    sections: dict[str, list[str]] = {title: [] for title in SECTIONS}
    for message in messages:
        commit = parse_commit(message)
        if commit is None:
            header = message.strip().split("\n", 1)[0].strip()
            if header:
                sections[SECTION_OTHER].append(header)
            continue
        if commit.breaking:
            sections[SECTION_BREAKING].append(_label(commit, commit.breaking_note or commit.subject))
        if commit.type == "feat":
            sections[SECTION_FEATURES].append(_label(commit, commit.subject))
        elif commit.type == "fix":
            sections[SECTION_FIXES].append(_label(commit, commit.subject))
        else:
            scope = f"({commit.scope})" if commit.scope else ""
            sections[SECTION_OTHER].append(f"{commit.type}{scope}: {commit.subject}")

    title = f"## {version} ({date})" if date else f"## {version}"
    lines = [title]
    for section in SECTIONS:
        entries = sorted(set(sections[section]))
        if not entries:
            continue
        lines += ["", f"### {section}", ""]
        lines += [f"- {entry}" for entry in entries]
    if len(lines) == 1:
        lines += ["", "_No changes._"]
    return "\n".join(lines) + "\n"


def build_release(base_version: str, messages: Sequence[str], date: str | None = None) -> Release:
    """Compute the next version and its release notes in one step."""
    bump = bump_level([parse_commit(m) for m in messages])
    version = _apply_bump(base_version, bump)
    return Release(version=version, bump=bump, notes=render_release_notes(version, messages, date))
