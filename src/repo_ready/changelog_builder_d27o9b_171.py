"""Build SemVer bumps and Markdown release notes from Conventional Commits.

Pure standard library.  :func:`parse_commit` turns one commit message into a
:class:`Commit`.  The header must look like ``type(scope)!: subject``, where
``(scope)`` and ``!`` are optional and ``type`` is matched case-insensitively
(it is stored in lowercase).  A ``BREAKING CHANGE:`` or ``BREAKING-CHANGE:``
footer anywhere after the header also marks the commit as breaking, and its
text becomes the breaking note.  A message whose header does not match is kept
as a non-conventional commit: its first line is the subject and it never
triggers a version bump.

:func:`next_version` bumps a ``MAJOR.MINOR.PATCH`` base version (an optional
leading ``v`` is accepted and dropped).  Breaking changes bump major, ``feat``
bumps minor and ``fix`` bumps patch.  Before 1.0.0 the public API is not
stable, so a breaking change bumps minor instead of major.  When no commit
warrants a release the base version is returned unchanged.

:func:`render_release_notes` groups commits into the :data:`SECTIONS`, in that
order.  Breaking commits are listed only under breaking changes; commits keep
their input order within a section, and empty sections are omitted, so
identical inputs always render identical Markdown.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass

__all__ = [
    "SECTIONS",
    "Commit",
    "bump_level",
    "next_version",
    "parse_commit",
    "parse_version",
    "render_release_notes",
]

#: Release-note section titles, in render order.
BREAKING_SECTION = "Breaking Changes"
FEATURES_SECTION = "Features"
FIXES_SECTION = "Bug Fixes"
OTHER_SECTION = "Other Changes"
SECTIONS: tuple[str, ...] = (BREAKING_SECTION, FEATURES_SECTION, FIXES_SECTION, OTHER_SECTION)

_HEADER = re.compile(
    r"^(?P<type>[A-Za-z][A-Za-z0-9-]*)"
    r"(?:\((?P<scope>[^()]+)\))?"
    r"(?P<bang>!)?"
    r": (?P<subject>\S.*)$"
)
_BREAKING_FOOTER = re.compile(r"^BREAKING[ -]CHANGE: (?P<note>\S.*)$")
_VERSION = re.compile(r"^v?(?P<major>0|[1-9]\d*)\.(?P<minor>0|[1-9]\d*)\.(?P<patch>0|[1-9]\d*)$")


@dataclass(frozen=True)
class Commit:
    """One parsed commit message.

    ``type`` and ``scope`` are ``None`` when absent; ``breaking_note`` holds
    the ``BREAKING CHANGE`` footer text, if any.
    """

    subject: str
    type: str | None = None
    scope: str | None = None
    breaking: bool = False
    breaking_note: str | None = None

    @property
    def conventional(self) -> bool:
        """Whether the header followed the Conventional Commits format."""
        return self.type is not None


def parse_commit(message: str) -> Commit:
    """Parse one commit ``message``; raise :class:`ValueError` if it is blank."""
    lines = message.strip().splitlines()
    if not lines:
        raise ValueError("commit message is empty")
    header = lines[0].strip()
    match = _HEADER.match(header)
    if match is None:
        return Commit(subject=header)

    breaking_note = None
    for line in lines[1:]:
        footer = _BREAKING_FOOTER.match(line.strip())
        if footer is not None:
            breaking_note = footer.group("note").strip()
            break
    scope = match.group("scope")
    return Commit(
        subject=match.group("subject").strip(),
        type=match.group("type").lower(),
        scope=scope.strip() if scope else None,
        breaking=match.group("bang") is not None or breaking_note is not None,
        breaking_note=breaking_note,
    )


def parse_version(version: str) -> tuple[int, int, int]:
    """Return ``(major, minor, patch)``; raise :class:`ValueError` if malformed."""
    match = _VERSION.match(version.strip())
    if match is None:
        raise ValueError(f"not a MAJOR.MINOR.PATCH version: {version!r}")
    return int(match.group("major")), int(match.group("minor")), int(match.group("patch"))


def bump_level(commits: Iterable[Commit]) -> str | None:
    """Return the strongest bump required: ``"major"``, ``"minor"``, ``"patch"`` or ``None``."""
    level = None
    for commit in commits:
        if commit.breaking:
            return "major"
        if commit.type == "feat":
            level = "minor"
        elif commit.type == "fix" and level is None:
            level = "patch"
    return level


def next_version(base: str, messages: Iterable[str]) -> str:
    """Return the version that follows ``base`` given the commit ``messages``."""
    major, minor, patch = parse_version(base)
    level = bump_level(parse_commit(message) for message in messages)
    if level == "major" and major == 0:
        level = "minor"
    if level == "major":
        return f"{major + 1}.0.0"
    if level == "minor":
        return f"{major}.{minor + 1}.0"
    if level == "patch":
        return f"{major}.{minor}.{patch + 1}"
    return f"{major}.{minor}.{patch}"


def _section(commit: Commit) -> str:
    if commit.breaking:
        return BREAKING_SECTION
    if commit.type == "feat":
        return FEATURES_SECTION
    if commit.type == "fix":
        return FIXES_SECTION
    return OTHER_SECTION


def _entry(commit: Commit) -> str:
    text = commit.breaking_note or commit.subject
    if commit.scope:
        return f"- **{commit.scope}:** {text}"
    return f"- {text}"


def render_release_notes(version: str, messages: Iterable[str]) -> str:
    """Render Markdown release notes for ``version`` from the commit ``messages``."""
    grouped: dict[str, list[str]] = {section: [] for section in SECTIONS}
    for message in messages:
        commit = parse_commit(message)
        grouped[_section(commit)].append(_entry(commit))

    lines = [f"## {version}"]
    for section in SECTIONS:
        if grouped[section]:
            lines += ["", f"### {section}", "", *grouped[section]]
    if len(lines) == 1:
        lines += ["", "No notable changes."]
    return "\n".join(lines) + "\n"
