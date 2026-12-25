"""Parse Conventional Commits and build SemVer release notes from them.

Pure standard library.  :func:`parse_commit` turns a commit message into a
:class:`Commit`; messages whose header does not follow
``type(scope)!: subject`` are kept as non-conventional commits so they still
appear in the release notes.  A commit is breaking when its header carries
``!`` or its footer has a ``BREAKING CHANGE:`` (or ``BREAKING-CHANGE:``) token.

:func:`next_version` bumps a ``MAJOR.MINOR.PATCH`` base version by the
strongest change in the commit list: breaking changes bump major, ``feat``
bumps minor and ``fix`` bumps patch.  Before 1.0.0 every bump shifts down one
level (breaking bumps minor, ``feat`` and ``fix`` bump patch), so a 0.x
project never reaches 1.0.0 by accident.  Without a releasable change the base
version is returned unchanged.

:func:`render_release_notes` groups commits into the :data:`SECTIONS` in order
and sorts the entries of each section, so the same commits always render the
same Markdown regardless of their input order.  :func:`build_release` combines
both steps.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass

__all__ = [
    "BREAKING_SECTION",
    "FEATURES_SECTION",
    "FIXES_SECTION",
    "OTHER_SECTION",
    "SECTIONS",
    "Commit",
    "Release",
    "build_release",
    "next_version",
    "parse_commit",
    "render_release_notes",
]

#: Release note section titles, in render order.
BREAKING_SECTION = "Breaking Changes"
FEATURES_SECTION = "Features"
FIXES_SECTION = "Bug Fixes"
OTHER_SECTION = "Other Changes"
SECTIONS: tuple[str, ...] = (BREAKING_SECTION, FEATURES_SECTION, FIXES_SECTION, OTHER_SECTION)

_HEADER = re.compile(
    r"^(?P<type>[A-Za-z][A-Za-z0-9-]*)"
    r"(?:\((?P<scope>[^()\s][^()]*)\))?"
    r"(?P<bang>!)?: (?P<subject>\S.*)$"
)
_BREAKING_FOOTER = re.compile(r"^BREAKING[ -]CHANGE: ?(?P<note>.*)$")
_FOOTER_TOKEN = re.compile(r"^(?:BREAKING[ -]CHANGE|[A-Za-z][A-Za-z0-9-]*)(?:: | #)")
_VERSION = re.compile(r"^(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)$")

_MAJOR, _MINOR, _PATCH = 3, 2, 1


@dataclass(frozen=True)
class Commit:
    """One parsed commit message.

    ``type`` is lower-cased and ``None`` for non-conventional messages, whose
    ``subject`` is their first line.  ``breaking_note`` holds the text of a
    ``BREAKING CHANGE`` footer, or ``""`` when there is none.
    """

    type: str | None
    scope: str | None
    subject: str
    breaking: bool = False
    breaking_note: str = ""

    @property
    def conventional(self) -> bool:
        return self.type is not None


@dataclass(frozen=True)
class Release:
    """The computed next ``version`` and its Markdown ``notes``."""

    version: str
    notes: str


def parse_commit(message: str) -> Commit:
    """Parse a commit message; non-conventional messages are not an error."""
    if not isinstance(message, str):
        raise TypeError("commit message must be a string")
    lines = message.strip().splitlines()
    header = lines[0].strip() if lines else ""
    match = _HEADER.match(header)
    if match is None:
        return Commit(type=None, scope=None, subject=header)
    note = _breaking_note(lines[1:])
    scope = match["scope"].strip() if match["scope"] else None
    return Commit(
        type=match["type"].lower(),
        scope=scope or None,
        subject=match["subject"].strip(),
        breaking=bool(match["bang"]) or note is not None,
        breaking_note=note or "",
    )


def _breaking_note(body: list[str]) -> str | None:
    """Return the ``BREAKING CHANGE`` footer text, or ``None`` if absent."""
    for index, line in enumerate(body):
        match = _BREAKING_FOOTER.match(line)
        if match is None:
            continue
        parts = [match["note"].strip()]
        for continuation in body[index + 1 :]:
            if not continuation.strip() or _FOOTER_TOKEN.match(continuation):
                break
            parts.append(continuation.strip())
        return " ".join(part for part in parts if part)
    return None


def _as_commit(commit: str | Commit) -> Commit:
    return commit if isinstance(commit, Commit) else parse_commit(commit)


def _bump_level(commit: Commit) -> int:
    if commit.breaking:
        return _MAJOR
    if commit.type == "feat":
        return _MINOR
    if commit.type == "fix":
        return _PATCH
    return 0


def next_version(base_version: str, commits: Iterable[str | Commit]) -> str:
    """Return the version following ``base_version`` for ``commits``."""
    match = _VERSION.match(base_version) if isinstance(base_version, str) else None
    if match is None:
        raise ValueError(f"invalid base version: {base_version!r}")
    major, minor, patch = (int(part) for part in match.groups())
    level = max((_bump_level(_as_commit(commit)) for commit in commits), default=0)
    if major == 0 and level > _PATCH:
        level -= 1
    if level == _MAJOR:
        return f"{major + 1}.0.0"
    if level == _MINOR:
        return f"{major}.{minor + 1}.0"
    if level == _PATCH:
        return f"{major}.{minor}.{patch + 1}"
    return base_version


def _section(commit: Commit) -> str:
    if commit.breaking:
        return BREAKING_SECTION
    if commit.type == "feat":
        return FEATURES_SECTION
    if commit.type == "fix":
        return FIXES_SECTION
    return OTHER_SECTION


def _entry(commit: Commit, section: str) -> str:
    text = f"**{commit.scope}:** {commit.subject}" if commit.scope else commit.subject
    if section == OTHER_SECTION and commit.type is not None:
        text = f"{commit.type}: {text}"
    entry = f"- {text}"
    if commit.breaking_note:
        entry += f"\n  - {commit.breaking_note}"
    return entry


def render_release_notes(
    version: str, commits: Iterable[str | Commit], date: str | None = None
) -> str:
    """Render grouped Markdown release notes for ``version``."""
    heading = f"## {version} ({date})" if date else f"## {version}"
    grouped: dict[str, list[str]] = {section: [] for section in SECTIONS}
    for commit in map(_as_commit, commits):
        if commit.subject:
            section = _section(commit)
            grouped[section].append(_entry(commit, section))
    blocks = [heading]
    for section in SECTIONS:
        if grouped[section]:
            blocks.append(f"### {section}")
            blocks.append("\n".join(sorted(grouped[section])))
    if len(blocks) == 1:
        blocks.append("_No changes._")
    return "\n\n".join(blocks) + "\n"


def build_release(
    base_version: str, messages: Iterable[str | Commit], date: str | None = None
) -> Release:
    """Compute the next version from ``messages`` and render its notes."""
    commits = [_as_commit(message) for message in messages]
    version = next_version(base_version, commits)
    return Release(version=version, notes=render_release_notes(version, commits, date))
