"""Parse Conventional Commits and build the next SemVer release from them.

Pure standard library.  :func:`parse_commit` turns one commit message into a
:class:`Commit`.  A header of the form ``type(scope)!: subject`` is
conventional; anything else is kept as a non-conventional commit whose
subject is its first line.  A ``BREAKING CHANGE:`` (or ``BREAKING-CHANGE:``)
footer marks a commit as breaking just like ``!`` does.

:func:`next_version` bumps a ``MAJOR.MINOR.PATCH`` base version:

- ``>= 1.0.0``: breaking -> major, ``feat`` -> minor, ``fix`` -> patch.
- ``0.x.y`` (pre-1.0, the API is unstable): breaking -> minor,
  ``feat`` or ``fix`` -> patch.

Other commit types and non-conventional commits do not bump the version.

:func:`render_release_notes` groups commits under :data:`SECTIONS` in that
order.  Each commit appears in exactly one section (breaking wins), entries
are sorted by scope then subject, and empty sections are omitted, so the same
commits always render the same Markdown regardless of input order.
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
_VERSION = re.compile(r"^(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)$")


@dataclass(frozen=True)
class Commit:
    """One parsed commit; ``type`` is ``None`` for non-conventional commits."""

    type: str | None
    scope: str | None
    subject: str
    breaking: bool = False
    breaking_note: str | None = None

    @property
    def conventional(self) -> bool:
        return self.type is not None


def parse_commit(message: str) -> Commit:
    """Parse one commit message; non-conventional messages never raise."""
    if not isinstance(message, str):
        raise TypeError("commit message must be a string")
    lines = message.strip().splitlines()
    header = lines[0].strip() if lines else ""
    match = _HEADER.match(header)
    if match is None:
        return Commit(type=None, scope=None, subject=header)

    has_footer = False
    breaking_note = None
    for line in lines[1:]:
        footer = _BREAKING_FOOTER.match(line.strip())
        if footer is not None:
            has_footer = True
            breaking_note = footer.group("note").strip() or None
            break

    scope = match.group("scope")
    return Commit(
        type=match.group("type").lower(),
        scope=scope.strip() if scope else None,
        subject=match.group("subject").strip(),
        breaking=bool(match.group("bang")) or has_footer,
        breaking_note=breaking_note,
    )


def _parse_version(version: str) -> tuple[int, int, int]:
    match = _VERSION.match(version) if isinstance(version, str) else None
    if match is None:
        raise ValueError(f"not a MAJOR.MINOR.PATCH version: {version!r}")
    major, minor, patch = (int(part) for part in match.groups())
    return major, minor, patch


def next_version(base_version: str, messages: Iterable[str]) -> str:
    """Return the version following ``base_version`` for ``messages``."""
    major, minor, patch = _parse_version(base_version)
    commits = [parse_commit(message) for message in messages]
    breaking = any(commit.breaking for commit in commits)
    feature = any(commit.type == "feat" for commit in commits)
    fix = any(commit.type == "fix" for commit in commits)

    if major == 0:
        if breaking:
            return f"0.{minor + 1}.0"
        if feature or fix:
            return f"0.{minor}.{patch + 1}"
    else:
        if breaking:
            return f"{major + 1}.0.0"
        if feature:
            return f"{major}.{minor + 1}.0"
        if fix:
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
    text = commit.subject
    if section == BREAKING_SECTION and commit.breaking_note:
        text = f"{commit.subject}: {commit.breaking_note}"
    elif section == OTHER_SECTION and commit.conventional:
        text = f"{commit.type}: {commit.subject}"
    if commit.scope:
        text = f"**{commit.scope}:** {text}"
    return f"- {text}"


def render_release_notes(version: str, messages: Iterable[str]) -> str:
    """Render grouped Markdown release notes for ``version``."""
    grouped: dict[str, list[Commit]] = {section: [] for section in SECTIONS}
    for message in messages:
        commit = parse_commit(message)
        if commit.subject:
            grouped[_section(commit)].append(commit)

    lines = [f"## {version}"]
    for section in SECTIONS:
        commits = sorted(
            grouped[section],
            key=lambda c: (c.scope or "", c.type or "", c.subject, c.breaking_note or ""),
        )
        if not commits:
            continue
        lines += ["", f"### {section}", ""]
        lines += [_entry(commit, section) for commit in commits]
    if len(lines) == 1:
        lines += ["", "_No changes._"]
    return "\n".join(lines) + "\n"


def build_release(base_version: str, messages: Iterable[str]) -> tuple[str, str]:
    """Return ``(next_version, release_notes)`` for ``messages``."""
    messages = list(messages)
    version = next_version(base_version, messages)
    return version, render_release_notes(version, messages)
