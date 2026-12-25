"""Parse Conventional Commits and build the next SemVer release from them.

Pure standard library.

- :func:`parse_commit` turns one commit message into a :class:`Commit`.  The
  header must look like ``type(scope)!: subject`` (scope and ``!`` optional);
  a ``BREAKING CHANGE: note`` or ``BREAKING-CHANGE: note`` footer anywhere in
  the body also marks the commit as breaking.  Messages whose header does not
  match are kept as non-conventional commits (``type`` is ``None``).
- :func:`next_version` bumps a ``MAJOR.MINOR.PATCH`` base version: breaking
  changes bump major, ``feat`` bumps minor, ``fix`` bumps patch, and anything
  else leaves the version unchanged.  Before 1.0.0 (``0.x``) a breaking change
  bumps minor instead of major.
- :func:`render_release_notes` renders Markdown grouped into
  :data:`SECTIONS`, in that order.  Entries within a section are sorted by
  their rendered text, so the output does not depend on commit order.
- :func:`build_release` combines the two for a list of raw messages.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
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

#: Release-note sections, in render order.
BREAKING_SECTION = "Breaking Changes"
FEATURES_SECTION = "Features"
FIXES_SECTION = "Bug Fixes"
OTHER_SECTION = "Other Changes"
SECTIONS: tuple[str, ...] = (BREAKING_SECTION, FEATURES_SECTION, FIXES_SECTION, OTHER_SECTION)

_HEADER_RE = re.compile(
    r"^(?P<type>[A-Za-z][A-Za-z0-9-]*)"
    r"(?:\((?P<scope>[^()\s][^()]*)\))?"
    r"(?P<bang>!)?: (?P<subject>\S.*)$"
)
_BREAKING_FOOTER_RE = re.compile(r"^BREAKING[ -]CHANGE: (?P<note>\S.*)$")
_VERSION_RE = re.compile(r"^v?(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)$")

_MAJOR, _MINOR, _PATCH = 3, 2, 1


@dataclass(frozen=True)
class Commit:
    """One parsed commit message.

    ``type`` and ``scope`` are ``None`` when absent; ``type`` is ``None`` for
    non-conventional messages, whose whole first line becomes ``subject``.
    ``breaking_note`` is the footer text, or the subject for a bare ``!``.
    """

    type: str | None
    scope: str | None
    subject: str
    breaking: bool = False
    breaking_note: str | None = None

    @property
    def conventional(self) -> bool:
        return self.type is not None


def parse_commit(message: str) -> Commit:
    """Parse ``message`` as a Conventional Commit."""
    if not isinstance(message, str):
        raise TypeError("commit message must be a string")
    lines = message.strip().splitlines()
    header = lines[0].strip() if lines else ""
    match = _HEADER_RE.match(header)
    if match is None:
        return Commit(type=None, scope=None, subject=header)

    subject = match["subject"].strip()
    scope = match["scope"].strip() if match["scope"] else None
    footer_note = None
    for line in lines[1:]:
        footer = _BREAKING_FOOTER_RE.match(line.strip())
        if footer is not None:
            footer_note = footer["note"].strip()
            break
    breaking = match["bang"] is not None or footer_note is not None
    return Commit(
        type=match["type"].lower(),
        scope=scope,
        subject=subject,
        breaking=breaking,
        breaking_note=(footer_note or subject) if breaking else None,
    )


def _parse_version(version: str) -> tuple[int, int, int]:
    match = _VERSION_RE.match(version) if isinstance(version, str) else None
    if match is None:
        raise ValueError(f"not a MAJOR.MINOR.PATCH version: {version!r}")
    major, minor, patch = (int(part) for part in match.groups())
    return major, minor, patch


def _bump_level(commit: Commit) -> int:
    if commit.breaking:
        return _MAJOR
    if commit.type == "feat":
        return _MINOR
    if commit.type == "fix":
        return _PATCH
    return 0


def next_version(base: str, commits: Iterable[Commit]) -> str:
    """Return the version that follows ``base`` given ``commits``.

    ``base`` may carry a leading ``v``; the result never does.
    """
    major, minor, patch = _parse_version(base)
    level = max((_bump_level(commit) for commit in commits), default=0)
    if level == _MAJOR and major == 0:
        level = _MINOR
    if level == _MAJOR:
        return f"{major + 1}.0.0"
    if level == _MINOR:
        return f"{major}.{minor + 1}.0"
    if level == _PATCH:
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


def _entry(commit: Commit, section: str) -> str:
    text = commit.breaking_note if section == BREAKING_SECTION else commit.subject
    label = commit.scope
    if section == OTHER_SECTION and commit.conventional:
        label = f"{commit.type}({commit.scope})" if commit.scope else commit.type
    return f"- **{label}:** {text}" if label else f"- {text}"


def render_release_notes(version: str, commits: Iterable[Commit], date: str | None = None) -> str:
    """Render Markdown release notes for ``version`` from ``commits``.

    Empty sections are omitted; ``date`` is appended to the heading if given.
    """
    grouped: dict[str, list[Commit]] = {section: [] for section in SECTIONS}
    for commit in commits:
        grouped[_section(commit)].append(commit)

    heading = f"## {version} ({date})" if date else f"## {version}"
    lines = [heading]
    for section in SECTIONS:
        entries = sorted(_entry(commit, section) for commit in grouped[section])
        if not entries:
            continue
        lines += ["", f"### {section}", ""]
        lines += entries
    if len(lines) == 1:
        lines += ["", "No notable changes."]
    return "\n".join(lines) + "\n"


def build_release(
    base: str, messages: Sequence[str], date: str | None = None
) -> tuple[str, str]:
    """Parse ``messages`` and return ``(next_version, release_notes)``."""
    commits = [parse_commit(message) for message in messages]
    version = next_version(base, commits)
    return version, render_release_notes(version, commits, date)
