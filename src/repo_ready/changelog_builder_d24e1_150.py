"""Parse Conventional Commits and build SemVer release notes.

Pure standard library.  Three entry points:

- :func:`parse_commit` turns one commit message into a :class:`Commit`.  The
  header ``type(scope)!: subject`` is parsed; a ``BREAKING CHANGE:`` (or
  ``BREAKING-CHANGE:``) footer line in the body also marks the commit as
  breaking.  Messages whose header does not follow the convention are kept as
  non-conventional commits (``type`` is ``None``) instead of being rejected.
- :func:`next_version` bumps a ``MAJOR.MINOR.PATCH`` base version from a list
  of commit messages.  Breaking changes bump major, ``feat`` bumps minor and
  ``fix`` bumps patch; other commits do not bump.  Before 1.0.0 the public API
  is unstable, so a breaking change only bumps minor (``0.3.4`` -> ``0.4.0``).
- :func:`render_release_notes` renders grouped Markdown sections in the fixed
  order of :data:`SECTIONS`.  Commits keep their input order inside a section
  and empty sections are omitted, so identical inputs give identical output.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass

__all__ = [
    "SECTIONS",
    "Commit",
    "next_version",
    "parse_commit",
    "render_release_notes",
]

#: Release-note section titles, in render order.
BREAKING_SECTION = "Breaking Changes"
FEATURES_SECTION = "Features"
FIXES_SECTION = "Fixes"
OTHER_SECTION = "Other Changes"
SECTIONS: tuple[str, ...] = (BREAKING_SECTION, FEATURES_SECTION, FIXES_SECTION, OTHER_SECTION)

_HEADER = re.compile(
    r"^(?P<type>[A-Za-z][A-Za-z0-9-]*)"
    r"(?:\((?P<scope>[^()]+)\))?"
    r"(?P<bang>!)?"
    r": (?P<subject>\S.*)$"
)
_BREAKING_FOOTER = re.compile(r"^BREAKING[ -]CHANGE: *(?P<note>.*)$")
_VERSION = re.compile(r"^(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)$")


@dataclass(frozen=True)
class Commit:
    """One parsed commit message.

    ``type`` is lower-cased and is ``None`` for non-conventional messages, whose
    ``subject`` is then the whole first line.  ``breaking_note`` holds the text
    of a ``BREAKING CHANGE`` footer when one is present.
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
    """Parse ``message``; raise :class:`ValueError` if it has no header line."""
    lines = message.strip().splitlines()
    if not lines:
        raise ValueError("commit message is empty")
    header = lines[0].strip()
    match = _HEADER.match(header)
    if match is None:
        return Commit(type=None, scope=None, subject=header)

    footers = (_BREAKING_FOOTER.match(line.strip()) for line in lines[1:])
    footer = next((found for found in footers if found is not None), None)
    scope = match.group("scope")
    return Commit(
        type=match.group("type").lower(),
        scope=scope.strip() if scope else None,
        subject=match.group("subject").strip(),
        breaking=match.group("bang") is not None or footer is not None,
        breaking_note=(footer.group("note").strip() or None) if footer else None,
    )


def next_version(base: str, messages: Iterable[str]) -> str:
    """Return the version following ``base`` for the given commit messages.

    ``base`` must be a plain ``MAJOR.MINOR.PATCH`` version; anything else raises
    :class:`ValueError`.  ``base`` is returned unchanged when no commit bumps.
    """
    match = _VERSION.match(base)
    if match is None:
        raise ValueError(f"invalid base version: {base!r}")
    major, minor, patch = (int(part) for part in match.groups())

    commits = [parse_commit(message) for message in messages]
    if any(commit.breaking for commit in commits):
        if major == 0:
            return f"0.{minor + 1}.0"
        return f"{major + 1}.0.0"
    if any(commit.type == "feat" for commit in commits):
        return f"{major}.{minor + 1}.0"
    if any(commit.type == "fix" for commit in commits):
        return f"{major}.{minor}.{patch + 1}"
    return base


def render_release_notes(version: str, messages: Iterable[str]) -> str:
    """Render Markdown release notes for ``version`` from commit messages."""
    groups: dict[str, list[str]] = {section: [] for section in SECTIONS}
    for message in messages:
        commit = parse_commit(message)
        groups[_section_for(commit)].append(_render_item(commit))

    lines = [f"## {version}"]
    for section in SECTIONS:
        if groups[section]:
            lines += ["", f"### {section}", ""]
            lines += [f"- {item}" for item in groups[section]]
    if len(lines) == 1:
        lines += ["", "_No changes._"]
    return "\n".join(lines) + "\n"


def _section_for(commit: Commit) -> str:
    if commit.breaking:
        return BREAKING_SECTION
    if commit.type == "feat":
        return FEATURES_SECTION
    if commit.type == "fix":
        return FIXES_SECTION
    return OTHER_SECTION


def _render_item(commit: Commit) -> str:
    if not commit.conventional:
        return commit.subject
    item = commit.subject
    if commit.scope:
        item = f"**{commit.scope}:** {item}"
    if commit.type not in ("feat", "fix"):
        item = f"{commit.type}: {item}"
    if commit.breaking_note and commit.breaking_note != commit.subject:
        item = f"{item} ({commit.breaking_note})"
    return item
