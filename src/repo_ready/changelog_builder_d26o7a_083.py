"""Parse Conventional Commits and build SemVer release notes from them.

Pure standard library.

- :func:`parse_commit` turns one commit message into a :class:`Commit`.  The
  header must look like ``type(scope)!: subject``; scope and ``!`` are
  optional.  A ``BREAKING CHANGE:`` (or ``BREAKING-CHANGE:``) footer line
  also marks the commit as breaking and supplies its note.  Messages whose
  header does not match are kept as non-conventional commits.
- :func:`bump_level` and :func:`next_version` derive the SemVer bump: a
  breaking change bumps major, ``feat`` bumps minor and ``fix`` bumps patch.
  Below ``1.0.0`` every bump drops one level (breaking bumps minor, ``feat``
  and ``fix`` bump patch), so a ``0.x`` line never reaches ``1.0.0`` on its
  own.
- :func:`render_release_notes` renders grouped Markdown in a fixed section
  order (:data:`SECTIONS`).  Each commit appears once; entries are sorted by
  scope, then subject, so the output does not depend on commit order.

Functions taking commits accept raw messages, :class:`Commit` objects, or a
mix of both.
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
    "bump_level",
    "next_version",
    "parse_commit",
    "render_release_notes",
]

MAJOR = "major"
MINOR = "minor"
PATCH = "patch"
_LEVELS: tuple[str, ...] = (PATCH, MINOR, MAJOR)

#: Release-notes section titles, in render order.
SECTIONS: tuple[str, ...] = ("Breaking Changes", "Features", "Bug Fixes", "Other Changes")

_HEADER = re.compile(
    r"^(?P<type>[A-Za-z][A-Za-z0-9-]*)"
    r"(?:\((?P<scope>[^()\s][^()]*)\))?"
    r"(?P<bang>!)?: (?P<subject>\S.*)$"
)
_BREAKING_FOOTER = re.compile(r"^BREAKING[ -]CHANGE: *(?P<note>.*)$")
_VERSION = re.compile(
    r"^(?P<prefix>v?)(?P<major>0|[1-9]\d*)\.(?P<minor>0|[1-9]\d*)\.(?P<patch>0|[1-9]\d*)$"
)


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
    """Parse one commit message; raise :class:`ValueError` if it is blank."""
    lines = message.strip().splitlines()
    if not lines:
        raise ValueError("commit message is empty")
    header = lines[0].strip()
    match = _HEADER.match(header)
    if match is None:
        return Commit(type=None, scope=None, subject=header)

    footer = next(
        (found for found in (_BREAKING_FOOTER.match(line.strip()) for line in lines[1:]) if found),
        None,
    )
    scope = match.group("scope")
    return Commit(
        type=match.group("type").lower(),
        scope=scope.strip() if scope else None,
        subject=match.group("subject").strip(),
        breaking=match.group("bang") is not None or footer is not None,
        breaking_note=(footer.group("note").strip() or None) if footer else None,
    )


def _coerce(commits: Iterable[str | Commit]) -> list[Commit]:
    return [commit if isinstance(commit, Commit) else parse_commit(commit) for commit in commits]


def _commit_level(commit: Commit) -> str | None:
    if commit.breaking:
        return MAJOR
    if commit.type == "feat":
        return MINOR
    if commit.type == "fix":
        return PATCH
    return None


def bump_level(commits: Iterable[str | Commit]) -> str | None:
    """Return the highest bump the commits call for, or ``None`` if none do."""
    levels = {_commit_level(commit) for commit in _coerce(commits)} - {None}
    return max(levels, key=_LEVELS.index) if levels else None


def next_version(base: str, commits: Iterable[str | Commit]) -> str:
    """Return the version following ``base`` (``X.Y.Z`` or ``vX.Y.Z``).

    ``base`` is returned unchanged when no commit calls for a bump.  An
    invalid ``base`` raises :class:`ValueError`.
    """
    match = _VERSION.match(base.strip())
    if match is None:
        raise ValueError(f"invalid base version: {base!r}")
    major, minor, patch = (int(match.group(part)) for part in ("major", "minor", "patch"))
    level = bump_level(commits)
    if level is None:
        return base.strip()
    if major == 0:
        level = _LEVELS[max(_LEVELS.index(level) - 1, 0)]

    if level == MAJOR:
        major, minor, patch = major + 1, 0, 0
    elif level == MINOR:
        minor, patch = minor + 1, 0
    else:
        patch += 1
    return f"{match.group('prefix')}{major}.{minor}.{patch}"


def _section(commit: Commit) -> str:
    if commit.breaking:
        return SECTIONS[0]
    if commit.type == "feat":
        return SECTIONS[1]
    if commit.type == "fix":
        return SECTIONS[2]
    return SECTIONS[3]


def _entry(commit: Commit) -> str:
    text = f"**{commit.scope}:** {commit.subject}" if commit.scope else commit.subject
    if commit.breaking_note and commit.breaking_note != commit.subject:
        text = f"{text} ({commit.breaking_note})"
    return f"- {text}"


def render_release_notes(version: str, commits: Iterable[str | Commit], date: str | None = None) -> str:
    """Render Markdown release notes for ``version``; empty sections are omitted."""
    title = f"## {version} ({date})" if date else f"## {version}"
    grouped: dict[str, list[Commit]] = {section: [] for section in SECTIONS}
    for commit in _coerce(commits):
        grouped[_section(commit)].append(commit)

    blocks = [title]
    for section in SECTIONS:
        entries = sorted(grouped[section], key=lambda c: (c.scope or "", c.subject, c.type or ""))
        if entries:
            blocks.append(f"### {section}\n\n" + "\n".join(_entry(commit) for commit in entries))
    if len(blocks) == 1:
        blocks.append("_No changes._")
    return "\n\n".join(blocks) + "\n"
