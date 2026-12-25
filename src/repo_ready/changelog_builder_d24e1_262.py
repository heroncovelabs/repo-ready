"""Parse Conventional Commits and build SemVer release notes from them.

Pure standard library.

- :func:`parse_commit` turns one commit message into a :class:`Commit`.  The
  header must look like ``type(scope)!: subject`` (scope and ``!`` optional);
  a ``BREAKING CHANGE:`` or ``BREAKING-CHANGE:`` footer in the body also marks
  the commit as breaking.  Messages without such a header are kept as
  non-conventional commits that never trigger a version bump.
- :func:`next_version` bumps a ``MAJOR.MINOR.PATCH`` base version: breaking
  changes bump major, ``feat`` bumps minor and ``fix`` bumps patch.  Before
  1.0.0 everything shifts down one level: breaking changes bump minor and
  ``feat``/``fix`` bump patch.  Without releasable commits the base is kept.
- :func:`render_release_notes` renders Markdown grouped into
  :data:`SECTIONS`, in that order.  Entries within a section are sorted by
  scope then subject, so the output does not depend on commit order.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass

__all__ = [
    "BREAKING",
    "FEATURES",
    "FIXES",
    "OTHER",
    "SECTIONS",
    "Commit",
    "bump_level",
    "build_changelog",
    "next_version",
    "parse_commit",
    "render_release_notes",
]

#: Release-note sections, in render order.
BREAKING = "Breaking Changes"
FEATURES = "Features"
FIXES = "Bug Fixes"
OTHER = "Other Changes"
SECTIONS: tuple[str, ...] = (BREAKING, FEATURES, FIXES, OTHER)

_HEADER = re.compile(
    r"^(?P<type>[A-Za-z][A-Za-z0-9-]*)"
    r"(?:\((?P<scope>[^()\r\n]+)\))?"
    r"(?P<bang>!)?: (?P<subject>\S.*)$"
)
_BREAKING_FOOTER = re.compile(r"^BREAKING[ -]CHANGE: ?(?P<note>.*)$")
_FOOTER = re.compile(r"^(?:BREAKING[ -]CHANGE|[A-Za-z][A-Za-z0-9-]*)(?:: | #)")
_VERSION = re.compile(r"^(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)$")


@dataclass(frozen=True)
class Commit:
    """One parsed commit; ``type`` is ``None`` for non-conventional messages."""

    type: str | None
    scope: str | None
    subject: str
    breaking: bool = False
    breaking_note: str | None = None

    @property
    def conventional(self) -> bool:
        return self.type is not None


def parse_commit(message: str) -> Commit:
    """Parse a commit message into a :class:`Commit`."""
    lines = message.strip().splitlines()
    header = lines[0].strip() if lines else ""
    match = _HEADER.match(header)
    if match is None:
        return Commit(type=None, scope=None, subject=header)
    scope = match.group("scope")
    note = _breaking_note(lines[1:])
    return Commit(
        type=match.group("type").lower(),
        scope=scope.strip() if scope else None,
        subject=match.group("subject").strip(),
        breaking=bool(match.group("bang")) or note is not None,
        breaking_note=note or None,
    )


def _breaking_note(body: list[str]) -> str | None:
    """Return the ``BREAKING CHANGE`` footer text, or ``None`` if absent."""
    for index, line in enumerate(body):
        match = _BREAKING_FOOTER.match(line)
        if match is None:
            continue
        parts = [match.group("note").strip()]
        for continuation in body[index + 1 :]:
            if _FOOTER.match(continuation):
                break
            parts.append(continuation.strip())
        return " ".join(part for part in parts if part)
    return None


def _coerce(commits: Iterable[str | Commit]) -> list[Commit]:
    return [c if isinstance(c, Commit) else parse_commit(c) for c in commits]


def bump_level(commits: Iterable[str | Commit]) -> str | None:
    """Return ``"major"``, ``"minor"``, ``"patch"`` or ``None`` (no release)."""
    parsed = _coerce(commits)
    if any(c.breaking for c in parsed):
        return "major"
    if any(c.type == "feat" for c in parsed):
        return "minor"
    if any(c.type == "fix" for c in parsed):
        return "patch"
    return None


def next_version(base: str, commits: Iterable[str | Commit]) -> str:
    """Return the version following ``base`` once ``commits`` are released."""
    match = _VERSION.match(base)
    if match is None:
        raise ValueError(f"not a MAJOR.MINOR.PATCH version: {base!r}")
    major, minor, patch = (int(part) for part in match.groups())
    level = bump_level(commits)
    if major == 0 and level is not None:
        level = "minor" if level == "major" else "patch"
    if level == "major":
        return f"{major + 1}.0.0"
    if level == "minor":
        return f"{major}.{minor + 1}.0"
    if level == "patch":
        return f"{major}.{minor}.{patch + 1}"
    return base


def _section(commit: Commit) -> str:
    if commit.breaking:
        return BREAKING
    if commit.type == "feat":
        return FEATURES
    if commit.type == "fix":
        return FIXES
    return OTHER


def _entry(commit: Commit) -> str:
    prefix = f"**{commit.scope}:** " if commit.scope else ""
    line = f"- {prefix}{commit.subject}"
    if commit.breaking_note:
        line += f"\n  - {commit.breaking_note}"
    return line


def render_release_notes(
    version: str, commits: Iterable[str | Commit], date: str | None = None
) -> str:
    """Render Markdown release notes for ``version`` grouped by section."""
    grouped: dict[str, list[Commit]] = {section: [] for section in SECTIONS}
    for commit in _coerce(commits):
        grouped[_section(commit)].append(commit)
    title = f"## {version} ({date})" if date else f"## {version}"
    blocks = [title]
    for section in SECTIONS:
        entries = sorted(grouped[section], key=lambda c: (c.scope or "", c.subject))
        if entries:
            blocks.append(f"### {section}\n\n" + "\n".join(_entry(c) for c in entries))
    if len(blocks) == 1:
        blocks.append("_No changes._")
    return "\n\n".join(blocks) + "\n"


def build_changelog(
    base: str, messages: Iterable[str], date: str | None = None
) -> tuple[str, str]:
    """Return ``(next_version, release_notes)`` for ``messages`` after ``base``."""
    commits = _coerce(messages)
    version = next_version(base, commits)
    return version, render_release_notes(version, commits, date)
