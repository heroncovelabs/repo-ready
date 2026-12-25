"""Build SemVer release notes and next versions from Conventional Commits.

Pure standard library.

- :func:`parse_commit` turns one commit message into a :class:`Commit`.  The
  header must look like ``type(scope)!: subject``; scope and ``!`` are
  optional.  A ``BREAKING CHANGE:`` (or ``BREAKING-CHANGE:``) footer line in
  the body also marks the commit as breaking.  Messages that do not match are
  kept as non-conventional commits whose subject is the first line.
- :func:`next_version` bumps a ``MAJOR.MINOR.PATCH`` base version: breaking
  changes bump major, ``feat`` bumps minor, ``fix`` bumps patch and anything
  else leaves the version unchanged.  Before 1.0.0 (``0.x``) a breaking change
  bumps minor instead of major, so ``0.x`` never leaves pre-1.0 on its own.
- :func:`render_release_notes` renders grouped Markdown in a fixed section
  order (:data:`SECTIONS`); entries within a section are sorted by scope then
  subject, so the output does not depend on commit order.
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
SECTIONS: tuple[str, ...] = ("Breaking Changes", "Features", "Bug Fixes", "Other Changes")

_HEADER_RE = re.compile(
    r"^(?P<type>[A-Za-z][A-Za-z0-9-]*)"
    r"(?:\((?P<scope>[^()\s]+)\))?"
    r"(?P<bang>!)?"
    r": (?P<subject>\S.*)$"
)
_BREAKING_FOOTER_RE = re.compile(r"^BREAKING[ -]CHANGE: *(?P<note>\S.*)$")
_VERSION_RE = re.compile(r"^v?(?P<major>0|[1-9]\d*)\.(?P<minor>0|[1-9]\d*)\.(?P<patch>0|[1-9]\d*)$")


@dataclass(frozen=True)
class Commit:
    """One parsed commit; ``type`` is ``None`` for non-conventional messages."""

    type: str | None
    scope: str | None
    subject: str
    breaking: bool = False
    breaking_notes: tuple[str, ...] = ()

    @property
    def conventional(self) -> bool:
        return self.type is not None


def parse_commit(message: str) -> Commit:
    """Parse one commit message into a :class:`Commit`."""
    lines = message.strip().splitlines()
    header = lines[0].strip() if lines else ""
    notes = tuple(
        match.group("note").strip()
        for match in (_BREAKING_FOOTER_RE.match(line.strip()) for line in lines[1:])
        if match
    )
    match = _HEADER_RE.match(header)
    if match is None:
        return Commit(type=None, scope=None, subject=header)
    return Commit(
        type=match.group("type").lower(),
        scope=match.group("scope"),
        subject=match.group("subject").strip(),
        breaking=bool(match.group("bang")) or bool(notes),
        breaking_notes=notes,
    )


def _as_commits(commits: Iterable[str | Commit]) -> list[Commit]:
    return [c if isinstance(c, Commit) else parse_commit(c) for c in commits]


def next_version(base: str, commits: Iterable[str | Commit]) -> str:
    """Return the next ``MAJOR.MINOR.PATCH`` version after ``base``.

    ``base`` may carry a leading ``v``; the result never does.  Raises
    :class:`ValueError` for a malformed base version.
    """
    match = _VERSION_RE.match(base.strip())
    if match is None:
        raise ValueError(f"invalid base version: {base!r}")
    major, minor, patch = (int(match.group(part)) for part in ("major", "minor", "patch"))
    parsed = _as_commits(commits)

    if any(c.breaking for c in parsed):
        if major == 0:
            return f"0.{minor + 1}.0"
        return f"{major + 1}.0.0"
    if any(c.type == "feat" for c in parsed):
        return f"{major}.{minor + 1}.0"
    if any(c.type == "fix" for c in parsed):
        return f"{major}.{minor}.{patch + 1}"
    return f"{major}.{minor}.{patch}"


def _section(commit: Commit) -> str:
    if commit.breaking:
        return "Breaking Changes"
    if commit.type == "feat":
        return "Features"
    if commit.type == "fix":
        return "Bug Fixes"
    return "Other Changes"


def _entry(commit: Commit) -> str:
    prefix = f"**{commit.scope}:** " if commit.scope else ""
    lines = [f"- {prefix}{commit.subject}"]
    lines.extend(f"  - {note}" for note in commit.breaking_notes)
    return "\n".join(lines)


def render_release_notes(version: str, commits: Iterable[str | Commit]) -> str:
    """Render grouped Markdown release notes for ``version``.

    Each commit appears once: breaking commits only under "Breaking Changes",
    with their footer notes as nested bullets.  Empty sections are omitted.
    """
    grouped: dict[str, list[Commit]] = {title: [] for title in SECTIONS}
    for commit in _as_commits(commits):
        grouped[_section(commit)].append(commit)

    out = [f"## {version}"]
    for title in SECTIONS:
        entries = sorted(
            grouped[title],
            key=lambda c: (c.scope or "", c.subject, c.type or "", c.breaking_notes),
        )
        if entries:
            out.append(f"### {title}")
            out.append("\n".join(_entry(c) for c in entries))
    if len(out) == 1:
        out.append("_No changes._")
    return "\n\n".join(out) + "\n"
