"""Parse Conventional Commits and build SemVer release notes.

Pure standard library.

- :func:`parse_commit` turns one commit message into a :class:`Commit`.  A
  header of the form ``type(scope)!: subject`` is conventional; anything else
  is kept as a non-conventional commit whose subject is the first line.  A
  ``BREAKING CHANGE:`` (or ``BREAKING-CHANGE:``) footer marks the commit as
  breaking just like ``!`` does, and its text becomes the breaking note.
- :func:`next_version` computes the next ``MAJOR.MINOR.PATCH`` version from a
  base version and a list of commits.  Breaking changes bump major, ``feat``
  bumps minor, ``fix`` and ``perf`` bump patch; other commits do not bump.
  While the major version is ``0`` a breaking change bumps minor instead.
- :func:`render_release_notes` renders grouped Markdown.  Sections appear in
  :data:`SECTIONS` order, empty sections are omitted and entries are sorted by
  scope then subject, so the same commits always render the same text.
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
    "render_release_notes",
]

#: Release-note section titles, in render order.
SECTIONS: tuple[str, ...] = ("Breaking Changes", "Features", "Bug Fixes", "Other Changes")

_HEADER = re.compile(
    r"^(?P<type>[A-Za-z]+)(?:\((?P<scope>[^()\s]+)\))?(?P<bang>!)?: (?P<subject>\S.*)$"
)
_BREAKING_FOOTER = re.compile(r"^BREAKING[ -]CHANGE: ?(?P<note>.*)$")
_VERSION = re.compile(r"^(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)$")
_PATCH_TYPES = frozenset({"fix", "perf"})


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
    note = _breaking_note(lines[1:])
    return Commit(
        type=match["type"].lower(),
        scope=match["scope"],
        subject=match["subject"].strip(),
        breaking=bool(match["bang"]) or note is not None,
        breaking_note=note,
    )


def _breaking_note(body: list[str]) -> str | None:
    """Return the ``BREAKING CHANGE`` footer text, joined with its continuation lines."""
    for index, line in enumerate(body):
        found = _BREAKING_FOOTER.match(line)
        if found is None:
            continue
        parts = [found["note"].strip()]
        for continuation in body[index + 1 :]:
            if not continuation.strip():
                break
            parts.append(continuation.strip())
        return " ".join(part for part in parts if part)
    return None


def _as_commits(commits: Iterable[str | Commit]) -> list[Commit]:
    return [c if isinstance(c, Commit) else parse_commit(c) for c in commits]


def bump_level(commits: Iterable[str | Commit]) -> str | None:
    """Return ``"major"``, ``"minor"``, ``"patch"`` or ``None`` for ``commits``."""
    parsed = _as_commits(commits)
    if any(c.breaking for c in parsed):
        return "major"
    if any(c.type == "feat" for c in parsed):
        return "minor"
    if any(c.type in _PATCH_TYPES for c in parsed):
        return "patch"
    return None


def next_version(base: str, commits: Iterable[str | Commit]) -> str:
    """Return the version following ``base`` after releasing ``commits``.

    Raises :class:`ValueError` when ``base`` is not ``MAJOR.MINOR.PATCH``.
    """
    match = _VERSION.match(base)
    if match is None:
        raise ValueError(f"invalid base version: {base!r}")
    major, minor, patch = (int(part) for part in match.groups())
    level = bump_level(commits)
    if level == "major" and major == 0:
        level = "minor"
    if level == "major":
        return f"{major + 1}.0.0"
    if level == "minor":
        return f"{major}.{minor + 1}.0"
    if level == "patch":
        return f"{major}.{minor}.{patch + 1}"
    return base


def _section(commit: Commit) -> str:
    if commit.breaking:
        return "Breaking Changes"
    if commit.type == "feat":
        return "Features"
    if commit.type == "fix":
        return "Bug Fixes"
    return "Other Changes"


def _entry(commit: Commit) -> str:
    scope = f"**{commit.scope}:** " if commit.scope else ""
    line = f"- {scope}{commit.subject}"
    if commit.breaking_note:
        line += f"\n  - {commit.breaking_note}"
    return line


def render_release_notes(version: str, commits: Iterable[str | Commit]) -> str:
    """Render grouped Markdown release notes for ``version``."""
    grouped: dict[str, list[Commit]] = {title: [] for title in SECTIONS}
    for commit in _as_commits(commits):
        grouped[_section(commit)].append(commit)
    blocks = [f"## {version}"]
    for title in SECTIONS:
        entries = sorted(
            grouped[title], key=lambda c: (c.scope or "", c.subject, c.breaking_note or "")
        )
        if entries:
            blocks.append(f"### {title}\n\n" + "\n".join(_entry(c) for c in entries))
    if len(blocks) == 1:
        blocks.append("_No changes._")
    return "\n\n".join(blocks) + "\n"
