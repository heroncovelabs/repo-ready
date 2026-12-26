"""Parse Conventional Commits and build SemVer release notes from them.

Pure standard library.

- :func:`parse_commit` turns one commit message into a :class:`Commit`.  The
  header ``type(scope)!: subject`` follows Conventional Commits 1.0.0; the
  scope and ``!`` are optional, and a ``BREAKING CHANGE:`` (or
  ``BREAKING-CHANGE:``) footer in the body also marks the commit breaking.
  Messages whose header does not match are kept as non-conventional commits
  with the header as subject.
- :func:`next_version` bumps a ``MAJOR.MINOR.PATCH`` base version: breaking
  changes bump major, ``feat`` bumps minor, ``fix`` bumps patch, and anything
  else leaves the version unchanged.  Before 1.0.0 every bump shifts down one
  level (breaking bumps minor, ``feat`` bumps patch), as is customary for
  ``0.x`` releases.
- :func:`render_release_notes` renders Markdown grouped into
  :data:`SECTIONS` order.  Entries within a section are sorted by scope
  (unscoped first), subject and type, and empty sections are omitted, so
  the same commits always render the same text regardless of input order.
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
    "next_version",
    "parse_commit",
    "render_release_notes",
]

#: Release note sections, in render order.
BREAKING = "Breaking Changes"
FEATURES = "Features"
FIXES = "Bug Fixes"
OTHER = "Other Changes"
SECTIONS: tuple[str, ...] = (BREAKING, FEATURES, FIXES, OTHER)

_HEADER = re.compile(
    r"^(?P<type>[A-Za-z][A-Za-z0-9-]*)"
    r"(?:\((?P<scope>[^()\s][^()]*)\))?"
    r"(?P<bang>!)?: (?P<subject>\S.*)$"
)
_BREAKING_FOOTER = re.compile(r"^BREAKING[ -]CHANGE: (?P<note>.*)$")
_ANY_FOOTER = re.compile(r"^(?:BREAKING[ -]CHANGE|[A-Za-z][A-Za-z0-9-]*)(?:: | #)")
_VERSION = re.compile(r"^(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)$")


@dataclass(frozen=True)
class Commit:
    """One parsed commit message.

    ``type`` is ``None`` for non-conventional commits; ``breaking_notes``
    holds the text of every breaking-change footer, in message order.
    """

    type: str | None
    scope: str | None
    subject: str
    breaking: bool = False
    breaking_notes: tuple[str, ...] = ()

    @property
    def conventional(self) -> bool:
        return self.type is not None


def parse_commit(message: str) -> Commit:
    """Parse ``message`` into a :class:`Commit`.

    Raises :class:`TypeError` for non-strings and :class:`ValueError` for
    blank messages.
    """
    if not isinstance(message, str):
        raise TypeError(f"commit message must be a string, got {type(message).__name__}")
    lines = message.strip().splitlines()
    if not lines:
        raise ValueError("commit message is empty")

    header = lines[0].strip()
    match = _HEADER.match(header)
    if match is None:
        return Commit(type=None, scope=None, subject=header)

    notes = _breaking_notes(lines[1:])
    scope = match.group("scope")
    return Commit(
        type=match.group("type").lower(),
        scope=scope.strip() if scope else None,
        subject=match.group("subject").strip(),
        breaking=bool(match.group("bang")) or bool(notes),
        breaking_notes=notes,
    )


def _breaking_notes(body: list[str]) -> tuple[str, ...]:
    """Collect breaking-change footers, joining their continuation lines."""
    notes: list[list[str]] = []
    current: list[str] | None = None
    for line in body:
        text = line.strip()
        footer = _BREAKING_FOOTER.match(text)
        if footer is not None:
            current = [footer.group("note").strip()]
            notes.append(current)
        elif not text or _ANY_FOOTER.match(text):
            current = None
        elif current is not None:
            current.append(text)
    return tuple(" ".join(part for part in note if part) for note in notes)


def _as_commits(commits: Iterable[str | Commit]) -> list[Commit]:
    return [c if isinstance(c, Commit) else parse_commit(c) for c in commits]


def next_version(base: str, commits: Iterable[str | Commit]) -> str:
    """Return the version following ``base`` after releasing ``commits``.

    ``commits`` may mix raw messages and parsed :class:`Commit` objects.
    Raises :class:`ValueError` when ``base`` is not ``MAJOR.MINOR.PATCH``.
    """
    match = _VERSION.match(base) if isinstance(base, str) else None
    if match is None:
        raise ValueError(f"base version must be MAJOR.MINOR.PATCH, got {base!r}")
    major, minor, patch = (int(part) for part in match.groups())

    parsed = _as_commits(commits)
    if any(c.breaking for c in parsed):
        level = 0
    elif any(c.type == "feat" for c in parsed):
        level = 1
    elif any(c.type == "fix" for c in parsed):
        level = 2
    else:
        return base

    if major == 0:
        level = min(level + 1, 2)
    if level == 0:
        return f"{major + 1}.0.0"
    if level == 1:
        return f"{major}.{minor + 1}.0"
    return f"{major}.{minor}.{patch + 1}"


def _section(commit: Commit) -> str:
    if commit.breaking:
        return BREAKING
    if commit.type == "feat":
        return FEATURES
    if commit.type == "fix":
        return FIXES
    return OTHER


def _sort_key(commit: Commit) -> tuple[str, str, str, tuple[str, ...]]:
    return (commit.scope or "", commit.subject, commit.type or "", commit.breaking_notes)


def _entry(commit: Commit) -> str:
    text = f"**{commit.scope}:** {commit.subject}" if commit.scope else commit.subject
    for note in commit.breaking_notes:
        if note and note != commit.subject:
            text += f" ({note})"
    return f"- {text}"


def render_release_notes(version: str, commits: Iterable[str | Commit]) -> str:
    """Render Markdown release notes for ``version`` from ``commits``.

    Breaking commits are listed only under :data:`BREAKING`; non-conventional
    commits and unrecognised types fall under :data:`OTHER`.
    """
    grouped: dict[str, list[Commit]] = {section: [] for section in SECTIONS}
    for commit in _as_commits(commits):
        grouped[_section(commit)].append(commit)

    lines = [f"## {version}"]
    for section in SECTIONS:
        ordered = sorted(grouped[section], key=_sort_key)
        entries = [_entry(c) for c in ordered]
        if entries:
            lines += ["", f"### {section}", "", *entries]
    return "\n".join(lines) + "\n"
