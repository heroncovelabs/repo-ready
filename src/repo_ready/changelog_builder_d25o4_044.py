"""Parse Conventional Commits and build SemVer release notes.

Pure standard library.  The three building blocks are:

- :func:`parse_commit` turns one commit message into a :class:`Commit`.
  Messages whose header is not ``type(scope)!: subject`` are kept as
  non-conventional commits so they still show up in the notes.
- :func:`next_version` computes the next ``MAJOR.MINOR.PATCH`` version from a
  base version and the parsed commits.  Before 1.0.0 the bumps shift down one
  level: a breaking change bumps the minor version and a feature or fix bumps
  the patch version.  Without any feature, fix or breaking change the base
  version is returned unchanged.
- :func:`render_release_notes` renders grouped Markdown: breaking changes,
  features, fixes, then other changes.  Entries within a group are sorted, so
  the output does not depend on the order of the input commits.

:func:`build_release` ties them together for a list of raw messages.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass

__all__ = [
    "Commit",
    "Release",
    "build_release",
    "next_version",
    "parse_commit",
    "render_release_notes",
]

_HEADER = re.compile(
    r"^(?P<type>[A-Za-z][A-Za-z0-9-]*)"
    r"(?:\((?P<scope>[^()\s][^()]*)\))?"
    r"(?P<bang>!)?: (?P<subject>\S.*)$"
)
_BREAKING_FOOTER = re.compile(r"^BREAKING[ -]CHANGE: (?P<note>\S.*)$")
_FOOTER_TOKEN = re.compile(r"^(?:BREAKING[ -]CHANGE|[A-Za-z][A-Za-z0-9-]*)(?:: | #)")
_VERSION = re.compile(r"^(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)$")


@dataclass(frozen=True)
class Commit:
    """One parsed commit message.

    ``type`` and ``scope`` are ``None`` for non-conventional commits, whose
    ``subject`` is the first line of the message.  ``breaking_notes`` holds the
    text of every ``BREAKING CHANGE`` footer.
    """

    subject: str
    type: str | None = None
    scope: str | None = None
    breaking: bool = False
    breaking_notes: tuple[str, ...] = ()

    @property
    def conventional(self) -> bool:
        return self.type is not None


@dataclass(frozen=True)
class Release:
    """The computed next version and its Markdown release notes."""

    version: str
    notes: str


def parse_commit(message: str) -> Commit:
    """Parse one commit message; non-conventional messages are kept as-is."""
    lines = message.strip().splitlines()
    header = lines[0].strip() if lines else ""
    match = _HEADER.match(header)
    if match is None:
        return Commit(subject=header)

    notes = _breaking_notes(lines[1:])
    scope = match.group("scope")
    return Commit(
        subject=match.group("subject").strip(),
        type=match.group("type").lower(),
        scope=scope.strip() if scope else None,
        breaking=bool(match.group("bang")) or bool(notes),
        breaking_notes=notes,
    )


def _breaking_notes(body: list[str]) -> tuple[str, ...]:
    """Collect ``BREAKING CHANGE`` footers, joining their continuation lines."""
    notes: list[list[str]] = []
    collecting = False
    for raw in body:
        line = raw.strip()
        footer = _BREAKING_FOOTER.match(line)
        if footer is not None:
            notes.append([footer.group("note")])
            collecting = True
        elif not line or _FOOTER_TOKEN.match(line):
            collecting = False
        elif collecting:
            notes[-1].append(line)
    return tuple(" ".join(parts) for parts in notes)


def next_version(base: str, commits: Iterable[Commit]) -> str:
    """Return the version following ``base`` for ``commits``.

    Raises :class:`ValueError` when ``base`` is not ``MAJOR.MINOR.PATCH``.
    """
    match = _VERSION.match(base)
    if match is None:
        raise ValueError(f"invalid base version: {base!r}")
    major, minor, patch = (int(part) for part in match.groups())

    commits = list(commits)
    breaking = any(commit.breaking for commit in commits)
    feature = any(commit.type == "feat" for commit in commits)
    fix = any(commit.type == "fix" for commit in commits)

    if major == 0:
        if breaking:
            return f"0.{minor + 1}.0"
        if feature or fix:
            return f"0.{minor}.{patch + 1}"
        return base
    if breaking:
        return f"{major + 1}.0.0"
    if feature:
        return f"{major}.{minor + 1}.0"
    if fix:
        return f"{major}.{minor}.{patch + 1}"
    return base


def render_release_notes(version: str, commits: Iterable[Commit]) -> str:
    """Render grouped Markdown release notes for ``version``.

    Each commit appears in exactly one group; breaking commits are listed only
    under "Breaking changes", with their footer notes when present.
    """
    breaking: list[str] = []
    features: list[str] = []
    fixes: list[str] = []
    other: list[str] = []
    for commit in commits:
        if commit.breaking:
            for text in commit.breaking_notes or (commit.subject,):
                breaking.append(_entry(commit.scope, text))
        elif commit.type == "feat":
            features.append(_entry(commit.scope, commit.subject))
        elif commit.type == "fix":
            fixes.append(_entry(commit.scope, commit.subject))
        else:
            other.append(_other_entry(commit))

    sections = [
        ("Breaking changes", breaking),
        ("Features", features),
        ("Fixes", fixes),
        ("Other changes", other),
    ]
    blocks = [f"## {version}"]
    for title, entries in sections:
        if entries:
            items = "\n".join(f"- {entry}" for entry in sorted(entries))
            blocks.append(f"### {title}\n\n{items}")
    if len(blocks) == 1:
        blocks.append("_No changes._")
    return "\n\n".join(blocks) + "\n"


def _entry(scope: str | None, text: str) -> str:
    return f"**{scope}:** {text}" if scope else text


def _other_entry(commit: Commit) -> str:
    if not commit.conventional:
        return commit.subject
    scope = f"({commit.scope})" if commit.scope else ""
    return f"{commit.type}{scope}: {commit.subject}"


def build_release(base: str, messages: Iterable[str]) -> Release:
    """Parse ``messages`` and return the next version with its release notes."""
    commits = [parse_commit(message) for message in messages]
    version = next_version(base, commits)
    return Release(version=version, notes=render_release_notes(version, commits))
