"""Parse Conventional Commits and build SemVer release notes.

Pure standard library.  :func:`parse_commit` turns a commit message into a
:class:`Commit`; a header must look like ``type(scope)!: subject`` where the
scope and ``!`` are optional.  A ``BREAKING CHANGE:`` (or
``BREAKING-CHANGE:``) footer line in the body also marks the commit breaking.
Messages whose header does not match are kept as non-conventional commits:
they are listed under "Other Changes" and never affect the version.

:func:`next_version` bumps a ``MAJOR.MINOR.PATCH`` base version:

- ``>= 1.0.0``: breaking -> major, ``feat`` -> minor, ``fix`` -> patch.
- ``0.x``: every level shifts down one place, because the minor number acts
  as the major one before 1.0: breaking -> minor, ``feat``/``fix`` -> patch.

Commits of any other type do not bump; the base version is returned as is.

:func:`render_release_notes` groups commits into the :data:`SECTIONS` in a
fixed order, keeping input order within each section and omitting empty
sections, so identical inputs always yield identical Markdown.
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
    "Release",
    "build_release",
    "bump_level",
    "next_version",
    "parse_commit",
    "render_release_notes",
]

MAJOR = "major"
MINOR = "minor"
PATCH = "patch"

#: Release note sections, in render order.
SECTIONS = ("Breaking Changes", "Features", "Bug Fixes", "Other Changes")

_HEADER = re.compile(
    r"^(?P<type>[A-Za-z][A-Za-z0-9-]*)"
    r"(?:\((?P<scope>[^()\s][^()]*)\))?"
    r"(?P<bang>!)?: (?P<subject>\S.*)$"
)
_BREAKING_FOOTER = re.compile(r"^BREAKING[ -]CHANGE: (?P<note>\S.*)$")
_VERSION = re.compile(r"^(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)$")
_LEVELS = (MAJOR, MINOR, PATCH)


@dataclass(frozen=True)
class Commit:
    """A parsed commit message.

    ``type`` is ``None`` for non-conventional commits, whose ``subject`` is
    the raw first line.  ``breaking_note`` is the ``BREAKING CHANGE`` footer
    text, or ``None`` when there is no such footer.
    """

    header: str
    subject: str
    type: str | None = None
    scope: str | None = None
    breaking: bool = False
    breaking_note: str | None = None

    @property
    def conventional(self) -> bool:
        return self.type is not None


@dataclass(frozen=True)
class Release:
    """The outcome of :func:`build_release`; ``version`` equals the base
    version when no commit warrants a bump."""

    version: str
    notes: str


def parse_commit(message: str) -> Commit:
    """Parse one commit message into a :class:`Commit`."""
    lines = message.strip().splitlines()
    header = lines[0].strip() if lines else ""
    match = _HEADER.match(header)
    if match is None:
        return Commit(header=header, subject=header)

    breaking_note = None
    for line in lines[1:]:
        footer = _BREAKING_FOOTER.match(line.strip())
        if footer:
            breaking_note = footer.group("note").strip()
            break

    scope = match.group("scope")
    return Commit(
        header=header,
        subject=match.group("subject").strip(),
        type=match.group("type").lower(),
        scope=scope.strip() if scope else None,
        breaking=bool(match.group("bang")) or breaking_note is not None,
        breaking_note=breaking_note,
    )


def bump_level(commits: Iterable[Commit]) -> str | None:
    """Return the highest bump level the commits call for, ignoring 0.x."""
    best = None
    for commit in commits:
        if commit.breaking:
            return MAJOR
        if commit.type == "feat":
            best = MINOR
        elif commit.type == "fix" and best is None:
            best = PATCH
    return best


def next_version(base: str, commits: Iterable[Commit]) -> str:
    """Return the version following ``base`` given ``commits``.

    Raises :class:`ValueError` when ``base`` is not ``MAJOR.MINOR.PATCH``.
    """
    match = _VERSION.match(base)
    if match is None:
        raise ValueError(f"not a MAJOR.MINOR.PATCH version: {base!r}")
    parts = [int(part) for part in match.groups()]

    level = bump_level(commits)
    if level is None:
        return base
    index = _LEVELS.index(level)
    if parts[0] == 0:
        index = min(index + 1, len(_LEVELS) - 1)

    parts[index] += 1
    parts[index + 1 :] = [0] * (len(parts) - index - 1)
    return ".".join(str(part) for part in parts)


def _section(commit: Commit) -> str:
    if commit.breaking:
        return SECTIONS[0]
    if commit.type == "feat":
        return SECTIONS[1]
    if commit.type == "fix":
        return SECTIONS[2]
    return SECTIONS[3]


def _entry(commit: Commit) -> str:
    if commit.breaking:
        text = commit.breaking_note or commit.subject
    elif not commit.conventional:
        text = commit.header
    elif commit.type in ("feat", "fix"):
        text = commit.subject
    else:
        text = f"{commit.subject} ({commit.type})"
    if commit.scope:
        return f"- **{commit.scope}:** {text}"
    return f"- {text}"


def render_release_notes(
    version: str, commits: Iterable[Commit], date: str | None = None
) -> str:
    """Render grouped Markdown release notes for ``version``."""
    grouped: dict[str, list[str]] = {name: [] for name in SECTIONS}
    for commit in commits:
        grouped[_section(commit)].append(_entry(commit))

    title = f"## {version}" + (f" - {date}" if date else "")
    blocks = [title]
    for name in SECTIONS:
        if grouped[name]:
            blocks.append(f"### {name}\n\n" + "\n".join(grouped[name]))
    if len(blocks) == 1:
        blocks.append("_No changes._")
    return "\n\n".join(blocks) + "\n"


def build_release(
    base: str, messages: Iterable[str], date: str | None = None
) -> Release:
    """Parse ``messages`` and build the next version and its release notes."""
    commits = [parse_commit(message) for message in messages]
    version = next_version(base, commits)
    return Release(version, render_release_notes(version, commits, date))
