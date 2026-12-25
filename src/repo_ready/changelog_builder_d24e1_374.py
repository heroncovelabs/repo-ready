"""Parse Conventional Commits and build SemVer bumps and release notes.

Pure standard library.  :func:`parse_commit` turns a raw commit message into a
:class:`ConventionalCommit`.  A header of the form ``type(scope)!: subject``
is conventional; the scope and ``!`` are optional.  A ``BREAKING CHANGE:`` (or
``BREAKING-CHANGE:``) footer also marks the commit as breaking and its text
becomes :attr:`ConventionalCommit.breaking_note`.  Any other message is kept
as a non-conventional commit whose subject is its first line.

:func:`next_version` computes the next ``MAJOR.MINOR.PATCH`` from a base
version and a commit list:

- a breaking change bumps major (minor while the base is ``0.x``);
- a ``feat`` bumps minor;
- a ``fix`` or ``perf`` bumps patch;
- anything else, including non-conventional commits, does not bump, and the
  base version is returned unchanged.

:func:`render_release_notes` renders grouped Markdown in the fixed order of
:data:`SECTIONS`.  Entries within a section are sorted by scope (unscoped
first) and subject, so the output does not depend on commit order.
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
    "ConventionalCommit",
    "bump_level",
    "next_version",
    "parse_commit",
    "parse_version",
    "render_release_notes",
]

#: Bump levels, from most to least significant.
MAJOR = "major"
MINOR = "minor"
PATCH = "patch"
_LEVEL_RANK = {MAJOR: 3, MINOR: 2, PATCH: 1}

#: Release-note section titles, in render order.
SECTIONS: tuple[str, ...] = ("Breaking Changes", "Features", "Bug Fixes", "Other Changes")

_PATCH_TYPES = frozenset({"fix", "perf"})
_HEADER_RE = re.compile(
    r"^(?P<type>[A-Za-z][A-Za-z0-9-]*)"
    r"(?:\((?P<scope>[^()\r\n]*)\))?"
    r"(?P<bang>!)?"
    r": (?P<subject>\S.*)$"
)
_BREAKING_FOOTER_RE = re.compile(r"^BREAKING[ -]CHANGE: ?(?P<note>.*)$")
_FOOTER_RE = re.compile(r"^(?:[A-Za-z][A-Za-z0-9-]*|BREAKING CHANGE)(?:: | #)")
_VERSION_RE = re.compile(r"^v?(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)$")


@dataclass(frozen=True)
class ConventionalCommit:
    """One parsed commit message.

    ``type`` is lower-cased and is ``None`` for a non-conventional message;
    ``scope`` is ``None`` when absent or empty.
    """

    type: str | None
    scope: str | None
    subject: str
    breaking: bool = False
    breaking_note: str | None = None

    @property
    def conventional(self) -> bool:
        return self.type is not None


def parse_commit(message: str) -> ConventionalCommit:
    """Parse ``message`` as a Conventional Commit."""
    if not isinstance(message, str):
        raise TypeError("commit message must be a string")
    lines = message.strip().splitlines()
    header = lines[0].strip() if lines else ""
    match = _HEADER_RE.match(header)
    if match is None:
        return ConventionalCommit(type=None, scope=None, subject=header)

    note = _breaking_note(lines[1:])
    scope = (match.group("scope") or "").strip() or None
    return ConventionalCommit(
        type=match.group("type").lower(),
        scope=scope,
        subject=match.group("subject").strip(),
        breaking=match.group("bang") is not None or note is not None,
        breaking_note=note,
    )


def _breaking_note(body: list[str]) -> str | None:
    """Return the ``BREAKING CHANGE`` footer text from ``body``, if any.

    The note continues over following lines until a blank line or another
    footer token.
    """
    for index, line in enumerate(body):
        match = _BREAKING_FOOTER_RE.match(line)
        if match is None:
            continue
        parts = [match.group("note").strip()]
        for follow in body[index + 1 :]:
            if not follow.strip() or _FOOTER_RE.match(follow):
                break
            parts.append(follow.strip())
        return " ".join(part for part in parts if part)
    return None


def parse_version(version: str) -> tuple[int, int, int]:
    """Parse ``MAJOR.MINOR.PATCH`` (optionally prefixed with ``v``)."""
    match = _VERSION_RE.match(version.strip()) if isinstance(version, str) else None
    if match is None:
        raise ValueError(f"not a MAJOR.MINOR.PATCH version: {version!r}")
    major, minor, patch = (int(part) for part in match.groups())
    return major, minor, patch


def _coerce(commits: Iterable[str | ConventionalCommit]) -> list[ConventionalCommit]:
    return [c if isinstance(c, ConventionalCommit) else parse_commit(c) for c in commits]


def _commit_level(commit: ConventionalCommit) -> str | None:
    if commit.breaking:
        return MAJOR
    if commit.type == "feat":
        return MINOR
    if commit.type in _PATCH_TYPES:
        return PATCH
    return None


def bump_level(commits: Iterable[str | ConventionalCommit]) -> str | None:
    """Return the highest bump level the commits call for, or ``None``."""
    levels = [level for c in _coerce(commits) if (level := _commit_level(c))]
    return max(levels, key=_LEVEL_RANK.__getitem__, default=None)


def next_version(base: str, commits: Iterable[str | ConventionalCommit]) -> str:
    """Return the version following ``base`` for ``commits``.

    While ``base`` is ``0.x``, a breaking change bumps minor instead of major.
    """
    major, minor, patch = parse_version(base)
    level = bump_level(commits)
    if level == MAJOR and major == 0:
        level = MINOR
    if level == MAJOR:
        return f"{major + 1}.0.0"
    if level == MINOR:
        return f"{major}.{minor + 1}.0"
    if level == PATCH:
        return f"{major}.{minor}.{patch + 1}"
    return f"{major}.{minor}.{patch}"


def _section(commit: ConventionalCommit) -> str:
    if commit.breaking:
        return "Breaking Changes"
    if commit.type == "feat":
        return "Features"
    if commit.type == "fix":
        return "Bug Fixes"
    return "Other Changes"


def _entry(commit: ConventionalCommit) -> str:
    prefix = f"**{commit.scope}:** " if commit.scope else ""
    line = f"- {prefix}{commit.subject}"
    if commit.breaking_note:
        line += f"\n  - {commit.breaking_note}"
    return line


def _sort_key(commit: ConventionalCommit) -> tuple[bool, str, str, str]:
    return (
        commit.scope is not None,
        commit.scope or "",
        commit.subject,
        commit.breaking_note or "",
    )


def render_release_notes(version: str, commits: Iterable[str | ConventionalCommit]) -> str:
    """Render Markdown release notes for ``version`` grouped by :data:`SECTIONS`.

    Empty sections are omitted; with no commits at all a ``No changes.`` line
    is rendered instead.
    """
    grouped: dict[str, list[ConventionalCommit]] = {title: [] for title in SECTIONS}
    for commit in _coerce(commits):
        grouped[_section(commit)].append(commit)

    blocks = [f"## {version}"]
    for title in SECTIONS:
        entries = sorted(grouped[title], key=_sort_key)
        if entries:
            blocks.append(f"### {title}\n\n" + "\n".join(_entry(c) for c in entries))
    if len(blocks) == 1:
        blocks.append("No changes.")
    return "\n\n".join(blocks) + "\n"
