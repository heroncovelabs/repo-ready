"""Parse Conventional Commits and build SemVer release notes.

Pure standard library.

- :func:`parse_commit` turns a commit message into a :class:`Commit`.  A header
  of the form ``type(scope)!: subject`` is conventional; the scope and ``!`` are
  optional.  A ``BREAKING CHANGE:`` (or ``BREAKING-CHANGE:``) footer also marks
  the commit as breaking and its text becomes the commit's ``breaking_note``.
  Any other message is kept as a non-conventional commit whose subject is the
  first line.
- :func:`next_version` bumps a ``MAJOR.MINOR.PATCH`` base version.  From 1.0.0
  on, a breaking change bumps major, a ``feat`` bumps minor and a ``fix`` bumps
  patch.  Before 1.0.0 the public API is unstable, so every level shifts down:
  a breaking change bumps minor and a ``feat`` or ``fix`` bumps patch.  Other
  types and non-conventional commits never bump the version.
- :func:`render_release_notes` renders Markdown grouped into Breaking Changes,
  Features, Bug Fixes and Other Changes, in that order.  Each commit appears in
  exactly one group and entries are sorted by scope then subject, so the output
  does not depend on commit order.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

__all__ = [
    "MAJOR",
    "MINOR",
    "PATCH",
    "Commit",
    "build_release",
    "bump_level",
    "next_version",
    "parse_commit",
    "render_release_notes",
]

#: Bump levels returned by :func:`bump_level`.
MAJOR = "major"
MINOR = "minor"
PATCH = "patch"

_HEADER = re.compile(
    r"^(?P<type>[A-Za-z]+)"
    r"(?:\((?P<scope>[^()\r\n]*[^()\s][^()\r\n]*)\))?"
    r"(?P<bang>!)?"
    r": (?P<subject>.*\S.*)$"
)
_BREAKING_FOOTER = re.compile(r"^BREAKING[ -]CHANGE: ?(?P<note>.*)$")
_VERSION = re.compile(r"^v?(?P<major>\d+)\.(?P<minor>\d+)\.(?P<patch>\d+)$")

_BREAKING_SECTION = "Breaking Changes"
_SECTIONS: tuple[tuple[str, str], ...] = (
    ("feat", "Features"),
    ("fix", "Bug Fixes"),
)
_OTHER_SECTION = "Other Changes"


@dataclass(frozen=True)
class Commit:
    """One parsed commit message.

    ``type`` is lower-cased and ``None`` for a non-conventional message.
    ``breaking_note`` holds the ``BREAKING CHANGE`` footer text, if any.
    """

    subject: str
    type: str | None = None
    scope: str | None = None
    breaking: bool = False
    breaking_note: str | None = None

    @property
    def conventional(self) -> bool:
        return self.type is not None


def parse_commit(message: str) -> Commit:
    """Parse ``message`` as a Conventional Commit, falling back to plain text."""
    lines = message.strip().splitlines()
    header = lines[0].strip() if lines else ""
    match = _HEADER.match(header)
    if match is None:
        return Commit(subject=header)

    note = _breaking_note(lines[1:])
    scope = match.group("scope")
    return Commit(
        subject=match.group("subject").strip(),
        type=match.group("type").lower(),
        scope=scope.strip() if scope is not None else None,
        breaking=match.group("bang") is not None or note is not None,
        breaking_note=note,
    )


def _breaking_note(lines: Sequence[str]) -> str | None:
    """Return the ``BREAKING CHANGE`` footer text, joined with its continuation lines."""
    for index, line in enumerate(lines):
        match = _BREAKING_FOOTER.match(line.rstrip())
        if match is None:
            continue
        parts = [match.group("note").strip()]
        for continuation in lines[index + 1 :]:
            if not continuation.strip():
                break
            parts.append(continuation.strip())
        return " ".join(part for part in parts if part)
    return None


def bump_level(commits: Iterable[Commit]) -> str | None:
    """Return the highest SemVer level ``commits`` call for, or ``None``."""
    level = None
    for commit in commits:
        if commit.breaking:
            return MAJOR
        if commit.type == "feat":
            level = MINOR
        elif commit.type == "fix" and level is None:
            level = PATCH
    return level


def next_version(base: str, commits: Iterable[Commit]) -> str:
    """Return the version after ``base`` given ``commits``, applying 0.x rules.

    ``base`` must be ``MAJOR.MINOR.PATCH`` with an optional ``v`` prefix;
    anything else raises :class:`ValueError`.  The result has no prefix and
    equals ``base`` when no commit calls for a release.
    """
    match = _VERSION.match(base.strip())
    if match is None:
        raise ValueError(f"invalid base version: {base!r}")
    major, minor, patch = (int(match.group(part)) for part in ("major", "minor", "patch"))

    level = bump_level(commits)
    if major == 0 and level is not None:
        level = MINOR if level == MAJOR else PATCH

    if level == MAJOR:
        return f"{major + 1}.0.0"
    if level == MINOR:
        return f"{major}.{minor + 1}.0"
    if level == PATCH:
        return f"{major}.{minor}.{patch + 1}"
    return f"{major}.{minor}.{patch}"


def _section_for(commit: Commit) -> str:
    if commit.breaking:
        return _BREAKING_SECTION
    for commit_type, title in _SECTIONS:
        if commit.type == commit_type:
            return title
    return _OTHER_SECTION


def _entry(commit: Commit) -> str:
    prefix = f"**{commit.scope}:** " if commit.scope else ""
    entry = f"- {prefix}{commit.subject}"
    if commit.breaking_note:
        entry += f"\n  - {commit.breaking_note}"
    return entry


def render_release_notes(version: str, commits: Iterable[Commit], date: str | None = None) -> str:
    """Render grouped Markdown release notes for ``version``."""
    titles = (_BREAKING_SECTION, *(title for _, title in _SECTIONS), _OTHER_SECTION)
    groups: dict[str, list[Commit]] = {title: [] for title in titles}
    for commit in commits:
        groups[_section_for(commit)].append(commit)

    heading = f"## {version}" if date is None else f"## {version} ({date})"
    blocks = [heading]
    for title in titles:
        members = sorted(groups[title], key=lambda c: (c.scope or "", c.subject))
        if members:
            blocks.append(f"### {title}\n\n" + "\n".join(_entry(c) for c in members))
    if len(blocks) == 1:
        blocks.append("_No changes._")
    return "\n\n".join(blocks) + "\n"


def build_release(base: str, messages: Iterable[str], date: str | None = None) -> tuple[str, str]:
    """Parse ``messages`` and return ``(next_version, release_notes)``."""
    commits = [parse_commit(message) for message in messages]
    version = next_version(base, commits)
    return version, render_release_notes(version, commits, date)
