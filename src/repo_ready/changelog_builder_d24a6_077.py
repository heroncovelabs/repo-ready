"""Conventional Commits parser and deterministic SemVer release builder.

``parse_commit`` turns a raw commit message into a :class:`Commit`
following the `Conventional Commits <https://www.conventionalcommits.org/>`_
header grammar ``type(scope)!: subject``.  A change is breaking when the
header carries ``!`` or the message has a ``BREAKING CHANGE:`` (or
``BREAKING-CHANGE:``) footer.  Messages that do not match the grammar are
kept as non-conventional commits rather than rejected.

``next_version`` derives the next ``MAJOR.MINOR.PATCH`` version from a base
version and a list of commits:

- from ``1.0.0`` on, breaking changes bump major, ``feat`` bumps minor and
  ``fix`` bumps patch;
- below ``1.0.0`` the minor number acts as the major one, so breaking
  changes bump minor while ``feat`` and ``fix`` bump patch;
- commits of any other type (and non-conventional commits) do not trigger
  a release, so the base version is returned unchanged.

``render_release_notes`` renders grouped Markdown with sections in the fixed
order Breaking Changes, Features, Bug Fixes, Other Changes.  Entries are
sorted within each section, so the output does not depend on commit order.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass

__all__ = [
    "Commit",
    "bump_level",
    "build_release",
    "next_version",
    "parse_commit",
    "render_release_notes",
]

_HEADER_RE = re.compile(
    r"^(?P<type>[A-Za-z][A-Za-z0-9-]*)"
    r"(?:\((?P<scope>[^()\r\n]+)\))?"
    r"(?P<bang>!)?: (?P<subject>\S.*)$"
)
_BREAKING_FOOTER_RE = re.compile(r"^BREAKING[ -]CHANGE: ?(?P<value>.*)$")
_FOOTER_TOKEN_RE = re.compile(
    r"^(?:BREAKING[ -]CHANGE|[A-Za-z][A-Za-z0-9-]*)(?:: | #)"
)
_VERSION_RE = re.compile(r"^v?(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)$")

_BUMP_RANK = {"patch": 1, "minor": 2, "major": 3}


@dataclass(frozen=True)
class Commit:
    """A parsed commit message.

    ``type`` is ``None`` for non-conventional commits, whose ``subject`` is
    the first line of the message.  ``breaking_description`` holds the text
    of the ``BREAKING CHANGE`` footer when present.
    """

    subject: str
    type: str | None = None
    scope: str | None = None
    breaking: bool = False
    breaking_description: str | None = None

    @property
    def conventional(self) -> bool:
        return self.type is not None


def parse_commit(message: str) -> Commit:
    """Parse a commit message; raise ``ValueError`` if it is blank."""
    lines = message.strip().splitlines()
    if not lines:
        raise ValueError("commit message is empty")
    header = lines[0].strip()
    match = _HEADER_RE.match(header)
    if match is None:
        return Commit(subject=header)

    description = _breaking_footer(lines[1:])
    scope = match.group("scope")
    return Commit(
        subject=match.group("subject").strip(),
        type=match.group("type").lower(),
        scope=scope.strip() if scope else None,
        breaking=bool(match.group("bang")) or description is not None,
        breaking_description=description,
    )


def _breaking_footer(lines: list[str]) -> str | None:
    """Return the ``BREAKING CHANGE`` footer value, joined onto one line."""
    for index, line in enumerate(lines):
        match = _BREAKING_FOOTER_RE.match(line)
        if match is None:
            continue
        parts = [match.group("value").strip()]
        for continuation in lines[index + 1 :]:
            if _FOOTER_TOKEN_RE.match(continuation):
                break
            parts.append(continuation.strip())
        return " ".join(part for part in parts if part)
    return None


def bump_level(commits: Iterable[Commit]) -> str | None:
    """Return ``"major"``, ``"minor"``, ``"patch"`` or ``None`` (no release)."""
    level: str | None = None
    for commit in commits:
        if commit.breaking:
            candidate = "major"
        elif commit.type == "feat":
            candidate = "minor"
        elif commit.type == "fix":
            candidate = "patch"
        else:
            continue
        if level is None or _BUMP_RANK[candidate] > _BUMP_RANK[level]:
            level = candidate
    return level


def next_version(base_version: str, commits: Iterable[Commit]) -> str:
    """Return the next version after ``base_version`` (``v`` prefix allowed)."""
    match = _VERSION_RE.match(base_version.strip())
    if match is None:
        raise ValueError(f"invalid base version: {base_version!r}")
    major, minor, patch = (int(part) for part in match.groups())

    level = bump_level(commits)
    if level is not None and major == 0:
        level = "minor" if level == "major" else "patch"

    if level == "major":
        return f"{major + 1}.0.0"
    if level == "minor":
        return f"{major}.{minor + 1}.0"
    if level == "patch":
        return f"{major}.{minor}.{patch + 1}"
    return f"{major}.{minor}.{patch}"


def render_release_notes(
    version: str, commits: Iterable[Commit], date: str | None = None
) -> str:
    """Render grouped Markdown release notes for ``version``."""
    breaking: list[str] = []
    features: list[str] = []
    fixes: list[str] = []
    other: list[str] = []
    for commit in commits:
        if commit.breaking:
            breaking.append(_breaking_entry(commit))
        elif commit.type == "feat":
            features.append(_scoped_entry(commit))
        elif commit.type == "fix":
            fixes.append(_scoped_entry(commit))
        else:
            other.append(_other_entry(commit))

    heading = f"## {version}" + (f" ({date})" if date else "")
    sections = [
        ("Breaking Changes", breaking),
        ("Features", features),
        ("Bug Fixes", fixes),
        ("Other Changes", other),
    ]
    blocks = [heading]
    for title, entries in sections:
        if entries:
            bullets = "\n".join(f"- {entry}" for entry in sorted(entries))
            blocks.append(f"### {title}\n\n{bullets}")
    if len(blocks) == 1:
        blocks.append("No changes.")
    return "\n\n".join(blocks) + "\n"


def _scoped_entry(commit: Commit) -> str:
    prefix = f"**{commit.scope}:** " if commit.scope else ""
    return prefix + commit.subject


def _breaking_entry(commit: Commit) -> str:
    entry = _scoped_entry(commit)
    if commit.breaking_description:
        entry += f" ({commit.breaking_description})"
    return entry


def _other_entry(commit: Commit) -> str:
    if not commit.conventional:
        return commit.subject
    scope = f"({commit.scope})" if commit.scope else ""
    return f"{commit.type}{scope}: {commit.subject}"


def build_release(
    base_version: str, messages: Iterable[str], date: str | None = None
) -> tuple[str, str]:
    """Parse ``messages`` and return ``(next_version, release_notes)``."""
    commits = [parse_commit(message) for message in messages]
    version = next_version(base_version, commits)
    return version, render_release_notes(version, commits, date)
