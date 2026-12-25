"""Conventional Commits parsing and deterministic SemVer release notes.

- :func:`parse_commit` splits a commit message into type, optional scope,
  breaking marker (``!``), footers and subject.  Messages that do not follow
  the Conventional Commits shape are returned with ``type=None``.
- :func:`next_version` computes the next SemVer version from a base
  ``MAJOR.MINOR.PATCH`` string and a commit list.  While the major version is
  ``0`` a breaking change bumps the minor version (pre-1.0 rule).
- :func:`render_release_notes` renders Markdown release notes grouped as
  breaking changes, features, fixes and other changes.  Entries are sorted, so
  the output does not depend on the order of the input commits.
"""

from __future__ import annotations

import datetime as _datetime
import re
from dataclasses import dataclass
from typing import Iterable, Optional, Union

__all__ = [
    "ConventionalCommit",
    "parse_commit",
    "bump_level",
    "next_version",
    "render_release_notes",
]

_HEADER_RE = re.compile(
    r"^(?P<type>[A-Za-z][A-Za-z0-9-]*)"
    r"(?:\((?P<scope>[^()\r\n]*)\))?"
    r"(?P<breaking>!)?"
    r":[ \t](?P<subject>\S.*)$"
)
_FOOTER_RE = re.compile(
    r"^(?P<token>BREAKING[ -]CHANGE|[A-Za-z][A-Za-z0-9-]*)"
    r"(?::[ \t]+|[ \t]+#)(?P<value>.*)$"
)
_SEMVER_RE = re.compile(r"^v?(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)$")
_BREAKING_TOKENS = ("BREAKING CHANGE", "BREAKING-CHANGE")
_SECTIONS = (
    ("Breaking Changes", "breaking"),
    ("Features", "feat"),
    ("Bug Fixes", "fix"),
    ("Other Changes", "other"),
)
_RANK = {"patch": 1, "minor": 2, "major": 3}


@dataclass(frozen=True)
class ConventionalCommit:
    """A parsed commit message.  ``type`` is ``None`` for non-conventional commits."""

    subject: str
    type: Optional[str] = None
    scope: Optional[str] = None
    breaking: bool = False
    breaking_description: Optional[str] = None
    footers: tuple = ()
    raw: str = ""

    @property
    def conventional(self) -> bool:
        return self.type is not None


def parse_commit(message: str) -> ConventionalCommit:
    """Parse a commit message.  Raises :class:`TypeError` for non-string input."""
    if not isinstance(message, str):
        raise TypeError("commit message must be a str")
    lines = message.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    first = lines[0].strip()
    footers = _parse_footers(lines[1:])
    breaking_parts = [value for token, value in footers if token in _BREAKING_TOKENS]
    breaking_description = ("\n".join(breaking_parts).strip() or None) if breaking_parts else None

    match = _HEADER_RE.match(first)
    if match is None:
        return ConventionalCommit(
            subject=first,
            footers=footers,
            raw=message,
        )
    return ConventionalCommit(
        subject=match.group("subject").strip(),
        type=match.group("type").lower(),
        scope=match.group("scope"),
        breaking=bool(match.group("breaking")) or bool(breaking_parts),
        breaking_description=breaking_description,
        footers=footers,
        raw=message,
    )


def _parse_footers(lines: list) -> tuple:
    footers = []
    for line in lines:
        if not line.strip():
            continue
        match = _FOOTER_RE.match(line)
        if match is not None:
            footers.append([match.group("token"), match.group("value").strip()])
        elif footers:
            # Continuation line of the previous footer value.
            footers[-1][1] = (footers[-1][1] + "\n" + line.strip()).strip()
    return tuple((token, value) for token, value in footers)


def _as_commit(item: Union[str, ConventionalCommit]) -> ConventionalCommit:
    if isinstance(item, ConventionalCommit):
        return item
    return parse_commit(item)


def bump_level(commits: Iterable[Union[str, ConventionalCommit]]) -> Optional[str]:
    """Return ``"major"``, ``"minor"``, ``"patch"`` or ``None`` for the commits.

    Breaking changes give ``major``, ``feat`` gives ``minor`` and ``fix`` gives
    ``patch``.  Other commits do not trigger a release.
    """
    level = None
    for item in commits:
        commit = _as_commit(item)
        if commit.breaking:
            current = "major"
        elif commit.type == "feat":
            current = "minor"
        elif commit.type == "fix":
            current = "patch"
        else:
            continue
        if level is None or _RANK[current] > _RANK[level]:
            level = current
    return level


def _parse_version(version: str) -> tuple:
    if not isinstance(version, str):
        raise ValueError(f"invalid semantic version: {version!r}")
    match = _SEMVER_RE.match(version.strip())
    if match is None:
        raise ValueError(f"invalid semantic version: {version!r}")
    return tuple(int(part) for part in match.groups())


def next_version(base: str, commits: Iterable[Union[str, ConventionalCommit]]) -> str:
    """Return the next ``MAJOR.MINOR.PATCH`` version for ``base`` and ``commits``.

    When no commit requires a release the base version is returned unchanged.
    While the major version is ``0``, breaking changes bump the minor version
    and reset the patch version, because the API is not yet stable.
    """
    major, minor, patch = _parse_version(base)
    level = bump_level(commits)
    if level is None:
        return f"{major}.{minor}.{patch}"
    if major == 0 and level == "major":
        level = "minor"
    if level == "major":
        return f"{major + 1}.0.0"
    if level == "minor":
        return f"{major}.{minor + 1}.0"
    return f"{major}.{minor}.{patch + 1}"


def _entry(commit: ConventionalCommit) -> str:
    if commit.scope:
        return f"**{commit.scope}:** {commit.subject}"
    return commit.subject


def render_release_notes(
    version: str,
    commits: Iterable[Union[str, ConventionalCommit]],
    *,
    date: Optional[str] = None,
) -> str:
    """Render Markdown release notes for ``version``.

    Sections appear in the order breaking changes, features, bug fixes and
    other changes; empty sections are omitted.  ``date`` must be an ISO
    ``YYYY-MM-DD`` date when given.
    """
    major, minor, patch = _parse_version(version)
    heading = f"## [{major}.{minor}.{patch}]"
    if date is not None:
        try:
            _datetime.date.fromisoformat(date)
        except (TypeError, ValueError):
            raise ValueError(f"invalid date: {date!r}") from None
        if len(date) != 10:
            raise ValueError(f"invalid date: {date!r}")
        heading += f" - {date}"

    groups = {key: [] for _, key in _SECTIONS}
    for item in commits:
        commit = _as_commit(item)
        if commit.breaking:
            key = "breaking"
        elif commit.type == "feat":
            key = "feat"
        elif commit.type == "fix":
            key = "fix"
        else:
            key = "other"
        groups[key].append(commit)

    lines = [heading, ""]
    for title, key in _SECTIONS:
        commits_in_group = sorted(
            groups[key], key=lambda c: (c.scope or "", c.subject, c.raw)
        )
        if not commits_in_group:
            continue
        lines.append(f"### {title}")
        lines.append("")
        lines.extend(f"- {_entry(c)}" for c in commits_in_group)
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"
