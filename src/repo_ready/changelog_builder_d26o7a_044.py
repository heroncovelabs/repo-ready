"""Conventional Commits parser and deterministic SemVer changelog builder.

- :func:`parse_commit` splits a commit message into type, optional scope,
  ``!`` breaking marker, ``BREAKING CHANGE`` footer and subject.  Messages
  that do not follow the Conventional Commits header format are returned as
  non-conventional commits (``type`` is ``None``).
- :func:`bump_level` and :func:`next_version` compute the next SemVer version
  from a base version and a commit list, including the pre-1.0 (``0.x``) rules:
  breaking changes bump the minor version, features and fixes bump the patch.
- :func:`render_release_notes` renders grouped Markdown release notes in the
  order breaking changes, features, fixes, other changes.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable, Optional, Tuple

__all__ = [
    "ParsedCommit",
    "parse_commit",
    "parse_version",
    "bump_level",
    "next_version",
    "render_release_notes",
]

_HEADER_RE = re.compile(
    r"^(?P<type>[A-Za-z][A-Za-z0-9-]*)"
    r"(?:\((?P<scope>[^()]+)\))?"
    r"(?P<bang>!)?"
    r":[ \t]+(?P<subject>\S.*)$"
)
_FOOTER_RE = re.compile(r"^BREAKING[ -]CHANGE:[ \t]?(?P<text>.*)$")
_VERSION_RE = re.compile(r"^v?(?P<major>0|[1-9]\d*)\.(?P<minor>0|[1-9]\d*)\.(?P<patch>0|[1-9]\d*)$")
_SECTIONS = (
    ("breaking", "Breaking Changes"),
    ("feat", "Features"),
    ("fix", "Bug Fixes"),
    ("other", "Other Changes"),
)


@dataclass(frozen=True)
class ParsedCommit:
    """A parsed commit message."""

    raw: str
    subject: str
    type: Optional[str] = None
    scope: Optional[str] = None
    breaking: bool = False
    breaking_description: Optional[str] = None
    conventional: bool = False


def parse_commit(message: str) -> ParsedCommit:
    """Parse a commit message into a :class:`ParsedCommit`.

    Raises :class:`TypeError` when ``message`` is not a string.
    """
    if not isinstance(message, str):
        raise TypeError("commit message must be a string")
    lines = message.replace("\r\n", "\n").split("\n")
    header = lines[0].strip()

    footer_text = None
    for line in lines[1:]:
        match = _FOOTER_RE.match(line.rstrip())
        if match:
            footer_text = match.group("text").strip()
            break

    match = _HEADER_RE.match(header)
    if match is None:
        breaking = footer_text is not None
        return ParsedCommit(
            raw=message,
            subject=header,
            breaking=breaking,
            breaking_description=footer_text if breaking else None,
            conventional=False,
        )

    breaking = match.group("bang") is not None or footer_text is not None
    description = None
    if breaking:
        description = footer_text if footer_text else match.group("subject").strip()
    return ParsedCommit(
        raw=message,
        subject=match.group("subject").strip(),
        type=match.group("type").lower(),
        scope=match.group("scope"),
        breaking=breaking,
        breaking_description=description,
        conventional=True,
    )


def parse_version(version: str) -> Tuple[int, int, int]:
    """Parse ``MAJOR.MINOR.PATCH`` (optionally prefixed with ``v``).

    Raises :class:`ValueError` for anything else.
    """
    if not isinstance(version, str):
        raise TypeError("version must be a string")
    match = _VERSION_RE.match(version.strip())
    if match is None:
        raise ValueError(f"invalid semantic version: {version!r}")
    return int(match.group("major")), int(match.group("minor")), int(match.group("patch"))


def bump_level(commits: Iterable[ParsedCommit]) -> Optional[str]:
    """Return ``"major"``, ``"minor"``, ``"patch"`` or ``None`` for the commits.

    Breaking changes give ``major``, ``feat`` gives ``minor``, ``fix`` gives
    ``patch``; anything else does not release on its own.
    """
    level = None
    rank = {None: 0, "patch": 1, "minor": 2, "major": 3}
    for commit in commits:
        if commit.breaking:
            candidate = "major"
        elif commit.type == "feat":
            candidate = "minor"
        elif commit.type == "fix":
            candidate = "patch"
        else:
            continue
        if rank[candidate] > rank[level]:
            level = candidate
    return level


def next_version(base: str, commits: Iterable[ParsedCommit]) -> str:
    """Return the next version for ``base`` given ``commits``.

    When no commit warrants a release the base version is returned unchanged.
    While the major version is ``0`` (pre-1.0), breaking changes bump the minor
    version and features/fixes bump the patch version; the major version never
    moves from ``0`` automatically.
    """
    major, minor, patch = parse_version(base)
    level = bump_level(commits)
    if level is None:
        return f"{major}.{minor}.{patch}"
    if major == 0:
        if level == "major":
            return f"0.{minor + 1}.0"
        if level == "minor":
            return f"0.{minor}.{patch + 1}"
        return f"0.{minor}.{patch + 1}"
    if level == "major":
        return f"{major + 1}.0.0"
    if level == "minor":
        return f"{major}.{minor + 1}.0"
    return f"{major}.{minor}.{patch + 1}"


def _section_key(commit: ParsedCommit) -> str:
    if commit.breaking:
        return "breaking"
    if commit.type == "feat":
        return "feat"
    if commit.type == "fix":
        return "fix"
    return "other"


def render_release_notes(commits: Iterable[ParsedCommit], version: Optional[str] = None) -> str:
    """Render grouped Markdown release notes.

    Sections are ordered breaking changes, features, fixes, other changes;
    empty sections are omitted and commits keep their input order.  The heading
    is ``## <version>`` or ``## Unreleased`` when ``version`` is ``None``.
    """
    groups = {key: [] for key, _ in _SECTIONS}
    for commit in commits:
        groups[_section_key(commit)].append(commit)

    lines = [f"## {version if version is not None else 'Unreleased'}", ""]
    for key, title in _SECTIONS:
        if not groups[key]:
            continue
        lines.append(f"### {title}")
        for commit in groups[key]:
            prefix = f"**{commit.scope}:** " if commit.scope else ""
            lines.append(f"- {prefix}{commit.subject}")
        lines.append("")
    return "\n".join(lines).rstrip("\n") + "\n"
