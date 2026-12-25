"""Conventional Commits parsing and deterministic SemVer/changelog building.

- :func:`parse_commit` parses a commit message into a :class:`ConventionalCommit`
  (type, optional scope, ``!`` breaking marker, ``BREAKING CHANGE`` footer and
  subject). Messages that do not follow the convention yield ``None``.
- :func:`parse_version` and :func:`next_version` compute the next SemVer version
  from a base ``MAJOR.MINOR.PATCH`` version and a list of commit messages.
  While the major version is ``0`` a breaking change bumps the minor version
  instead of the major version.
- :func:`render_release_notes` renders Markdown release notes grouped into
  breaking changes, features, fixes and other changes, in that order.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

__all__ = [
    "ConventionalCommit",
    "parse_commit",
    "parse_version",
    "next_version",
    "render_release_notes",
]

_HEADER_RE = re.compile(
    r"^(?P<type>[A-Za-z][A-Za-z0-9-]*)"
    r"(?:\((?P<scope>[^()\r\n]+)\))?"
    r"(?P<bang>!)?"
    r":[ \t]+(?P<subject>\S.*)$"
)
_BREAKING_FOOTER_RE = re.compile(r"^BREAKING[ -]CHANGE:[ \t]?(?P<desc>.*)$")
_VERSION_RE = re.compile(
    r"^v?(?P<major>0|[1-9]\d*)\.(?P<minor>0|[1-9]\d*)\.(?P<patch>0|[1-9]\d*)$"
)


@dataclass(frozen=True)
class ConventionalCommit:
    """A parsed Conventional Commit."""

    type: str
    scope: Optional[str]
    subject: str
    breaking: bool
    breaking_description: Optional[str]
    body: str


def _first_line(message: str) -> str:
    lines = message.splitlines()
    return lines[0].strip() if lines else ""


def parse_commit(message: str) -> Optional[ConventionalCommit]:
    """Parse a commit message; return ``None`` if it is not Conventional.

    Raises :class:`TypeError` if ``message`` is not a string.
    """
    if not isinstance(message, str):
        raise TypeError("commit message must be a str")
    lines = message.splitlines()
    if not lines:
        return None
    match = _HEADER_RE.match(lines[0].rstrip())
    if match is None:
        return None

    breaking_description: Optional[str] = None
    for line in lines[1:]:
        footer = _BREAKING_FOOTER_RE.match(line.rstrip())
        if footer is not None:
            breaking_description = footer.group("desc").strip()
            break

    body = "\n".join(lines[1:]).strip("\n")
    return ConventionalCommit(
        type=match.group("type"),
        scope=match.group("scope"),
        subject=match.group("subject").strip(),
        breaking=bool(match.group("bang")) or breaking_description is not None,
        breaking_description=breaking_description,
        body=body,
    )


def parse_version(version: str) -> Tuple[int, int, int]:
    """Parse ``MAJOR.MINOR.PATCH`` (optional leading ``v``).

    Raises :class:`ValueError` for anything else.
    """
    match = _VERSION_RE.match(version)
    if match is None:
        raise ValueError(f"invalid semantic version: {version!r}")
    return (
        int(match.group("major")),
        int(match.group("minor")),
        int(match.group("patch")),
    )


def next_version(base: str, messages: Sequence[str]) -> str:
    """Return the next version given a base version and commit messages.

    - breaking change: major bump (minor bump while major is ``0``);
    - ``feat``: minor bump;
    - ``fix``: patch bump;
    - anything else (or non-conventional commits): no bump, the base version
      is returned unchanged.
    """
    major, minor, patch = parse_version(base)
    commits = [c for c in (parse_commit(m) for m in messages) if c is not None]
    types = {c.type.lower() for c in commits}

    if any(c.breaking for c in commits):
        if major == 0:
            minor, patch = minor + 1, 0
        else:
            major, minor, patch = major + 1, 0, 0
    elif "feat" in types:
        minor, patch = minor + 1, 0
    elif "fix" in types:
        patch += 1
    return f"{major}.{minor}.{patch}"


def _entry(commit: ConventionalCommit) -> str:
    if commit.scope:
        return f"**{commit.scope}:** {commit.subject}"
    return commit.subject


def render_release_notes(messages: Sequence[str], version: Optional[str] = None) -> str:
    """Render grouped Markdown release notes.

    Sections appear in this order and empty sections are omitted:
    ``Breaking Changes``, ``Features``, ``Bug Fixes``, ``Other Changes``.
    Entries keep the order of ``messages``. Non-conventional commits go under
    ``Other Changes`` using their first line. Blank messages are skipped.
    """
    breaking: List[str] = []
    features: List[str] = []
    fixes: List[str] = []
    other: List[str] = []
    for message in messages:
        if not isinstance(message, str):
            raise TypeError("commit message must be a str")
        if not message.strip():
            continue
        commit = parse_commit(message)
        if commit is None:
            other.append(_first_line(message))
        elif commit.breaking:
            breaking.append(_entry(commit))
        elif commit.type.lower() == "feat":
            features.append(_entry(commit))
        elif commit.type.lower() == "fix":
            fixes.append(_entry(commit))
        else:
            other.append(_entry(commit))

    blocks: List[List[str]] = []
    if version is not None:
        blocks.append([f"## {version}"])
    sections = [
        ("Breaking Changes", breaking),
        ("Features", features),
        ("Bug Fixes", fixes),
        ("Other Changes", other),
    ]
    for title, entries in sections:
        if entries:
            blocks.append([f"### {title}", *(f"- {e}" for e in entries)])
    if not blocks:
        return ""
    return "\n\n".join("\n".join(block) for block in blocks) + "\n"
