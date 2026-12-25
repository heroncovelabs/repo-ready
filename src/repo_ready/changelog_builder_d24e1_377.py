"""Conventional Commits parser and deterministic SemVer changelog builder.

- :func:`parse_commit` turns one commit message into a :class:`ConventionalCommit`
  (type, optional scope, ``!`` breaking marker, ``BREAKING CHANGE`` footer and
  subject).  Messages that do not follow the convention yield ``None``.
- :func:`determine_bump` and :func:`next_version` compute the next SemVer
  version from a base version and a list of commit messages, following the
  pre-1.0 rules: while the major version is ``0`` a breaking change bumps the
  minor version and features/fixes bump the patch version.
- :func:`build_release_notes` renders grouped Markdown release notes ordered as
  breaking changes, features, fixes and other changes.  Output is deterministic
  for a given input.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable, Optional, Tuple

__all__ = [
    "ConventionalCommit",
    "parse_commit",
    "determine_bump",
    "next_version",
    "build_release_notes",
]

_HEADER_RE = re.compile(
    r"^(?P<type>[A-Za-z]+)(?:\((?P<scope>[^()\r\n]+)\))?(?P<bang>!)?:[ \t]+(?P<subject>\S.*?)[ \t]*$"
)
_BREAKING_RE = re.compile(r"^BREAKING[ -]CHANGE:[ \t]?(?P<desc>.*)$")
_FOOTER_LIKE_RE = re.compile(r"^(?:BREAKING[ -]CHANGE:|[A-Za-z][\w-]*(?::[ \t]| #))")
_VERSION_RE = re.compile(
    r"^v?(?P<major>0|[1-9]\d*)\.(?P<minor>0|[1-9]\d*)\.(?P<patch>0|[1-9]\d*)$"
)

_SECTIONS = (
    ("Breaking Changes", None),
    ("Features", "feat"),
    ("Bug Fixes", "fix"),
    ("Other Changes", None),
)


@dataclass(frozen=True)
class ConventionalCommit:
    """A parsed Conventional Commit header plus its breaking-change footer."""

    type: str
    scope: Optional[str]
    subject: str
    breaking: bool
    breaking_description: Optional[str] = None


def parse_commit(message: str) -> Optional[ConventionalCommit]:
    """Parse a commit message; return ``None`` if it is not a Conventional Commit.

    Raises :class:`TypeError` when ``message`` is not a string.
    """
    if not isinstance(message, str):
        raise TypeError("commit message must be a str")
    lines = message.replace("\r\n", "\n").strip().split("\n")
    match = _HEADER_RE.match(lines[0].strip())
    if match is None:
        return None

    description = None
    for index, line in enumerate(lines[1:], start=1):
        footer = _BREAKING_RE.match(line)
        if footer is None:
            continue
        parts = [footer.group("desc").strip()]
        for cont in lines[index + 1:]:
            if not cont.strip() or _FOOTER_LIKE_RE.match(cont):
                break
            parts.append(cont.strip())
        description = "\n".join(part for part in parts if part)
        break

    return ConventionalCommit(
        type=match.group("type").lower(),
        scope=match.group("scope"),
        subject=match.group("subject"),
        breaking=bool(match.group("bang")) or description is not None,
        breaking_description=description,
    )


def _parse_version(version: str) -> Tuple[int, int, int]:
    match = _VERSION_RE.match(version.strip()) if isinstance(version, str) else None
    if match is None:
        raise ValueError(f"invalid SemVer version: {version!r}")
    return int(match.group("major")), int(match.group("minor")), int(match.group("patch"))


def _release_level(messages: Iterable[str]) -> Optional[str]:
    """Return ``"breaking"``, ``"feat"``, ``"fix"`` or ``None`` for the commits."""
    level = None
    for message in messages:
        commit = parse_commit(message)
        if commit is None:
            continue
        if commit.breaking:
            return "breaking"
        if commit.type == "feat":
            level = "feat"
        elif commit.type == "fix" and level is None:
            level = "fix"
    return level


def determine_bump(base: str, commits: Iterable[str]) -> Optional[str]:
    """Return ``"major"``, ``"minor"``, ``"patch"`` or ``None`` (no release).

    For ``0.x`` versions a breaking change is a ``"minor"`` bump and features
    and fixes are ``"patch"`` bumps.
    """
    major, _, _ = _parse_version(base)
    level = _release_level(commits)
    if level is None:
        return None
    if level == "breaking":
        return "major" if major > 0 else "minor"
    if level == "feat":
        return "minor" if major > 0 else "patch"
    return "patch"


def next_version(base: str, commits: Iterable[str]) -> str:
    """Return the next ``MAJOR.MINOR.PATCH`` version for ``base`` and ``commits``.

    When no commit warrants a release the normalized base version is returned.
    Raises :class:`ValueError` for an invalid base version.
    """
    major, minor, patch = _parse_version(base)
    bump = determine_bump(base, commits)
    if bump == "major":
        major, minor, patch = major + 1, 0, 0
    elif bump == "minor":
        minor, patch = minor + 1, 0
    elif bump == "patch":
        patch += 1
    return f"{major}.{minor}.{patch}"


def build_release_notes(commits: Iterable[str], version: Optional[str] = None) -> str:
    """Render grouped Markdown release notes for ``commits``.

    Sections appear in the order Breaking Changes, Features, Bug Fixes and
    Other Changes; empty sections are omitted.  Non-conventional and blank
    commit messages are kept under Other Changes (blank ones are skipped).
    """
    heading = f"## [{version}]" if version else "## [Unreleased]"
    buckets = {title: [] for title, _ in _SECTIONS}

    for message in commits:
        if not isinstance(message, str):
            raise TypeError("commit message must be a str")
        if not message.strip():
            continue
        commit = parse_commit(message)
        if commit is None:
            buckets["Other Changes"].append(f"- {message.strip().splitlines()[0].strip()}")
            continue
        prefix = f"**{commit.scope}**: " if commit.scope else ""
        if commit.breaking:
            entry = f"- {prefix}{commit.subject}"
            if commit.breaking_description:
                entry += f"\n  - BREAKING CHANGE: {commit.breaking_description}"
            buckets["Breaking Changes"].append(entry)
        elif commit.type == "feat":
            buckets["Features"].append(f"- {prefix}{commit.subject}")
        elif commit.type == "fix":
            buckets["Bug Fixes"].append(f"- {prefix}{commit.subject}")
        else:
            buckets["Other Changes"].append(f"- {prefix}{commit.subject}")

    lines = [heading, ""]
    if not any(buckets.values()):
        lines.append("No notable changes.")
    for title, _ in _SECTIONS:
        if buckets[title]:
            lines.append(f"### {title}")
            lines.append("")
            lines.extend(buckets[title])
            lines.append("")
    return "\n".join(lines).rstrip("\n") + "\n"
