"""Conventional Commits parsing and deterministic SemVer release notes.

- :func:`parse_commit` turns one commit message into a :class:`ConventionalCommit`
  (type, optional scope, breaking ``!`` marker, ``BREAKING CHANGE`` footer and
  subject).  Messages that do not follow the convention are returned with
  ``conventional=False`` and ``type=None`` instead of being rejected.
- :func:`next_version` computes the next SemVer version from a base version and
  a list of commit messages.  Pre-1.0 (``0.x``) projects follow the usual
  convention: a breaking change bumps the minor version and features or fixes
  bump the patch version.  From 1.0.0 onwards breaking changes bump the major
  version, features bump the minor version and fixes bump the patch version.
  When nothing releasable is present the base version is returned unchanged.
- :func:`render_release_notes` renders grouped Markdown release notes in the
  fixed order: breaking changes, features, fixes, other changes.  Empty groups
  are omitted and commits keep their input order, so the output is
  deterministic.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass

__all__ = [
    "ConventionalCommit",
    "next_version",
    "parse_commit",
    "render_release_notes",
]

_HEADER_RE = re.compile(
    r"^(?P<type>[A-Za-z][A-Za-z0-9-]*)"
    r"(?:\((?P<scope>[^()\r\n]+)\))?"
    r"(?P<bang>!)?"
    r": (?P<subject>\S.*)$"
)
_BREAKING_FOOTER_RE = re.compile(r"^BREAKING[ -]CHANGE: (?P<text>\S.*)$")
_SEMVER_RE = re.compile(r"^v?(?P<major>0|[1-9]\d*)\.(?P<minor>0|[1-9]\d*)\.(?P<patch>0|[1-9]\d*)$")


@dataclass(frozen=True)
class ConventionalCommit:
    """A parsed commit message.

    ``type`` is lower-cased; ``scope`` is ``None`` when absent.  ``body`` is
    the text after the header with surrounding blank lines removed (empty
    string when there is none).  ``breaking`` is ``True`` for a ``!`` marker or
    a ``BREAKING CHANGE:`` footer; ``breaking_description`` holds the footer
    text in that case.  For non-conventional messages ``type`` and ``scope``
    are ``None``, ``breaking`` is ``False`` and ``subject`` is the whole first
    line.
    """

    type: str | None
    scope: str | None
    subject: str
    body: str
    breaking: bool
    breaking_description: str | None
    conventional: bool


def parse_commit(message: str) -> ConventionalCommit:
    """Parse one commit ``message``.

    Raises :class:`TypeError` for non-string input and :class:`ValueError`
    when the message is empty or only whitespace.
    """
    if not isinstance(message, str):
        raise TypeError("commit message must be a str")
    text = message.strip()
    if not text:
        raise ValueError("commit message must not be empty")

    lines = text.splitlines()
    header = lines[0].rstrip()
    rest = lines[1:]
    while rest and not rest[0].strip():
        rest.pop(0)
    body = "\n".join(line.rstrip() for line in rest).rstrip()

    match = _HEADER_RE.match(header)
    if match is None:
        return ConventionalCommit(
            type=None,
            scope=None,
            subject=header,
            body=body,
            breaking=False,
            breaking_description=None,
            conventional=False,
        )

    breaking_description: str | None = None
    for line in rest:
        footer = _BREAKING_FOOTER_RE.match(line.rstrip())
        if footer is not None:
            breaking_description = footer.group("text").strip()
            break
    breaking = bool(match.group("bang")) or breaking_description is not None

    return ConventionalCommit(
        type=match.group("type").lower(),
        scope=match.group("scope"),
        subject=match.group("subject").strip(),
        body=body,
        breaking=breaking,
        breaking_description=breaking_description,
        conventional=True,
    )


def _parse_base_version(version: str) -> tuple[int, int, int]:
    if not isinstance(version, str):
        raise TypeError("version must be a str")
    match = _SEMVER_RE.match(version.strip())
    if match is None:
        raise ValueError(f"invalid semantic version: {version!r}")
    return (
        int(match.group("major")),
        int(match.group("minor")),
        int(match.group("patch")),
    )


def _parse_commits(messages: Iterable[str]) -> list[ConventionalCommit]:
    if isinstance(messages, str):
        raise TypeError("commits must be an iterable of messages, not a str")
    return [parse_commit(message) for message in messages]


def next_version(base: str, messages: Iterable[str]) -> str:
    """Return the next SemVer version after ``base`` for commit ``messages``.

    ``base`` must be ``MAJOR.MINOR.PATCH`` (an optional ``v`` prefix is
    accepted and dropped from the result).  Raises :class:`TypeError` or
    :class:`ValueError` for malformed input, including empty commit messages.

    Rules (0.x pre-1.0 rules apply while the major version is 0):

    - 1.0.0 and later: breaking -> major, feat -> minor, fix -> patch.
    - 0.x: breaking -> minor, feat or fix -> patch.
    - Other commit types never bump the version; with no releasable commit the
      base version is returned unchanged.
    """
    major, minor, patch = _parse_base_version(base)
    commits = _parse_commits(messages)
    has_breaking = any(commit.breaking for commit in commits)
    has_feat = any(commit.type == "feat" for commit in commits)
    has_fix = any(commit.type == "fix" for commit in commits)

    if major == 0:
        if has_breaking:
            return f"0.{minor + 1}.0"
        if has_feat or has_fix:
            return f"0.{minor}.{patch + 1}"
        return f"0.{minor}.{patch}"

    if has_breaking:
        return f"{major + 1}.0.0"
    if has_feat:
        return f"{major}.{minor + 1}.0"
    if has_fix:
        return f"{major}.{minor}.{patch + 1}"
    return f"{major}.{minor}.{patch}"


def _entry(commit: ConventionalCommit) -> str:
    if commit.scope:
        return f"- **{commit.scope}:** {commit.subject}"
    return f"- {commit.subject}"


def render_release_notes(version: str, messages: Iterable[str]) -> str:
    """Render Markdown release notes for ``version`` from commit ``messages``.

    The heading is ``## [MAJOR.MINOR.PATCH]`` (a ``v`` prefix is dropped).
    Sections appear in the order Breaking Changes, Features, Fixes, Other
    Changes; empty sections are omitted.  A breaking commit appears only under
    Breaking Changes.  Commits keep their input order within a section.  The
    result always ends with a newline.

    Raises :class:`TypeError` or :class:`ValueError` for malformed input.
    """
    major, minor, patch = _parse_base_version(version)
    commits = _parse_commits(messages)

    breaking = [c for c in commits if c.breaking]
    features = [c for c in commits if not c.breaking and c.type == "feat"]
    fixes = [c for c in commits if not c.breaking and c.type == "fix"]
    others = [
        c
        for c in commits
        if not c.breaking and c.type not in ("feat", "fix")
    ]

    lines: list[str] = [f"## [{major}.{minor}.{patch}]", ""]
    if not commits:
        lines.append("_No notable changes._")
        return "\n".join(lines) + "\n"

    sections = (
        ("Breaking Changes", breaking),
        ("Features", features),
        ("Fixes", fixes),
        ("Other Changes", others),
    )
    for title, group in sections:
        if not group:
            continue
        lines.append(f"### {title}")
        lines.append("")
        lines.extend(_entry(commit) for commit in group)
        lines.append("")
    return "\n".join(lines).rstrip("\n") + "\n"
