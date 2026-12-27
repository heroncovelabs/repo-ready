"""Conventional Commits parsing and deterministic SemVer changelog building.

Public API:

- :func:`parse_commit` turns one commit message into a :class:`ParsedCommit`.
  Messages that do not follow the Conventional Commits header format are
  still returned, with ``conventional=False``; they never affect the version.
- :func:`bump_level` / :func:`next_version` compute the SemVer bump implied by
  a list of commits.  While the major version is ``0`` the pre-1.0 rules apply:
  breaking changes bump the minor version and features/fixes bump the patch.
- :func:`render_release_notes` renders grouped Markdown release notes in the
  fixed order: Breaking Changes, Features, Fixes, Other Changes.

Everything is pure and deterministic: the same inputs always produce the same
output, and no clock or environment is consulted.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Iterable, Optional

__all__ = [
    "ParsedCommit",
    "parse_commit",
    "parse_commits",
    "parse_version",
    "bump_level",
    "next_version",
    "render_release_notes",
]

_HEADER_RE = re.compile(
    r"^(?P<type>[A-Za-z]+)"
    r"(?:\((?P<scope>[^()\r\n]+)\))?"
    r"(?P<breaking>!)?"
    r": (?P<subject>\S.*)$"
)
_BREAKING_FOOTER_RE = re.compile(r"^BREAKING[ -]CHANGE: ?(?P<desc>.*)$")
_FOOTER_START_RE = re.compile(r"^[A-Za-z][A-Za-z0-9-]*(?:: | #)|^BREAKING[ -]CHANGE: ")
_VERSION_RE = re.compile(r"^v?(?P<major>0|[1-9]\d*)\.(?P<minor>0|[1-9]\d*)\.(?P<patch>0|[1-9]\d*)$")

_SECTIONS = (
    ("breaking", "Breaking Changes"),
    ("feat", "Features"),
    ("fix", "Fixes"),
    ("other", "Other Changes"),
)


@dataclass(frozen=True)
class ParsedCommit:
    """A single parsed commit message.

    ``type`` and ``scope`` are ``None`` for non-conventional messages, and
    ``subject`` is then the first line of the message. ``type`` is stored in
    lower case. ``breaking`` is true for a ``!`` after the type/scope or for a
    ``BREAKING CHANGE`` / ``BREAKING-CHANGE`` footer on a conventional commit.
    ``breaking_notes`` holds the footer descriptions, in message order.
    """

    raw: str
    conventional: bool
    type: Optional[str]
    scope: Optional[str]
    subject: str
    body: str = ""
    breaking: bool = False
    breaking_notes: tuple[str, ...] = field(default_factory=tuple)


def _split_lines(message: str) -> list[str]:
    return message.replace("\r\n", "\n").replace("\r", "\n").split("\n")


def parse_commit(message: str) -> ParsedCommit:
    """Parse one commit message.

    The header must be ``type[(scope)][!]: subject``. Footers are lines that
    start with ``BREAKING CHANGE:`` or ``BREAKING-CHANGE:``; a footer's
    continuation lines (up to the next blank line or footer) belong to its
    description.
    """
    lines = _split_lines(message)
    while lines and not lines[0].strip():
        lines.pop(0)
    while lines and not lines[-1].strip():
        lines.pop()
    raw = "\n".join(lines)
    if not lines:
        return ParsedCommit(raw=raw, conventional=False, type=None, scope=None, subject="")

    header = lines[0].strip()
    match = _HEADER_RE.match(header)
    if match is None:
        return ParsedCommit(raw=raw, conventional=False, type=None, scope=None, subject=header)

    body_lines = lines[1:]
    notes: list[list[str]] = []
    current: Optional[list[str]] = None
    for line in body_lines:
        footer = _BREAKING_FOOTER_RE.match(line)
        if footer:
            current = [footer.group("desc").strip()]
            notes.append(current)
            continue
        if current is not None:
            if not line.strip() or _FOOTER_START_RE.match(line):
                current = None
            else:
                current.append(line.strip())
    breaking_notes = tuple(" ".join(part for part in parts if part) for parts in notes)
    scope = match.group("scope")
    body = "\n".join(body_lines).strip()
    breaking = bool(match.group("breaking")) or bool(breaking_notes)
    return ParsedCommit(
        raw=raw,
        conventional=True,
        type=match.group("type").lower(),
        scope=scope.strip() if scope is not None else None,
        subject=match.group("subject").strip(),
        body=body,
        breaking=breaking,
        breaking_notes=breaking_notes,
    )


def parse_commits(messages: Iterable[str]) -> list[ParsedCommit]:
    """Parse a sequence of commit messages, preserving their order."""
    return [parse_commit(message) for message in messages]


def parse_version(version: str) -> tuple[int, int, int]:
    """Parse ``MAJOR.MINOR.PATCH`` (optionally prefixed with ``v``)."""
    match = _VERSION_RE.match(version.strip())
    if match is None:
        raise ValueError(f"not a MAJOR.MINOR.PATCH version: {version!r}")
    return int(match.group("major")), int(match.group("minor")), int(match.group("patch"))


def _commit_list(commits: Iterable[object]) -> list[ParsedCommit]:
    parsed: list[ParsedCommit] = []
    for commit in commits:
        if isinstance(commit, ParsedCommit):
            parsed.append(commit)
        elif isinstance(commit, str):
            parsed.append(parse_commit(commit))
        else:
            raise TypeError(f"expected commit message str or ParsedCommit, got {type(commit).__name__}")
    return parsed


def bump_level(commits: Iterable[object], *, major_version: int = 1) -> Optional[str]:
    """Return ``"major"``, ``"minor"``, ``"patch"`` or ``None`` for the commits.

    Only conventional commits count. A breaking change gives ``major``, or
    ``minor`` when ``major_version`` is 0. A ``feat`` gives ``minor``, or
    ``patch`` when ``major_version`` is 0. A ``fix`` gives ``patch``. Anything
    else gives ``None``.
    """
    parsed = [c for c in _commit_list(commits) if c.conventional]
    pre_1 = major_version == 0
    if any(c.breaking for c in parsed):
        return "minor" if pre_1 else "major"
    if any(c.type == "feat" for c in parsed):
        return "patch" if pre_1 else "minor"
    if any(c.type == "fix" for c in parsed):
        return "patch"
    return None


def next_version(base: str, commits: Iterable[object]) -> str:
    """Return the version after applying ``commits`` to ``base``.

    ``base`` must be ``MAJOR.MINOR.PATCH``. If no commit requires a release,
    ``base`` is returned unchanged. The returned version has no ``v`` prefix.
    """
    major, minor, patch = parse_version(base)
    level = bump_level(commits, major_version=major)
    if level == "major":
        return f"{major + 1}.0.0"
    if level == "minor":
        return f"{major}.{minor + 1}.0"
    if level == "patch":
        return f"{major}.{minor}.{patch + 1}"
    return f"{major}.{minor}.{patch}"


def _entry(commit: ParsedCommit) -> str:
    prefix = f"**{commit.scope}:** " if commit.scope else ""
    lines = [f"- {prefix}{commit.subject}"]
    for note in commit.breaking_notes:
        lines.append(f"  - BREAKING CHANGE: {note}" if note else "  - BREAKING CHANGE")
    return "\n".join(lines)


def _section_key(commit: ParsedCommit) -> str:
    if commit.breaking:
        return "breaking"
    if commit.conventional and commit.type == "feat":
        return "feat"
    if commit.conventional and commit.type == "fix":
        return "fix"
    return "other"


def render_release_notes(
    version: str,
    commits: Iterable[object],
    *,
    date: Optional[str] = None,
) -> str:
    """Render Markdown release notes for ``version``.

    Each commit appears once, in the first section that matches: breaking
    changes, then features, fixes, and other changes (which includes
    non-conventional messages). Within a section, commits keep their input
    order. Empty sections are omitted. ``date`` is an optional ``YYYY-MM-DD``
    string and is only rendered when given.
    """
    parse_version(version)
    heading = f"## [{version.lstrip('v')}]"
    if date:
        heading += f" - {date}"
    groups: dict[str, list[ParsedCommit]] = {key: [] for key, _ in _SECTIONS}
    for commit in _commit_list(commits):
        groups[_section_key(commit)].append(commit)

    out = [heading, ""]
    for key, title in _SECTIONS:
        if not groups[key]:
            continue
        out.append(f"### {title}")
        out.extend(_entry(c) for c in groups[key])
        out.append("")
    return "\n".join(out).rstrip("\n") + "\n"
