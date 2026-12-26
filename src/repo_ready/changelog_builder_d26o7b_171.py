"""Conventional Commits parsing and deterministic SemVer release building.

- :func:`parse_commit` splits a commit message into type, scope, breaking
  marker (``!``), ``BREAKING CHANGE`` footer, description and body.
  Messages that do not follow the convention are returned with
  ``conventional=False`` and are never treated as breaking.
- :func:`next_version` computes the next SemVer version from a base version
  and a commit list.  Pre-1.0 (``0.x``) versions follow the usual rules: a
  breaking change or ``feat`` bumps the minor version and ``fix`` bumps the
  patch version.  From ``1.0.0`` on, breaking changes bump major, ``feat``
  bumps minor and ``fix`` bumps patch.
- :func:`render_release_notes` renders Markdown release notes grouped as
  Breaking Changes, Features, Fixes and Other Changes.  Each commit appears in
  exactly one group and keeps its input order, so the output is deterministic.

Only the standard library is used.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Iterable, Optional

__all__ = [
    "BREAKING_SECTION",
    "FEATURES_SECTION",
    "FIXES_SECTION",
    "OTHER_SECTION",
    "ParsedCommit",
    "Release",
    "build_release",
    "bump_level",
    "group_commits",
    "next_version",
    "parse_commit",
    "parse_semver",
    "render_release_notes",
]

BREAKING_SECTION = "Breaking Changes"
FEATURES_SECTION = "Features"
FIXES_SECTION = "Fixes"
OTHER_SECTION = "Other Changes"

_SECTION_ORDER = (BREAKING_SECTION, FEATURES_SECTION, FIXES_SECTION, OTHER_SECTION)

_HEADER_RE = re.compile(
    r"^(?P<type>[A-Za-z][A-Za-z0-9-]*)"
    r"(?:\((?P<scope>[^()\r\n]*)\))?"
    r"(?P<bang>!)?"
    r": (?P<description>\S.*)$"
)
_FOOTER_RE = re.compile(
    r"^(?P<token>BREAKING[ -]CHANGE|[A-Za-z][A-Za-z0-9-]*)(?:: | #)(?P<value>.*)$"
)
_BREAKING_TOKENS = ("BREAKING CHANGE", "BREAKING-CHANGE")
_SEMVER_RE = re.compile(r"^v?(?P<major>0|[1-9]\d*)\.(?P<minor>0|[1-9]\d*)\.(?P<patch>0|[1-9]\d*)$")


@dataclass(frozen=True)
class ParsedCommit:
    """A parsed commit message.

    For non-conventional messages ``type`` and ``scope`` are ``None``,
    ``description`` is the first line, and ``breaking`` is ``False``.
    """

    raw: str
    conventional: bool
    type: Optional[str] = None
    scope: Optional[str] = None
    description: str = ""
    body: str = ""
    footers: tuple[tuple[str, str], ...] = field(default_factory=tuple)
    breaking_marker: bool = False
    breaking_footer: bool = False

    @property
    def breaking(self) -> bool:
        """True when the commit has a ``!`` marker or a BREAKING CHANGE footer."""
        return self.breaking_marker or self.breaking_footer


@dataclass(frozen=True)
class Release:
    """Result of :func:`build_release`."""

    base_version: str
    version: str
    bump: Optional[str]
    notes: str


def parse_commit(message: str) -> ParsedCommit:
    """Parse a commit message in the Conventional Commits format."""
    text = message.replace("\r\n", "\n").replace("\r", "\n").strip("\n")
    lines = text.split("\n")
    header = lines[0].strip() if lines else ""
    match = _HEADER_RE.match(header)
    if match is None:
        return ParsedCommit(raw=message, conventional=False, description=header)

    rest = lines[1:]
    # Drop the blank separator line(s) between the header and the rest.
    while rest and not rest[0].strip():
        rest = rest[1:]

    paragraphs = _split_paragraphs(rest)
    footers: list[tuple[str, str]] = []
    # The final paragraph is a footer block when it starts with a footer line.
    if paragraphs and _FOOTER_RE.match(paragraphs[-1][0]):
        footers = _parse_footers(paragraphs.pop())
    body = "\n\n".join("\n".join(para) for para in paragraphs)
    breaking_footer = any(token in _BREAKING_TOKENS for token, _ in footers)

    return ParsedCommit(
        raw=message,
        conventional=True,
        type=match.group("type").lower(),
        scope=match.group("scope"),
        description=match.group("description").strip(),
        body=body,
        footers=tuple(footers),
        breaking_marker=match.group("bang") is not None,
        breaking_footer=breaking_footer,
    )


def _split_paragraphs(lines: list[str]) -> list[list[str]]:
    paragraphs: list[list[str]] = []
    current: list[str] = []
    for line in lines:
        if line.strip():
            current.append(line)
        elif current:
            paragraphs.append(current)
            current = []
    if current:
        paragraphs.append(current)
    return paragraphs


def _parse_footers(lines: list[str]) -> list[tuple[str, str]]:
    """Parse a footer block; the first line is known to start a footer."""
    footers: list[tuple[str, str]] = []
    for line in lines:
        match = _FOOTER_RE.match(line)
        if match is not None:
            footers.append((match.group("token"), match.group("value").strip()))
        else:
            # Continuation line of the previous footer value.
            token, value = footers[-1]
            footers[-1] = (token, f"{value}\n{line.strip()}".strip())
    return footers


def parse_semver(version: str) -> tuple[int, int, int]:
    """Parse ``MAJOR.MINOR.PATCH`` (optionally prefixed with ``v``)."""
    match = _SEMVER_RE.match(version.strip())
    if match is None:
        raise ValueError(f"not a MAJOR.MINOR.PATCH version: {version!r}")
    return int(match.group("major")), int(match.group("minor")), int(match.group("patch"))


def bump_level(commits: Iterable[ParsedCommit | str], base_version: str) -> Optional[str]:
    """Return ``"major"``, ``"minor"``, ``"patch"`` or ``None`` for the commit list.

    ``base_version`` decides the rules: a breaking change is a ``major`` bump
    only from 1.0.0 on; below 1.0.0 it is a ``minor`` bump.
    """
    major, _, _ = parse_semver(base_version)
    level: Optional[str] = None
    rank = {None: 0, "patch": 1, "minor": 2, "major": 3}
    for item in commits:
        commit = parse_commit(item) if isinstance(item, str) else item
        if not commit.conventional:
            continue
        if commit.breaking:
            candidate = "major" if major >= 1 else "minor"
        elif commit.type == "feat":
            candidate = "minor"
        elif commit.type == "fix":
            candidate = "patch"
        else:
            candidate = None
        if candidate is not None and rank[candidate] > rank[level]:
            level = candidate
    return level


def next_version(base_version: str, commits: Iterable[ParsedCommit | str]) -> str:
    """Return the next SemVer version for ``base_version`` and ``commits``.

    If no commit triggers a release the base version is returned unchanged.
    """
    major, minor, patch = parse_semver(base_version)
    level = bump_level(commits, base_version)
    if level == "major":
        return f"{major + 1}.0.0"
    if level == "minor":
        return f"{major}.{minor + 1}.0"
    if level == "patch":
        return f"{major}.{minor}.{patch + 1}"
    return f"{major}.{minor}.{patch}"


def group_commits(commits: Iterable[ParsedCommit | str]) -> dict[str, list[ParsedCommit]]:
    """Group commits into the four release-note sections, keeping input order."""
    groups: dict[str, list[ParsedCommit]] = {name: [] for name in _SECTION_ORDER}
    for item in commits:
        commit = parse_commit(item) if isinstance(item, str) else item
        if commit.breaking:
            groups[BREAKING_SECTION].append(commit)
        elif commit.conventional and commit.type == "feat":
            groups[FEATURES_SECTION].append(commit)
        elif commit.conventional and commit.type == "fix":
            groups[FIXES_SECTION].append(commit)
        else:
            groups[OTHER_SECTION].append(commit)
    return groups


def _entry(commit: ParsedCommit) -> str:
    if commit.conventional:
        if commit.scope:
            return f"- **{commit.scope}:** {commit.description}"
        return f"- {commit.description}"
    return f"- {commit.description}"


def render_release_notes(
    version: str,
    commits: Iterable[ParsedCommit | str],
    date: Optional[str] = None,
) -> str:
    """Render Markdown release notes for ``version``.

    Empty sections are omitted.  ``date`` (``YYYY-MM-DD``) is optional.
    """
    heading = f"## [{version}]" + (f" - {date}" if date else "")
    lines = [heading, ""]
    groups = group_commits(commits)
    for name in _SECTION_ORDER:
        entries = groups[name]
        if not entries:
            continue
        lines.append(f"### {name}")
        lines.append("")
        lines.extend(_entry(commit) for commit in entries)
        lines.append("")
    return "\n".join(lines).rstrip("\n") + "\n"


def build_release(
    base_version: str,
    commits: Iterable[ParsedCommit | str],
    date: Optional[str] = None,
) -> Release:
    """Compute the next version and its release notes in one call."""
    items = list(commits)
    version = next_version(base_version, items)
    level = bump_level(items, base_version)
    notes = render_release_notes(version, items, date=date)
    return Release(base_version=base_version, version=version, bump=level, notes=notes)
