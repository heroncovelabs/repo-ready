"""Conventional Commits parsing and deterministic SemVer release notes.

- :func:`parse_commit` turns one commit message into a
  :class:`ConventionalCommit` (type, optional scope, ``!`` breaking marker,
  ``BREAKING CHANGE`` footers, subject).  Messages that do not follow the
  Conventional Commits header format are returned with ``conventional=False``
  and are never treated as feature or fix commits.
- :func:`bump_level` and :func:`next_version` compute the next SemVer version
  from a base ``MAJOR.MINOR.PATCH`` version and a commit list.  Pre-1.0 rules
  (``0.x``): breaking changes and features bump the minor version, fixes bump
  the patch version.  From ``1.0.0`` on: breaking changes bump the major,
  features bump the minor, fixes bump the patch.  Commits that do not warrant a
  release leave the version unchanged.
- :func:`render_release_notes` renders Markdown release notes grouped as
  *Breaking Changes*, *Features*, *Bug Fixes* and *Other Changes*, in that
  order.  Output depends only on its inputs (no implicit clock or locale).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Iterable, Optional, Sequence

__all__ = [
    "ConventionalCommit",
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
    r"(?P<bang>!)?"
    r": (?P<subject>\S.*)$"
)
_FOOTER_RE = re.compile(
    r"^(?P<token>BREAKING CHANGE|BREAKING-CHANGE|[A-Za-z0-9][A-Za-z0-9-]*)"
    r"(?::[ \t]| #)(?P<value>.*)$"
)
_BREAKING_TOKENS = ("BREAKING CHANGE", "BREAKING-CHANGE")
_VERSION_RE = re.compile(r"^v?(?P<major>0|[1-9]\d*)\.(?P<minor>0|[1-9]\d*)\.(?P<patch>0|[1-9]\d*)$")

_SECTION_BREAKING = "Breaking Changes"
_SECTION_FEATURES = "Features"
_SECTION_FIXES = "Bug Fixes"
_SECTION_OTHER = "Other Changes"
_SECTION_ORDER = (_SECTION_BREAKING, _SECTION_FEATURES, _SECTION_FIXES, _SECTION_OTHER)


@dataclass(frozen=True)
class ConventionalCommit:
    """A parsed commit message."""

    raw: str
    conventional: bool
    type: Optional[str]
    scope: Optional[str]
    subject: str
    breaking: bool
    breaking_notes: tuple[str, ...] = ()
    body: str = ""
    footers: tuple[tuple[str, str], ...] = field(default=())


def _split_blocks(lines: Sequence[str]) -> list[list[str]]:
    blocks: list[list[str]] = []
    current: list[str] = []
    for line in lines:
        if line.strip() == "":
            if current:
                blocks.append(current)
                current = []
        else:
            current.append(line)
    if current:
        blocks.append(current)
    return blocks


def parse_commit(message: str) -> ConventionalCommit:
    """Parse one commit message.

    The first line is the header.  Blocks after the header are footers when
    their first line looks like ``Token: value`` or ``Token #value`` (a
    ``BREAKING CHANGE`` / ``BREAKING-CHANGE`` token marks a breaking change);
    continuation lines of a footer are folded into its value.  Other blocks
    form the body.
    """
    text = message.replace("\r\n", "\n").replace("\r", "\n").strip("\n")
    lines = text.split("\n") if text else [""]
    header = lines[0].strip()
    match = _HEADER_RE.match(header)

    body_blocks: list[str] = []
    footers: list[tuple[str, str]] = []
    breaking_notes: list[str] = []
    for block in _split_blocks(lines[1:]):
        first = _FOOTER_RE.match(block[0])
        if first is None:
            body_blocks.append("\n".join(block))
            continue
        token = first.group("token")
        value_lines = [first.group("value").strip()]
        for cont in block[1:]:
            value_lines.append(cont.strip())
        value = "\n".join(value_lines).strip()
        footers.append((token, value))
        if token in _BREAKING_TOKENS:
            breaking_notes.append(value)

    if match is None:
        subject = header
        footer_breaking = bool(breaking_notes)
        return ConventionalCommit(
            raw=message,
            conventional=False,
            type=None,
            scope=None,
            subject=subject,
            breaking=footer_breaking,
            breaking_notes=tuple(breaking_notes),
            body="\n\n".join(body_blocks),
            footers=tuple(footers),
        )

    breaking = match.group("bang") is not None or bool(breaking_notes)
    return ConventionalCommit(
        raw=message,
        conventional=True,
        type=match.group("type").lower(),
        scope=match.group("scope"),
        subject=match.group("subject").strip(),
        breaking=breaking,
        breaking_notes=tuple(breaking_notes),
        body="\n\n".join(body_blocks),
        footers=tuple(footers),
    )


def parse_commits(messages: Iterable[str]) -> list[ConventionalCommit]:
    """Parse several commit messages, preserving their order."""
    return [parse_commit(m) for m in messages]


def parse_version(version: str) -> tuple[int, int, int]:
    """Parse ``MAJOR.MINOR.PATCH`` (optionally prefixed with ``v``)."""
    match = _VERSION_RE.match(version.strip())
    if match is None:
        raise ValueError(f"not a MAJOR.MINOR.PATCH version: {version!r}")
    return int(match.group("major")), int(match.group("minor")), int(match.group("patch"))


def bump_level(commits: Iterable[ConventionalCommit], base_version: str = "1.0.0") -> Optional[str]:
    """Return ``"major"``, ``"minor"``, ``"patch"`` or ``None`` for *commits*.

    The level is the strongest one required by any commit, mapped through the
    pre-1.0 rules when *base_version* is ``0.x.y``.  ``None`` means no release.
    """
    parse_version(base_version)
    pre_1_0 = parse_version(base_version)[0] == 0
    level: Optional[str] = None
    rank = {None: 0, "patch": 1, "minor": 2, "major": 3}
    for commit in commits:
        if commit.breaking:
            candidate = "minor" if pre_1_0 else "major"
        elif commit.conventional and commit.type == "feat":
            candidate = "minor"
        elif commit.conventional and commit.type == "fix":
            candidate = "patch"
        else:
            continue
        if rank[candidate] > rank[level]:
            level = candidate
    return level


def next_version(base_version: str, commits: Iterable[ConventionalCommit]) -> str:
    """Return the next version for *base_version* given *commits*.

    Returns *base_version* (normalised without a ``v`` prefix) when no commit
    warrants a release.
    """
    major, minor, patch = parse_version(base_version)
    level = bump_level(commits, base_version)
    if level == "major":
        return f"{major + 1}.0.0"
    if level == "minor":
        return f"{major}.{minor + 1}.0"
    if level == "patch":
        return f"{major}.{minor}.{patch + 1}"
    return f"{major}.{minor}.{patch}"


def _entry(commit: ConventionalCommit) -> str:
    if commit.conventional and commit.scope:
        return f"- **{commit.scope}:** {commit.subject}"
    return f"- {commit.subject}"


def render_release_notes(
    version: str,
    commits: Iterable[ConventionalCommit],
    date: Optional[str] = None,
) -> str:
    """Render Markdown release notes for *version*.

    Sections appear in the order Breaking Changes, Features, Bug Fixes, Other
    Changes; empty sections are omitted.  A commit that is breaking is listed
    only under Breaking Changes.  Commits keep their input order within a
    section.  ``date`` is written verbatim when given.
    """
    parse_version(version)
    sections: dict[str, list[str]] = {name: [] for name in _SECTION_ORDER}
    for commit in commits:
        entry = _entry(commit)
        if commit.breaking:
            sections[_SECTION_BREAKING].append(entry)
            for note in commit.breaking_notes:
                sections[_SECTION_BREAKING].append(f"  - BREAKING CHANGE: {note}")
        elif commit.conventional and commit.type == "feat":
            sections[_SECTION_FEATURES].append(entry)
        elif commit.conventional and commit.type == "fix":
            sections[_SECTION_FIXES].append(entry)
        else:
            sections[_SECTION_OTHER].append(entry)

    version = version.strip()
    if version.startswith("v"):
        version = version[1:]
    heading = f"## [{version}]" + (f" - {date}" if date else "")
    out = [heading, ""]
    for name in _SECTION_ORDER:
        if sections[name]:
            out.append(f"### {name}")
            out.append("")
            out.extend(sections[name])
            out.append("")
    return "\n".join(out).rstrip("\n") + "\n"
