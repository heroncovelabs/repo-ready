"""Conventional Commits parsing, SemVer next-version and release-notes builder.

- :func:`parse_commit` turns one commit message into a :class:`ParsedCommit`
  (type, optional scope, ``!`` breaking marker, ``BREAKING CHANGE`` footer,
  subject).  Messages that do not follow the Conventional Commits header
  shape are kept with ``conventional=False`` and never influence the version.
- :func:`next_version` computes the next ``MAJOR.MINOR.PATCH`` version from a
  base version and a commit list.  While the base major is ``0`` the usual
  pre-1.0 rules apply: a breaking change bumps the minor version and a
  feature or fix bumps the patch version.
- :func:`render_release_notes` renders grouped Markdown release notes in the
  fixed order: breaking changes, features, fixes, other changes.

Everything is pure and deterministic: no clock, no environment, and the
output order follows the input order inside each group.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable, Optional, Sequence

__all__ = [
    "ParsedCommit",
    "parse_commit",
    "parse_version",
    "format_version",
    "bump_level",
    "next_version",
    "render_release_notes",
]

_HEADER_RE = re.compile(
    r"^(?P<type>[A-Za-z][A-Za-z0-9_-]*)"
    r"(?:\((?P<scope>[^()\r\n]*)\))?"
    r"(?P<bang>!)?"
    r": (?P<subject>\S.*?)\s*$"
)
_BREAKING_FOOTER_RE = re.compile(r"^BREAKING[ -]CHANGE: ?(?P<text>.*)$")
_FOOTER_RE = re.compile(r"^[A-Za-z][A-Za-z0-9 -]*: |^[A-Za-z][A-Za-z0-9-]* #")
_VERSION_RE = re.compile(r"^v?(?P<major>0|[1-9]\d*)\.(?P<minor>0|[1-9]\d*)\.(?P<patch>0|[1-9]\d*)$")

_SECTIONS = (
    ("breaking", "BREAKING CHANGES"),
    ("feat", "Features"),
    ("fix", "Bug Fixes"),
    ("other", "Other Changes"),
)


@dataclass(frozen=True)
class ParsedCommit:
    """A parsed commit message.

    ``type`` and ``scope`` are ``None`` when absent, and ``type`` is lowercased.
    ``breaking`` is true for a ``!`` marker or a ``BREAKING CHANGE`` /
    ``BREAKING-CHANGE`` footer on a conventional commit.  ``breaking_notes``
    holds one text per breaking footer; it is empty for a bare ``!``.
    """

    raw: str
    conventional: bool
    type: Optional[str]
    scope: Optional[str]
    subject: str
    breaking: bool = False
    breaking_notes: tuple[str, ...] = ()
    body: str = ""


def parse_commit(message: str) -> ParsedCommit:
    """Parse one commit message.

    A message is conventional when its first line matches
    ``type[(scope)][!]: subject``.  Otherwise the first line is the subject,
    the commit is not conventional and it is never breaking.
    """
    text = message.replace("\r\n", "\n").replace("\r", "\n").strip("\n")
    lines = text.split("\n") if text else [""]
    header = lines[0].strip()
    rest = lines[1:]

    match = _HEADER_RE.match(header)
    if match is None:
        return ParsedCommit(
            raw=message,
            conventional=False,
            type=None,
            scope=None,
            subject=header,
            body="\n".join(rest).strip("\n"),
        )

    scope = match.group("scope")
    if scope is not None:
        scope = scope.strip() or None

    notes: list[list[str]] = []
    current: Optional[list[str]] = None
    body_lines: list[str] = []
    for line in rest:
        footer = _BREAKING_FOOTER_RE.match(line)
        if footer is not None:
            current = [footer.group("text").strip()]
            notes.append(current)
            continue
        if current is not None:
            if not line.strip() or _FOOTER_RE.match(line):
                current = None
            else:
                current.append(line.strip())
            continue
        body_lines.append(line)

    breaking_notes = tuple(" ".join(part for part in parts if part) for parts in notes)
    breaking = bool(match.group("bang")) or bool(notes)
    body = "\n".join(body_lines).strip("\n")

    return ParsedCommit(
        raw=message,
        conventional=True,
        type=match.group("type").lower(),
        scope=scope,
        subject=match.group("subject").strip(),
        breaking=breaking,
        breaking_notes=breaking_notes,
        body=body,
    )


def parse_version(version: str) -> tuple[int, int, int]:
    """Parse ``MAJOR.MINOR.PATCH`` (optionally prefixed with ``v``)."""
    match = _VERSION_RE.match(version.strip())
    if match is None:
        raise ValueError(f"not a MAJOR.MINOR.PATCH version: {version!r}")
    return int(match.group("major")), int(match.group("minor")), int(match.group("patch"))


def format_version(parts: tuple[int, int, int]) -> str:
    """Format a ``(major, minor, patch)`` tuple as ``MAJOR.MINOR.PATCH``."""
    return "{}.{}.{}".format(*parts)


def bump_level(commits: Iterable[ParsedCommit]) -> Optional[str]:
    """Return the strongest bump implied by ``commits``.

    Returns ``"major"`` for a breaking change, ``"minor"`` for a ``feat``,
    ``"patch"`` for a ``fix`` and ``None`` when nothing is releasable.
    Non-conventional commits never contribute.
    """
    level: Optional[str] = None
    rank = {None: 0, "patch": 1, "minor": 2, "major": 3}
    for commit in commits:
        if not commit.conventional:
            continue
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


def next_version(base: str, commits: Sequence[ParsedCommit]) -> str:
    """Return the next version for ``base`` given ``commits``.

    With no releasable commits the base version is returned unchanged.  When
    the base major is ``0`` (pre-1.0) a breaking change bumps the minor
    version and a feature or fix bumps the patch version.
    """
    major, minor, patch = parse_version(base)
    level = bump_level(commits)
    if level is None:
        return format_version((major, minor, patch))

    if major == 0:
        level = {"major": "minor", "minor": "patch"}.get(level, level)

    if level == "major":
        return format_version((major + 1, 0, 0))
    if level == "minor":
        return format_version((major, minor + 1, 0))
    return format_version((major, minor, patch + 1))


def _entry(commit: ParsedCommit) -> list[str]:
    label = f"**{commit.scope}:** {commit.subject}" if commit.scope else commit.subject
    lines = [f"- {label}"]
    for note in commit.breaking_notes:
        if note:
            lines.append(f"  - {note}")
    return lines


def _section_key(commit: ParsedCommit) -> str:
    if commit.breaking:
        return "breaking"
    if commit.type == "feat":
        return "feat"
    if commit.type == "fix":
        return "fix"
    return "other"


def render_release_notes(
    version: str,
    commits: Sequence[ParsedCommit],
    date: Optional[str] = None,
) -> str:
    """Render Markdown release notes for ``version``.

    Sections appear in the order breaking changes, features, fixes, other
    changes; empty sections are omitted.  A breaking commit is listed only in
    the breaking section.  ``date`` is written verbatim when given, so the
    output is reproducible.  The result ends with a single newline.
    """
    heading = f"## [{version}]"
    if date:
        heading += f" - {date}"
    lines = [heading]

    groups: dict[str, list[ParsedCommit]] = {key: [] for key, _ in _SECTIONS}
    for commit in commits:
        groups[_section_key(commit)].append(commit)

    for key, title in _SECTIONS:
        if not groups[key]:
            continue
        lines.append("")
        lines.append(f"### {title}")
        for commit in groups[key]:
            lines.extend(_entry(commit))

    return "\n".join(lines) + "\n"
