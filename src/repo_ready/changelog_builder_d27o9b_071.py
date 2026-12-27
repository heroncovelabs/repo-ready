"""Conventional Commits parsing and deterministic SemVer release notes.

- :func:`parse_commit` turns one commit message into a :class:`ParsedCommit`
  (type, optional scope, ``!`` breaking marker, ``BREAKING CHANGE`` footer,
  subject).  Messages that do not follow the convention are still returned,
  with ``conventional=False`` and ``type=None``.
- :func:`bump_level` and :func:`next_version` compute the next SemVer version
  from a base version and a commit list.  Pre-1.0 (``0.x``) rules apply when
  the base major version is ``0``: breaking changes and features bump the
  minor version, fixes bump the patch version, and the major version is never
  bumped automatically.
- :func:`render_release_notes` renders grouped Markdown release notes in the
  fixed order: breaking changes, features, fixes, other changes.

Everything is a pure function of its inputs, so the same input always yields
byte-identical output.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Iterable, Optional, Sequence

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
    r"(?:\((?P<scope>[^()\r\n]*)\))?"
    r"(?P<breaking>!)?"
    r": (?P<subject>\S.*)$"
)
_FOOTER_RE = re.compile(
    r"^(?P<token>BREAKING[ -]CHANGE|[A-Za-z][A-Za-z0-9-]*)(?::[ \t]| #)(?P<value>.*)$"
)
_BREAKING_FOOTER_RE = re.compile(r"^BREAKING[ -]CHANGE$")
_VERSION_RE = re.compile(r"^v?(?P<major>0|[1-9]\d*)\.(?P<minor>0|[1-9]\d*)\.(?P<patch>0|[1-9]\d*)$")

_SECTIONS = (
    ("breaking", "Breaking changes"),
    ("feat", "Features"),
    ("fix", "Fixes"),
    ("other", "Other changes"),
)


@dataclass(frozen=True)
class ParsedCommit:
    """A parsed commit message.

    ``type`` is lower-cased; ``scope`` is ``None`` when absent or empty.
    ``breaking`` is true for a ``!`` marker or a ``BREAKING CHANGE`` footer.
    ``breaking_description`` holds the text of the ``BREAKING CHANGE`` footer
    when one is present.  ``subject`` is the header description for
    conventional commits and the first line of the message otherwise.
    """

    raw: str
    subject: str
    conventional: bool
    type: Optional[str] = None
    scope: Optional[str] = None
    breaking: bool = False
    breaking_description: Optional[str] = None
    body: str = ""
    footers: tuple = field(default_factory=tuple)


def parse_commit(message: str) -> ParsedCommit:
    """Parse one commit message.  Never raises for malformed input."""
    text = message.replace("\r\n", "\n").replace("\r", "\n")
    lines = text.split("\n")
    header = lines[0].strip() if lines else ""
    rest = lines[1:]
    body = "\n".join(rest).strip("\n")

    match = _HEADER_RE.match(header)
    if match is None:
        return ParsedCommit(raw=message, subject=header, conventional=False)

    scope = (match.group("scope") or "").strip() or None
    footers: list = []
    breaking_description: Optional[str] = None
    for line in rest:
        footer = _FOOTER_RE.match(line.strip())
        if footer is None:
            continue
        token = footer.group("token")
        value = footer.group("value").strip()
        footers.append((token, value))
        if _BREAKING_FOOTER_RE.match(token) and breaking_description is None:
            breaking_description = value

    breaking = bool(match.group("breaking")) or breaking_description is not None
    return ParsedCommit(
        raw=message,
        subject=match.group("subject").strip(),
        conventional=True,
        type=match.group("type").lower(),
        scope=scope,
        breaking=breaking,
        breaking_description=breaking_description,
        body=body,
        footers=tuple(footers),
    )


def parse_version(version: str) -> tuple:
    """Return ``(major, minor, patch)`` for ``MAJOR.MINOR.PATCH`` (optional ``v``)."""
    match = _VERSION_RE.match(version.strip())
    if match is None:
        raise ValueError(f"not a MAJOR.MINOR.PATCH version: {version!r}")
    return (int(match.group("major")), int(match.group("minor")), int(match.group("patch")))


def bump_level(commits: Iterable[ParsedCommit], base_major: int = 1) -> Optional[str]:
    """Return ``"major"``, ``"minor"``, ``"patch"`` or ``None`` for the commits.

    ``base_major`` selects the rules: with ``base_major == 0`` a breaking
    change yields ``"minor"`` instead of ``"major"``.  Non-conventional and
    other-typed commits do not trigger a release on their own.
    """
    level: Optional[str] = None
    rank = {None: 0, "patch": 1, "minor": 2, "major": 3}
    for commit in commits:
        if commit.breaking:
            candidate = "minor" if base_major == 0 else "major"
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
    """Return the next version after ``base`` given ``commits``.

    When no commit triggers a release the base version is returned unchanged.
    """
    major, minor, patch = parse_version(base)
    level = bump_level(commits, base_major=major)
    if level == "major":
        return f"{major + 1}.0.0"
    if level == "minor":
        return f"{major}.{minor + 1}.0"
    if level == "patch":
        return f"{major}.{minor}.{patch + 1}"
    return f"{major}.{minor}.{patch}"


def _entry(commit: ParsedCommit) -> str:
    description = commit.subject
    if commit.breaking and commit.breaking_description:
        description = f"{description} ({commit.breaking_description})"
    if commit.scope:
        return f"- **{commit.scope}:** {description}"
    return f"- {description}"


def render_release_notes(
    version: str,
    commits: Sequence[ParsedCommit],
    date: Optional[str] = None,
) -> str:
    """Render grouped Markdown release notes for ``version``.

    Sections are emitted in the order breaking changes, features, fixes and
    other changes; empty sections are omitted.  Entries keep the input order
    within each section.  A breaking commit appears only in the breaking
    section.  ``date`` (e.g. ``"2024-01-31"``) is optional and only affects
    the heading.
    """
    groups: dict = {key: [] for key, _ in _SECTIONS}
    for commit in commits:
        if commit.breaking:
            groups["breaking"].append(commit)
        elif commit.type == "feat":
            groups["feat"].append(commit)
        elif commit.type == "fix":
            groups["fix"].append(commit)
        else:
            groups["other"].append(commit)

    heading = f"## [{version}]" + (f" - {date}" if date else "")
    lines = [heading, ""]
    for key, title in _SECTIONS:
        if not groups[key]:
            continue
        lines.append(f"### {title}")
        lines.append("")
        lines.extend(_entry(c) for c in groups[key])
        lines.append("")
    return "\n".join(lines).rstrip("\n") + "\n"
