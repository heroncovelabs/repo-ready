"""Conventional Commits parser and deterministic SemVer changelog builder.

- :func:`parse_commit` splits a commit message into type, optional scope,
  breaking marker (``!`` or a ``BREAKING CHANGE:`` / ``BREAKING-CHANGE:``
  footer), subject and footers.  Messages that do not follow the convention
  are returned with ``conventional=False`` and are never release-relevant.
- :func:`bump_level` and :func:`next_version` compute the next SemVer version
  from a base version and a commit list.  Pre-1.0 (``0.x``) rules apply while
  the major version is zero: a breaking change bumps the minor version, and
  features and fixes bump the patch version.
- :func:`render_release_notes` renders grouped Markdown release notes in the
  fixed order: breaking changes, features, bug fixes, other changes.

Everything is pure and deterministic: the same inputs always produce the same
outputs, and commit order is preserved within each group.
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
    r"^(?P<type>[A-Za-z]+)"
    r"(?:\((?P<scope>[^()\r\n]+)\))?"
    r"(?P<bang>!)?"
    r": (?P<subject>\S.*)$"
)
_BREAKING_FOOTER_RE = re.compile(r"^BREAKING[ -]CHANGE: ?(?P<text>.*)$")
_FOOTER_RE = re.compile(r"^(?P<token>[A-Za-z][A-Za-z-]*|BREAKING CHANGE)(?:: | #)(?P<value>.*)$")
_SEMVER_RE = re.compile(
    r"^v?(?P<major>0|[1-9]\d*)\.(?P<minor>0|[1-9]\d*)\.(?P<patch>0|[1-9]\d*)$"
)

FEATURE_TYPES = frozenset({"feat"})
FIX_TYPES = frozenset({"fix"})

_SECTION_TITLES = (
    ("breaking", "BREAKING CHANGES"),
    ("feat", "Features"),
    ("fix", "Bug Fixes"),
    ("other", "Other Changes"),
)


@dataclass(frozen=True)
class ParsedCommit:
    """Structured view of one commit message."""

    raw: str
    subject: str
    conventional: bool
    type: Optional[str] = None
    scope: Optional[str] = None
    breaking: bool = False
    breaking_description: Optional[str] = None
    footers: tuple[tuple[str, str], ...] = field(default_factory=tuple)


def parse_commit(message: str) -> ParsedCommit:
    """Parse a commit message following the Conventional Commits 1.0.0 format.

    Non-conventional messages yield ``conventional=False``, ``type=None`` and
    the first line as ``subject``.  The type is lower-cased; the scope and
    subject are kept verbatim.
    """
    text = message.replace("\r\n", "\n").replace("\r", "\n").strip("\n")
    lines = text.split("\n") if text else [""]
    header = lines[0].strip()
    body_lines = lines[1:]

    footers: list[tuple[str, str]] = []
    breaking_desc: Optional[str] = None
    # Footers are only recognised after the header and a blank line separator
    # (or directly after the body); the body itself is not scanned.
    in_footer = False
    for line in body_lines:
        if not line.strip():
            in_footer = True
            continue
        if not in_footer:
            continue
        m_break = _BREAKING_FOOTER_RE.match(line)
        if m_break:
            if breaking_desc is None:
                breaking_desc = m_break.group("text").strip()
            footers.append(("BREAKING CHANGE", m_break.group("text").strip()))
            continue
        m_foot = _FOOTER_RE.match(line)
        if m_foot:
            footers.append((m_foot.group("token"), m_foot.group("value").strip()))

    m = _HEADER_RE.match(header)
    if not m:
        return ParsedCommit(
            raw=message,
            subject=header,
            conventional=False,
            footers=tuple(footers),
        )

    breaking = bool(m.group("bang")) or breaking_desc is not None
    return ParsedCommit(
        raw=message,
        subject=m.group("subject").strip(),
        conventional=True,
        type=m.group("type").lower(),
        scope=m.group("scope"),
        breaking=breaking,
        breaking_description=breaking_desc,
        footers=tuple(footers),
    )


def parse_version(version: str) -> tuple[int, int, int]:
    """Return ``(major, minor, patch)`` for a plain ``[v]MAJOR.MINOR.PATCH``.

    Pre-release and build metadata are rejected with :class:`ValueError`.
    """
    m = _SEMVER_RE.match(version.strip())
    if not m:
        raise ValueError(f"not a plain SemVer version: {version!r}")
    return int(m.group("major")), int(m.group("minor")), int(m.group("patch"))


def bump_level(commits: Iterable[ParsedCommit | str]) -> Optional[str]:
    """Return the strongest bump (``"major"``, ``"minor"``, ``"patch"``) or None.

    Only conventional commits count.  A breaking change is ``"major"`` (for
    ``0.x`` this is applied as a minor bump by :func:`next_version`), a
    ``feat`` is ``"minor"`` and a ``fix`` is ``"patch"``.  Other types do not
    trigger a release.
    """
    level: Optional[str] = None
    rank = {None: 0, "patch": 1, "minor": 2, "major": 3}
    for commit in commits:
        parsed = parse_commit(commit) if isinstance(commit, str) else commit
        if not parsed.conventional:
            continue
        if parsed.breaking:
            candidate = "major"
        elif parsed.type in FEATURE_TYPES:
            candidate = "minor"
        elif parsed.type in FIX_TYPES:
            candidate = "patch"
        else:
            continue
        if rank[candidate] > rank[level]:
            level = candidate
    return level


def next_version(base: str, commits: Iterable[ParsedCommit | str]) -> Optional[str]:
    """Compute the next SemVer version after ``base`` for ``commits``.

    Returns ``None`` when no commit warrants a release.  ``base`` must be a
    plain ``MAJOR.MINOR.PATCH`` version (optionally ``v``-prefixed); the result
    is returned without the ``v`` prefix.

    Rules:
      * ``>= 1.0.0``: breaking -> major, feat -> minor, fix -> patch.
      * ``0.x.y`` (pre-1.0): breaking -> ``0.(x+1).0``, feat and fix -> patch.
    """
    major, minor, patch = parse_version(base)
    level = bump_level(commits)
    if level is None:
        return None
    if major == 0:
        if level == "major":
            return f"0.{minor + 1}.0"
        return f"0.{minor}.{patch + 1}"
    if level == "major":
        return f"{major + 1}.0.0"
    if level == "minor":
        return f"{major}.{minor + 1}.0"
    return f"{major}.{minor}.{patch + 1}"


def _section_key(commit: ParsedCommit) -> str:
    if commit.breaking:
        return "breaking"
    if commit.type in FEATURE_TYPES:
        return "feat"
    if commit.type in FIX_TYPES:
        return "fix"
    return "other"


def _entry(commit: ParsedCommit) -> str:
    if commit.conventional:
        description = commit.subject
        if commit.breaking and commit.breaking_description:
            description = f"{description} ({commit.breaking_description})"
        if commit.scope:
            return f"- **{commit.scope}**: {description}"
        return f"- {description}"
    return f"- {commit.subject}"


def render_release_notes(
    version: str,
    commits: Sequence[ParsedCommit | str],
    *,
    date: Optional[str] = None,
) -> str:
    """Render grouped Markdown release notes for ``version``.

    Sections appear in the order breaking changes, features, bug fixes and
    other changes; empty sections are omitted.  A breaking commit is listed
    once, under breaking changes.  Commit order is preserved within a section.
    ``date`` (e.g. ``"2024-01-31"``) is appended to the heading when given.
    """
    parsed = [parse_commit(c) if isinstance(c, str) else c for c in commits]
    groups: dict[str, list[ParsedCommit]] = {key: [] for key, _ in _SECTION_TITLES}
    for commit in parsed:
        groups[_section_key(commit)].append(commit)

    heading = f"## [{version.strip().lstrip('v')}]"
    if date:
        heading += f" - {date}"
    lines = [heading, ""]
    for key, title in _SECTION_TITLES:
        if not groups[key]:
            continue
        lines.append(f"### {title}")
        lines.append("")
        lines.extend(_entry(c) for c in groups[key])
        lines.append("")
    return "\n".join(lines).rstrip("\n") + "\n"
