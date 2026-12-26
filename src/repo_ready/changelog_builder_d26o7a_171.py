"""Conventional Commits parsing and deterministic SemVer changelog building.

- :func:`parse_commit` turns one commit message into a :class:`ParsedCommit`
  (type, optional scope, ``!`` breaking marker, ``BREAKING CHANGE`` footer,
  subject).  Messages that do not follow the convention are returned with
  ``conventional=False`` instead of raising.
- :func:`next_version` computes the next SemVer version from a base
  ``MAJOR.MINOR.PATCH`` version and a commit list.  Pre-1.0 (``0.y.z``)
  versions follow the initial-development rules: a breaking change or a
  feature bumps the minor version and a fix bumps the patch version; a
  breaking change never jumps to ``1.0.0`` on its own.
- :func:`render_release_notes` renders grouped Markdown release notes in the
  order breaking changes, features, fixes, other changes.  Output does not
  depend on the order of the input commits.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable, Optional, Sequence, Union

__all__ = [
    "ParsedCommit",
    "ReleaseBuild",
    "parse_commit",
    "parse_version",
    "bump_level",
    "next_version",
    "render_release_notes",
    "build_release",
]

_HEADER_RE = re.compile(
    r"^(?P<type>[A-Za-z][A-Za-z0-9-]*)"
    r"(?:\((?P<scope>[^()\r\n]+)\))?"
    r"(?P<bang>!)?"
    r": (?P<subject>\S.*?)[ \t]*$"
)
_BREAKING_FOOTER_RE = re.compile(
    r"^BREAKING[ -]CHANGE(?::[ \t]?|[ \t]#)(?P<text>.*)$"
)
_VERSION_RE = re.compile(
    r"^v?(?P<major>0|[1-9]\d*)\.(?P<minor>0|[1-9]\d*)\.(?P<patch>0|[1-9]\d*)$"
)

_SECTION_BREAKING = "Breaking Changes"
_SECTION_FEATURES = "Features"
_SECTION_FIXES = "Fixes"
_SECTION_OTHER = "Other Changes"
_SECTION_ORDER = (_SECTION_BREAKING, _SECTION_FEATURES, _SECTION_FIXES, _SECTION_OTHER)


@dataclass(frozen=True)
class ParsedCommit:
    """A parsed commit message.

    ``type`` and ``scope`` are ``None`` for non-conventional messages, and
    ``type`` is lower-cased.  ``breaking`` is true for a ``!`` marker or a
    ``BREAKING CHANGE`` footer.  ``breaking_description`` holds the footer
    text when one is present.
    """

    raw: str
    conventional: bool
    type: Optional[str]
    scope: Optional[str]
    subject: str
    breaking: bool
    breaking_description: Optional[str] = None


@dataclass(frozen=True)
class ReleaseBuild:
    """Result of :func:`build_release`."""

    version: str
    bump: Optional[str]
    notes: str


CommitInput = Union[str, ParsedCommit]


def parse_commit(message: str) -> ParsedCommit:
    """Parse a commit message following the Conventional Commits 1.0.0 format."""
    text = message.strip()
    lines = text.splitlines()
    header = lines[0].strip() if lines else ""

    breaking_description: Optional[str] = None
    for line in lines[1:]:
        footer = _BREAKING_FOOTER_RE.match(line.rstrip())
        if footer is not None:
            breaking_description = footer.group("text").strip()
            break

    match = _HEADER_RE.match(header)
    if match is None:
        return ParsedCommit(
            raw=message,
            conventional=False,
            type=None,
            scope=None,
            subject=header,
            breaking=breaking_description is not None,
            breaking_description=breaking_description,
        )

    scope = match.group("scope")
    if scope is not None:
        scope = scope.strip() or None
    return ParsedCommit(
        raw=message,
        conventional=True,
        type=match.group("type").lower(),
        scope=scope,
        subject=match.group("subject"),
        breaking=bool(match.group("bang")) or breaking_description is not None,
        breaking_description=breaking_description,
    )


def parse_version(version: str) -> tuple[int, int, int]:
    """Parse ``[v]MAJOR.MINOR.PATCH`` into a tuple of ints."""
    match = _VERSION_RE.match(version.strip())
    if match is None:
        raise ValueError(f"not a MAJOR.MINOR.PATCH version: {version!r}")
    return int(match.group("major")), int(match.group("minor")), int(match.group("patch"))


def bump_level(commits: Iterable[CommitInput]) -> Optional[str]:
    """Return the required bump (``"major"``, ``"minor"``, ``"patch"``) or ``None``.

    The bump is the strongest level required by any commit; this function
    reports the level before the pre-1.0 mapping is applied.
    """
    levels = {_commit_level(c) for c in _parse_all(commits)}
    for level in ("major", "minor", "patch"):
        if level in levels:
            return level
    return None


def next_version(base_version: str, commits: Iterable[CommitInput]) -> str:
    """Return the next version for ``base_version`` given ``commits``.

    With no releasable commits (only non-conventional or other-type commits)
    the base version is returned unchanged.  For ``0.y.z`` bases:

    - breaking change -> ``0.(y+1).0``
    - feature -> ``0.(y+1).0``
    - fix -> ``0.y.(z+1)``

    For ``>= 1.0.0`` bases the usual major/minor/patch rules apply.
    """
    major, minor, patch = parse_version(base_version)
    level = bump_level(commits)
    if level is None:
        return f"{major}.{minor}.{patch}"
    if major == 0:
        if level in ("major", "minor"):
            return f"0.{minor + 1}.0"
        return f"0.{minor}.{patch + 1}"
    if level == "major":
        return f"{major + 1}.0.0"
    if level == "minor":
        return f"{major}.{minor + 1}.0"
    return f"{major}.{minor}.{patch + 1}"


def render_release_notes(version: str, commits: Iterable[CommitInput]) -> str:
    """Render grouped Markdown release notes for ``version``.

    Sections appear in the order Breaking Changes, Features, Fixes, Other
    Changes; empty sections are omitted.  Breaking commits appear only under
    Breaking Changes.  Entries inside a section are sorted by scope, subject
    and raw message, so the output is independent of input order.
    """
    groups: dict[str, list[ParsedCommit]] = {name: [] for name in _SECTION_ORDER}
    for commit in _parse_all(commits):
        groups[_section(commit)].append(commit)

    lines = [f"## [{version}]", ""]
    for name in _SECTION_ORDER:
        entries = sorted(groups[name], key=_entry_key)
        if not entries:
            continue
        lines.append(f"### {name}")
        lines.append("")
        for commit in entries:
            lines.append(_entry_line(commit))
        lines.append("")
    return "\n".join(lines).rstrip("\n") + "\n"


def build_release(base_version: str, commits: Sequence[CommitInput]) -> ReleaseBuild:
    """Compute the next version and release notes in one call."""
    parsed = _parse_all(commits)
    version = next_version(base_version, parsed)
    return ReleaseBuild(
        version=version,
        bump=bump_level(parsed),
        notes=render_release_notes(version, parsed),
    )


def _parse_all(commits: Iterable[CommitInput]) -> list[ParsedCommit]:
    return [c if isinstance(c, ParsedCommit) else parse_commit(c) for c in commits]


def _commit_level(commit: ParsedCommit) -> Optional[str]:
    if commit.breaking:
        return "major"
    if commit.conventional and commit.type == "feat":
        return "minor"
    if commit.conventional and commit.type == "fix":
        return "patch"
    return None


def _section(commit: ParsedCommit) -> str:
    if commit.breaking:
        return _SECTION_BREAKING
    if commit.conventional and commit.type == "feat":
        return _SECTION_FEATURES
    if commit.conventional and commit.type == "fix":
        return _SECTION_FIXES
    return _SECTION_OTHER


def _entry_key(commit: ParsedCommit) -> tuple[str, str, str]:
    return (commit.scope or "", commit.subject, commit.raw)


def _entry_line(commit: ParsedCommit) -> str:
    text = commit.subject
    if commit.conventional and commit.scope:
        text = f"**{commit.scope}:** {text}"
    return f"- {text}"
