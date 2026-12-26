"""Conventional Commits parsing and deterministic SemVer changelog building.

- :func:`parse_commit` parses one commit message into a :class:`Commit`
  (type, optional scope, ``!`` breaking marker, ``BREAKING CHANGE`` footer,
  subject).  Messages that do not follow the Conventional Commits header
  format are returned with ``conventional=False`` instead of raising.
- :func:`bump_level` / :func:`next_version` compute the next
  ``MAJOR.MINOR.PATCH`` version from a base version and a commit list.
  Before 1.0.0 a breaking change bumps the minor version (``0.x`` rules), and
  the major version stays at 0.
- :func:`render_release_notes` renders grouped Markdown release notes in the
  fixed order: breaking changes, features, bug fixes, other changes.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable, Optional, Sequence, Union

__all__ = [
    "Commit",
    "parse_commit",
    "parse_semver",
    "bump_level",
    "next_version",
    "render_release_notes",
]

# ``type(scope)!: subject`` -- scope is optional and must be non-empty when
# present; the ``!`` marks a breaking change.
_HEADER_RE = re.compile(
    r"^(?P<type>[A-Za-z][A-Za-z0-9_-]*)"
    r"(?:\((?P<scope>[^()\r\n]*[^()\s][^()\r\n]*)\))?"
    r"(?P<bang>!)?:[ \t]+(?P<subject>\S.*)$"
)
_BREAKING_FOOTER_RE = re.compile(r"^BREAKING[ -]CHANGE: ?(?P<text>.*)$")
_FOOTER_RE = re.compile(r"^(?:[A-Za-z][A-Za-z0-9_-]*|BREAKING[ -]CHANGE)(?:: | #)")
_SEMVER_RE = re.compile(r"^v?(?P<major>0|[1-9]\d*)\.(?P<minor>0|[1-9]\d*)\.(?P<patch>0|[1-9]\d*)$")

# Commit types that produce a section of their own.
_FEATURE_TYPES = frozenset({"feat"})
_FIX_TYPES = frozenset({"fix"})
_PATCH_TYPES = frozenset({"fix", "perf"})

_SECTION_TITLES = (
    ("breaking", "BREAKING CHANGES"),
    ("feature", "Features"),
    ("fix", "Bug Fixes"),
    ("other", "Other Changes"),
)


@dataclass(frozen=True)
class Commit:
    """One parsed commit message.

    For non-conventional messages ``type`` is ``None``, ``scope`` is ``None``,
    ``description`` is the first line of the message and ``breaking`` is
    ``False``.
    """

    raw: str
    description: str
    type: Optional[str] = None
    scope: Optional[str] = None
    breaking: bool = False
    breaking_description: Optional[str] = None
    body: str = ""
    conventional: bool = True


def parse_commit(message: str) -> Commit:
    """Parse a commit ``message`` (subject, optional body and footers)."""
    text = message.replace("\r\n", "\n").strip("\n")
    lines = text.split("\n") if text else [""]
    subject_line = lines[0].strip()
    body = "\n".join(lines[1:]).strip("\n")

    match = _HEADER_RE.match(subject_line)
    if match is None:
        return Commit(raw=message, description=subject_line, conventional=False)

    breaking = match.group("bang") is not None
    breaking_description: Optional[str] = None
    for line in body.split("\n"):
        footer = _BREAKING_FOOTER_RE.match(line)
        if footer is not None:
            breaking = True
            breaking_description = footer.group("text").strip()
            break

    scope = match.group("scope")
    return Commit(
        raw=message,
        description=match.group("subject").strip(),
        type=match.group("type").lower(),
        scope=scope.strip() if scope is not None else None,
        breaking=breaking,
        breaking_description=breaking_description,
        body=body,
        conventional=True,
    )


def parse_semver(version: str) -> tuple[int, int, int]:
    """Return ``(major, minor, patch)`` for a ``[v]MAJOR.MINOR.PATCH`` string."""
    match = _SEMVER_RE.match(version.strip())
    if match is None:
        raise ValueError(f"not a MAJOR.MINOR.PATCH version: {version!r}")
    return int(match.group("major")), int(match.group("minor")), int(match.group("patch"))


CommitLike = Union[str, Commit]


def _as_commit(item: CommitLike) -> Commit:
    return item if isinstance(item, Commit) else parse_commit(item)


def bump_level(commits: Iterable[CommitLike], base_version: Optional[str] = None) -> Optional[str]:
    """Return ``"major"``, ``"minor"``, ``"patch"`` or ``None`` for ``commits``.

    With ``base_version`` below 1.0.0 (``0.x.y``), breaking changes are
    reported as ``"minor"`` rather than ``"major"``.
    """
    pre_one = False
    if base_version is not None:
        pre_one = parse_semver(base_version)[0] == 0

    level: Optional[str] = None
    rank = {None: 0, "patch": 1, "minor": 2, "major": 3}
    for item in commits:
        commit = _as_commit(item)
        if commit.breaking:
            candidate = "minor" if pre_one else "major"
        elif commit.type in _FEATURE_TYPES:
            candidate = "minor"
        elif commit.type in _PATCH_TYPES:
            candidate = "patch"
        else:
            candidate = None
        if rank[candidate] > rank[level]:
            level = candidate
    return level


def next_version(base_version: str, commits: Iterable[CommitLike]) -> str:
    """Return the next version after ``base_version`` for ``commits``.

    When no commit warrants a release the base version is returned unchanged.
    The result is always ``MAJOR.MINOR.PATCH`` without a ``v`` prefix.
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


def _entry_line(commit: Commit) -> str:
    if commit.scope:
        return f"- **{commit.scope}:** {commit.description}"
    return f"- {commit.description}"


def _section_key(commit: Commit) -> str:
    if commit.breaking:
        return "breaking"
    if commit.type in _FEATURE_TYPES:
        return "feature"
    if commit.type in _FIX_TYPES:
        return "fix"
    return "other"


def render_release_notes(
    version: str,
    commits: Iterable[CommitLike],
    date: Optional[str] = None,
) -> str:
    """Render Markdown release notes for ``version`` from ``commits``.

    Sections appear in the order breaking changes, features, bug fixes, other
    changes; empty sections are omitted.  Within a section entries are sorted
    by ``(scope, description, raw message)`` so the output does not depend on
    the order in which commits were supplied.  ``date`` (``YYYY-MM-DD``) is
    appended to the heading when given.
    """
    parsed = [_as_commit(item) for item in commits]
    buckets: dict[str, list[Commit]] = {key: [] for key, _ in _SECTION_TITLES}
    for commit in parsed:
        buckets[_section_key(commit)].append(commit)

    heading = f"## {version.strip().lstrip('v')}"
    if date:
        heading += f" - {date}"
    lines = [heading, ""]

    for key, title in _SECTION_TITLES:
        entries = sorted(
            buckets[key],
            key=lambda c: (c.scope or "", c.description, c.raw),
        )
        if not entries:
            continue
        lines.append(f"### {title}")
        lines.append("")
        for commit in entries:
            lines.append(_entry_line(commit))
            if key == "breaking" and commit.breaking_description:
                lines.append(f"  - {commit.breaking_description}")
        lines.append("")

    if len(lines) == 2:
        lines.append("No changes.")
        lines.append("")
    return "\n".join(lines).rstrip("\n") + "\n"
