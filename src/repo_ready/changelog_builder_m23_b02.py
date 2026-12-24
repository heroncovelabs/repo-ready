"""Conventional Commits parsing and deterministic SemVer changelog helpers.

- ``parse_commit`` turns a commit message into a :class:`ConventionalCommit`
  (type, optional scope, ``!`` breaking marker, ``BREAKING CHANGE`` footer,
  subject). Messages that do not follow the convention are kept with
  ``type=None`` and ``conventional=False``.
- ``next_version`` computes the next SemVer ``MAJOR.MINOR.PATCH`` from a base
  version and a list of commits, including the pre-1.0 (``0.x``) rules.
- ``render_release_notes`` renders grouped Markdown release notes in a fixed
  order: breaking changes, features, fixes, other changes.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable, Optional, Union

__all__ = [
    "ConventionalCommit",
    "parse_commit",
    "parse_semver",
    "next_version",
    "render_release_notes",
]

_HEADER_RE = re.compile(
    r"^(?P<type>[A-Za-z][A-Za-z0-9-]*)"
    r"(?:\((?P<scope>[^()\r\n]*)\))?"
    r"(?P<bang>!)?"
    r":[ \t]+(?P<subject>\S.*?)[ \t]*$"
)
_BREAKING_FOOTER_RE = re.compile(r"^BREAKING[ -]CHANGE:[ \t]?(?P<text>.*)$")
_SEMVER_RE = re.compile(r"^v?(?P<major>0|[1-9]\d*)\.(?P<minor>0|[1-9]\d*)\.(?P<patch>0|[1-9]\d*)$")


@dataclass(frozen=True)
class ConventionalCommit:
    """A parsed commit message.

    ``type`` is lower-cased; ``scope`` is ``None`` when absent; ``breaking``
    is true for a ``!`` marker or a ``BREAKING CHANGE`` footer;
    ``conventional`` is false when the header does not match the convention,
    in which case ``type`` is ``None`` and ``subject`` is the whole first line.
    """

    raw: str
    type: Optional[str]
    scope: Optional[str]
    subject: str
    breaking: bool
    breaking_description: Optional[str]
    conventional: bool


def parse_commit(message: str) -> ConventionalCommit:
    """Parse a single commit message.

    Raises ``TypeError`` when ``message`` is not a string.
    """
    if not isinstance(message, str):
        raise TypeError("commit message must be a str")
    lines = message.replace("\r\n", "\n").split("\n")
    header = lines[0].strip() if lines else ""
    match = _HEADER_RE.match(header)

    breaking_description: Optional[str] = None
    footer_breaking = False
    for line in lines[1:]:
        footer = _BREAKING_FOOTER_RE.match(line)
        if footer:
            footer_breaking = True
            breaking_description = footer.group("text").strip()
            break

    if match is None:
        return ConventionalCommit(
            raw=message,
            type=None,
            scope=None,
            subject=header,
            breaking=footer_breaking,
            breaking_description=breaking_description,
            conventional=False,
        )

    scope = match.group("scope")
    if scope is not None:
        scope = scope.strip() or None
    return ConventionalCommit(
        raw=message,
        type=match.group("type").lower(),
        scope=scope,
        subject=match.group("subject"),
        breaking=bool(match.group("bang")) or footer_breaking,
        breaking_description=breaking_description,
        conventional=True,
    )


def parse_semver(version: str) -> tuple[int, int, int]:
    """Parse ``MAJOR.MINOR.PATCH`` (optional leading ``v``).

    Raises ``ValueError`` for anything else, including pre-release or build
    metadata, and ``TypeError`` for non-string input.
    """
    if not isinstance(version, str):
        raise TypeError("version must be a str")
    match = _SEMVER_RE.match(version.strip())
    if match is None:
        raise ValueError(f"invalid semantic version: {version!r}")
    return (int(match.group("major")), int(match.group("minor")), int(match.group("patch")))


def _coerce(commits: Iterable[Union[str, ConventionalCommit]]) -> list[ConventionalCommit]:
    parsed: list[ConventionalCommit] = []
    for commit in commits:
        if isinstance(commit, ConventionalCommit):
            parsed.append(commit)
        else:
            parsed.append(parse_commit(commit))
    return parsed


def next_version(base: str, commits: Iterable[Union[str, ConventionalCommit]]) -> str:
    """Return the next version for ``base`` given ``commits``.

    Rules (pre-1.0 rules apply while ``MAJOR == 0``):

    - breaking change: ``MAJOR+1`` (``MINOR+1`` while ``0.x``), reset lower parts;
    - ``feat``: ``MINOR+1``, reset patch;
    - anything else: ``PATCH+1``;
    - no commits: the base version is returned unchanged.

    Result is ``MAJOR.MINOR.PATCH`` without a leading ``v``.
    Raises ``ValueError`` for an invalid base version.
    """
    major, minor, patch = parse_semver(base)
    items = _coerce(commits)
    if not items:
        return f"{major}.{minor}.{patch}"

    pre_one = major == 0
    if any(c.breaking for c in items):
        if pre_one:
            minor, patch = minor + 1, 0
        else:
            major, minor, patch = major + 1, 0, 0
    elif any(c.conventional and c.type == "feat" for c in items):
        minor, patch = minor + 1, 0
    else:
        patch += 1
    return f"{major}.{minor}.{patch}"


_GROUPS = (
    "Breaking Changes",
    "Features",
    "Fixes",
    "Other Changes",
)


def _group_of(commit: ConventionalCommit) -> str:
    if commit.breaking:
        return _GROUPS[0]
    if commit.type == "feat":
        return _GROUPS[1]
    if commit.type == "fix":
        return _GROUPS[2]
    return _GROUPS[3]


def _entry(commit: ConventionalCommit) -> str:
    if commit.conventional and commit.scope:
        return f"- **{commit.scope}:** {commit.subject}"
    return f"- {commit.subject}"


def render_release_notes(version: str, commits: Iterable[Union[str, ConventionalCommit]]) -> str:
    """Render Markdown release notes for ``version``.

    Sections appear in the order Breaking Changes, Features, Fixes, Other
    Changes; empty sections are omitted. Entries inside a section are sorted
    by scope, subject and raw message so output is deterministic regardless
    of input order. A breaking commit is listed only under Breaking Changes.
    Raises ``ValueError`` for an invalid version.
    """
    parse_semver(version)
    items = _coerce(commits)

    buckets: dict[str, list[ConventionalCommit]] = {name: [] for name in _GROUPS}
    for commit in items:
        buckets[_group_of(commit)].append(commit)

    lines = [f"## {version.strip()}", ""]
    for name in _GROUPS:
        entries = buckets[name]
        if not entries:
            continue
        entries.sort(key=lambda c: ((c.scope or ""), c.subject, c.raw))
        lines.append(f"### {name}")
        lines.extend(_entry(c) for c in entries)
        lines.append("")
    if not items:
        lines.append("_No changes._")
        lines.append("")
    return "\n".join(lines)
