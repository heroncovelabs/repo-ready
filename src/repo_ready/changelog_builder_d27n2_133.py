"""Conventional Commits parsing and deterministic SemVer release notes.

Pure standard library.

- :func:`parse_commit` turns one commit message into a :class:`ParsedCommit`
  (type, optional scope, ``!`` breaking marker, ``BREAKING CHANGE`` footer,
  subject). Messages that do not follow the Conventional Commits header
  form are kept with ``conventional=False`` and never bump the version.
- :func:`next_version` computes the next ``MAJOR.MINOR.PATCH`` from a base
  version and a commit list. Breaking changes bump MAJOR (MINOR while the
  major version is 0), ``feat`` bumps MINOR (PATCH while the major version is
  0), ``fix`` bumps PATCH. Lower-precedence bumps reset nothing above them.
  While MAJOR is 0 the 0.x convention is used: a breaking change is a MINOR
  bump, and features are PATCH bumps because a 0.x MINOR is the
  "incompatible" slot for caret ranges.
- :func:`render_release_notes` renders grouped Markdown in the fixed order
  Breaking Changes, Features, Bug Fixes, Other Changes. Empty groups are
  omitted and commits keep their input order within a group, so the output is
  deterministic for a given input.
- :func:`build_release` combines the two into ``(version, markdown)``.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Iterable, Sequence

__all__ = [
    "ParsedCommit",
    "parse_commit",
    "parse_commits",
    "bump_level",
    "next_version",
    "render_release_notes",
    "build_release",
]

_HEADER_RE = re.compile(
    r"^(?P<type>[A-Za-z][A-Za-z0-9_-]*)"
    r"(?:\((?P<scope>[^()\r\n]*)\))?"
    r"(?P<bang>!)?"
    r": (?P<subject>\S.*)$"
)
_BREAKING_FOOTER_RE = re.compile(r"^BREAKING[ -]CHANGE: ?(?P<text>.*)$")
_SEMVER_RE = re.compile(r"^v?(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)$")

_GROUP_BREAKING = "breaking"
_GROUP_FEATURES = "features"
_GROUP_FIXES = "fixes"
_GROUP_OTHER = "other"
_GROUP_ORDER = (_GROUP_BREAKING, _GROUP_FEATURES, _GROUP_FIXES, _GROUP_OTHER)
_GROUP_TITLES = {
    _GROUP_BREAKING: "Breaking Changes",
    _GROUP_FEATURES: "Features",
    _GROUP_FIXES: "Bug Fixes",
    _GROUP_OTHER: "Other Changes",
}


@dataclass(frozen=True)
class ParsedCommit:
    """A parsed commit message.

    ``type`` and ``scope`` are lowercase-preserved as written (``type`` is
    ``None`` for non-conventional messages). ``subject`` is the header
    description, or the first line for non-conventional messages.
    ``breaking`` is True for a ``!`` marker or a ``BREAKING CHANGE`` /
    ``BREAKING-CHANGE`` footer. ``breaking_description`` holds the footer text.
    """

    raw: str
    subject: str
    type: str | None = None
    scope: str | None = None
    breaking: bool = False
    breaking_description: str | None = None
    body: str = ""
    conventional: bool = False
    footers: tuple[str, ...] = field(default_factory=tuple)


def parse_commit(message: str) -> ParsedCommit:
    """Parse a single commit message. Never raises for string input."""
    if not isinstance(message, str):
        raise TypeError("commit message must be a string")
    text = message.replace("\r\n", "\n").strip("\n")
    lines = text.split("\n") if text else [""]
    header = lines[0].strip()
    rest = lines[1:]

    breaking_description: str | None = None
    footers: list[str] = []
    # Any body line starting with BREAKING CHANGE: / BREAKING-CHANGE: is a
    # breaking footer, wherever it appears in the body.
    for line in rest:
        footer = _BREAKING_FOOTER_RE.match(line.strip())
        if footer is not None:
            if breaking_description is None:
                breaking_description = footer.group("text").strip()
            footers.append(line.strip())

    body = "\n".join(rest).strip("\n")
    match = _HEADER_RE.match(header)
    if match is None:
        return ParsedCommit(
            raw=message,
            subject=header,
            breaking=breaking_description is not None,
            breaking_description=breaking_description,
            body=body,
            conventional=False,
            footers=tuple(footers),
        )

    scope = match.group("scope")
    if scope is not None:
        scope = scope.strip() or None
    bang = match.group("bang") is not None
    return ParsedCommit(
        raw=message,
        subject=match.group("subject").strip(),
        type=match.group("type"),
        scope=scope,
        breaking=bang or breaking_description is not None,
        breaking_description=breaking_description,
        body=body,
        conventional=True,
        footers=tuple(footers),
    )


def parse_commits(messages: Iterable[str]) -> list[ParsedCommit]:
    """Parse several commit messages, preserving order."""
    return [parse_commit(message) for message in messages]


def _group_of(commit: ParsedCommit) -> str:
    if commit.breaking:
        return _GROUP_BREAKING
    if commit.conventional and commit.type == "feat":
        return _GROUP_FEATURES
    if commit.conventional and commit.type == "fix":
        return _GROUP_FIXES
    return _GROUP_OTHER


def _parse_base(version: str) -> tuple[int, int, int]:
    if not isinstance(version, str):
        raise ValueError(f"invalid base version: {version!r}")
    match = _SEMVER_RE.match(version.strip())
    if match is None:
        raise ValueError(f"invalid base version: {version!r}")
    major, minor, patch = (int(part) for part in match.groups())
    return major, minor, patch


def bump_level(commits: Sequence[ParsedCommit], base_major: int = 1) -> str | None:
    """Return ``"major"``, ``"minor"``, ``"patch"`` or ``None`` for the commits.

    ``base_major`` selects the pre-1.0 rules when it is 0. ``None`` means no
    commit warrants a release.
    """
    groups = {_group_of(commit) for commit in commits}
    if _GROUP_BREAKING in groups:
        return "minor" if base_major == 0 else "major"
    if _GROUP_FEATURES in groups:
        return "patch" if base_major == 0 else "minor"
    if _GROUP_FIXES in groups:
        return "patch"
    return None


def next_version(base: str, commits: Iterable[object]) -> str:
    """Return the next version for ``base`` given commits.

    ``commits`` may contain :class:`ParsedCommit` objects or raw message
    strings. When no commit warrants a release, the base version is returned
    unchanged (without a leading ``v``).
    """
    major, minor, patch = _parse_base(base)
    parsed = [
        item if isinstance(item, ParsedCommit) else parse_commit(item)  # type: ignore[arg-type]
        for item in commits
    ]
    level = bump_level(parsed, base_major=major)
    if level == "major":
        return f"{major + 1}.0.0"
    if level == "minor":
        return f"{major}.{minor + 1}.0"
    if level == "patch":
        return f"{major}.{minor}.{patch + 1}"
    return f"{major}.{minor}.{patch}"


def _entry(commit: ParsedCommit) -> str:
    if commit.conventional and commit.scope:
        return f"- **{commit.scope}:** {commit.subject}"
    return f"- {commit.subject}"


def render_release_notes(
    version: str,
    commits: Iterable[ParsedCommit | str],
    date: str | None = None,
) -> str:
    """Render grouped Markdown release notes for ``version``.

    The heading is ``## [version]`` with `` - date`` appended when ``date`` is
    given. Sections appear in the order Breaking Changes, Features, Bug Fixes,
    Other Changes; empty sections are omitted.
    """
    parsed = [
        item if isinstance(item, ParsedCommit) else parse_commit(item)  # type: ignore[arg-type]
        for item in commits
    ]
    groups: dict[str, list[str]] = {name: [] for name in _GROUP_ORDER}
    for commit in parsed:
        groups[_group_of(commit)].append(_entry(commit))

    heading = f"## [{version.strip().lstrip('v')}]"
    if date:
        heading += f" - {date}"
    lines = [heading, ""]
    for name in _GROUP_ORDER:
        if not groups[name]:
            continue
        lines.append(f"### {_GROUP_TITLES[name]}")
        lines.append("")
        lines.extend(groups[name])
        lines.append("")
    return "\n".join(lines).rstrip("\n") + "\n"


def build_release(
    base: str,
    messages: Iterable[str],
    date: str | None = None,
) -> tuple[str, str]:
    """Return ``(next_version, markdown_release_notes)`` for ``messages``."""
    commits = parse_commits(messages)
    version = next_version(base, commits)
    return version, render_release_notes(version, commits, date=date)
