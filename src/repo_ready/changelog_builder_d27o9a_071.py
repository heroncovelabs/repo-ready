"""Conventional Commits parser and deterministic SemVer release builder.

- :func:`parse_commit` splits a commit message into type, scope, breaking
  flag and subject.  Messages that do not follow the Conventional Commits
  shape are returned with ``type`` set to ``None``.
- :func:`next_version` computes the next SemVer version from a base version
  and a commit list.  While the major version is ``0`` the usual bumps are
  demoted one level: a breaking change bumps the minor version and a feature
  bumps the patch version.  Only breaking changes, ``feat`` and ``fix``/``perf``
  commits release; other commits leave the version unchanged.
- :func:`render_release_notes` renders grouped Markdown in the order breaking
  changes, features, fixes and other changes.  Entries inside each group are
  sorted so the output does not depend on the order of the input.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable, Union

__all__ = [
    "ConventionalCommit",
    "parse_commit",
    "parse_version",
    "next_version",
    "render_release_notes",
    "build_release",
]

_HEADER_RE = re.compile(
    r"^(?P<type>[A-Za-z]+)"
    r"(?:\((?P<scope>[^()\r\n]+)\))?"
    r"(?P<bang>!)?"
    r":[ \t]+(?P<subject>\S.*?)[ \t]*$"
)
_BREAKING_FOOTER_RE = re.compile(r"^BREAKING[ -]CHANGE:[ \t]?(?P<text>.*)$")
_VERSION_RE = re.compile(r"^v?(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)$")

_SECTIONS = (
    ("breaking", "Breaking changes"),
    ("feat", "Features"),
    ("fix", "Fixes"),
    ("other", "Other changes"),
)


@dataclass(frozen=True)
class ConventionalCommit:
    """A parsed commit message.

    ``type`` is ``None`` for a non-conventional message, in which case
    ``subject`` holds the first line of the message.  ``type`` and ``scope``
    are stored in lower case / as written, respectively.
    """

    type: str | None
    scope: str | None
    subject: str
    breaking: bool
    breaking_description: str | None
    body: str

    @property
    def is_conventional(self) -> bool:
        return self.type is not None


def parse_commit(message: str) -> ConventionalCommit:
    """Parse one commit message.

    Raises ``TypeError`` for non-string input and ``ValueError`` for a blank
    message.  A message whose first line does not match
    ``type(scope)!: subject`` is returned as a non-conventional commit.
    """
    if not isinstance(message, str):
        raise TypeError("commit message must be a string")
    lines = message.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    header = lines[0].strip()
    if not header:
        raise ValueError("commit message is empty")
    rest = lines[1:]
    body = "\n".join(rest).strip("\n")

    breaking_description = None
    for line in rest:
        match = _BREAKING_FOOTER_RE.match(line.strip())
        if match:
            breaking_description = match.group("text").strip()
            break
    # A "BREAKING CHANGE:" footer marks the commit breaking; the description
    # may be empty.
    footer_breaking = breaking_description is not None

    match = _HEADER_RE.match(header)
    if match is None:
        return ConventionalCommit(
            type=None,
            scope=None,
            subject=header,
            breaking=footer_breaking,
            breaking_description=breaking_description,
            body=body,
        )
    return ConventionalCommit(
        type=match.group("type").lower(),
        scope=match.group("scope"),
        subject=match.group("subject"),
        breaking=bool(match.group("bang")) or footer_breaking,
        breaking_description=breaking_description,
        body=body,
    )


def parse_version(version: str) -> tuple[int, int, int]:
    """Parse ``MAJOR.MINOR.PATCH`` (optionally prefixed with ``v``).

    Raises ``ValueError`` for anything else.
    """
    if not isinstance(version, str):
        raise TypeError("version must be a string")
    match = _VERSION_RE.match(version.strip())
    if match is None:
        raise ValueError(f"invalid semantic version: {version!r}")
    major, minor, patch = (int(part) for part in match.groups())
    return major, minor, patch


_Commit = Union[str, ConventionalCommit]


def _as_commit(commit: _Commit) -> ConventionalCommit:
    if isinstance(commit, ConventionalCommit):
        return commit
    return parse_commit(commit)


def _bump_level(commit: ConventionalCommit) -> str | None:
    if commit.breaking:
        return "major"
    if commit.type == "feat":
        return "minor"
    if commit.type in ("fix", "perf"):
        return "patch"
    return None


def next_version(base_version: str, commits: Iterable[_Commit]) -> str:
    """Return the next version for ``base_version`` given ``commits``.

    ``commits`` may contain raw messages or :class:`ConventionalCommit`
    objects.  The highest bump wins.  When the base major version is ``0``,
    a major bump becomes a minor bump and a minor bump becomes a patch bump.
    If nothing releases, the base version is returned normalized.
    """
    major, minor, patch = parse_version(base_version)
    bumps = {_bump_level(_as_commit(commit)) for commit in commits}
    highest = next((level for level in ("major", "minor", "patch") if level in bumps), None)
    if highest is not None and major == 0:
        # Pre-1.0: every bump is demoted one level (breaking -> minor, feat -> patch).
        highest = {"major": "minor", "minor": "patch"}.get(highest, highest)

    if highest == "major":
        return f"{major + 1}.0.0"
    if highest == "minor":
        return f"{major}.{minor + 1}.0"
    if highest == "patch":
        return f"{major}.{minor}.{patch + 1}"
    return f"{major}.{minor}.{patch}"


def _entry(commit: ConventionalCommit) -> str:
    if commit.scope:
        return f"- **{commit.scope}:** {commit.subject}"
    return f"- {commit.subject}"


def _section_of(commit: ConventionalCommit) -> str:
    if commit.breaking:
        return "breaking"
    if commit.type == "feat":
        return "feat"
    if commit.type == "fix":
        return "fix"
    return "other"


def render_release_notes(version: str, commits: Iterable[_Commit]) -> str:
    """Render Markdown release notes for ``version``.

    Sections with no entries are omitted.  Breaking changes appear once, in
    the breaking section.  The output ends with a single newline.
    """
    parse_version(version)
    groups: dict[str, list[ConventionalCommit]] = {key: [] for key, _ in _SECTIONS}
    for commit in commits:
        parsed = _as_commit(commit)
        groups[_section_of(parsed)].append(parsed)

    lines = [f"## {version.strip()}", ""]
    if not any(groups.values()):
        lines += ["No notable changes.", ""]
    for key, title in _SECTIONS:
        items = groups[key]
        if not items:
            continue
        items.sort(key=lambda c: ((c.scope or "").lower(), c.subject, c.body))
        lines.append(f"### {title}")
        lines.append("")
        lines.extend(_entry(item) for item in items)
        lines.append("")
    return "\n".join(lines).rstrip("\n") + "\n"


def build_release(base_version: str, commits: Iterable[_Commit]) -> tuple[str, str]:
    """Return ``(next_version, release_notes)`` for ``commits``."""
    items = [_as_commit(commit) for commit in commits]
    version = next_version(base_version, items)
    return version, render_release_notes(version, items)
