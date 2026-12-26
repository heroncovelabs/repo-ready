"""Conventional Commits parser and deterministic SemVer release-notes builder.

``parse_commit`` splits a commit message into its `Conventional Commits
<https://www.conventionalcommits.org/>`_ parts: type, optional scope, the
breaking ``!`` marker, subject and a ``BREAKING CHANGE:`` (or
``BREAKING-CHANGE:``) footer.  Messages whose header does not follow the
convention are kept as non-conventional commits so they still appear in the
release notes.

``next_version`` derives the next ``MAJOR.MINOR.PATCH`` version from a base
version and a list of commit messages:

- a breaking change bumps MAJOR, ``feat`` bumps MINOR, ``fix``/``perf`` bump
  PATCH, anything else does not bump;
- before 1.0.0 every bump shifts down one level (breaking bumps MINOR,
  ``feat`` and ``fix``/``perf`` bump PATCH), since ``0.x`` releases make no
  compatibility promise.

``render_release_notes`` renders grouped Markdown in a fixed section order
(Breaking Changes, Features, Bug Fixes, Other Changes) with entries sorted by
scope and subject, so the output does not depend on commit order.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable

__all__ = [
    "ConventionalCommit",
    "build_release",
    "next_version",
    "parse_commit",
    "render_release_notes",
]

_HEADER_RE = re.compile(
    r"^(?P<type>[A-Za-z][A-Za-z0-9-]*)"
    r"(?:\((?P<scope>[^()\s][^()]*)\))?"
    r"(?P<bang>!)?: (?P<subject>\S.*)$"
)
_BREAKING_FOOTER_RE = re.compile(r"^BREAKING[ -]CHANGE: (?P<text>\S.*)$")
_FOOTER_TOKEN_RE = re.compile(r"^(?:BREAKING[ -]CHANGE|[A-Za-z][\w-]*)(?:: | #)")
_SEMVER_RE = re.compile(r"^(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)$")

_MAJOR, _MINOR, _PATCH, _NONE = 3, 2, 1, 0
_PATCH_TYPES = frozenset({"fix", "perf"})
_SECTIONS = ("Breaking Changes", "Features", "Bug Fixes", "Other Changes")


@dataclass(frozen=True)
class ConventionalCommit:
    """A parsed commit message; ``type`` is ``None`` for non-conventional ones."""

    type: str | None
    scope: str | None
    subject: str
    breaking: bool = False
    breaking_description: str | None = None

    @property
    def conventional(self) -> bool:
        return self.type is not None


def parse_commit(message: str) -> ConventionalCommit:
    """Parse a commit message into a :class:`ConventionalCommit`."""
    lines = message.strip().splitlines()
    header = lines[0].strip() if lines else ""
    match = _HEADER_RE.match(header)
    if match is None:
        return ConventionalCommit(type=None, scope=None, subject=header)

    breaking_description = _breaking_footer(lines[1:])
    scope = match.group("scope")
    return ConventionalCommit(
        type=match.group("type").lower(),
        scope=scope.strip() if scope else None,
        subject=match.group("subject").strip(),
        breaking=bool(match.group("bang")) or breaking_description is not None,
        breaking_description=breaking_description,
    )


def _breaking_footer(body_lines: list[str]) -> str | None:
    """Return the ``BREAKING CHANGE`` footer text, joining continuation lines."""
    for index, line in enumerate(body_lines):
        match = _BREAKING_FOOTER_RE.match(line.rstrip())
        if match is None:
            continue
        parts = [match.group("text")]
        for continuation in body_lines[index + 1 :]:
            continuation = continuation.strip()
            if not continuation or _FOOTER_TOKEN_RE.match(continuation):
                break
            parts.append(continuation)
        return " ".join(parts)
    return None


def _bump_level(commit: ConventionalCommit) -> int:
    if not commit.conventional:
        return _NONE
    if commit.breaking:
        return _MAJOR
    if commit.type == "feat":
        return _MINOR
    if commit.type in _PATCH_TYPES:
        return _PATCH
    return _NONE


def next_version(base_version: str, messages: Iterable[str]) -> str:
    """Return the next SemVer version after ``base_version`` for ``messages``.

    The base version is returned unchanged when no commit warrants a release.
    """
    match = _SEMVER_RE.match(base_version.strip())
    if match is None:
        raise ValueError(f"not a MAJOR.MINOR.PATCH version: {base_version!r}")
    major, minor, patch = (int(part) for part in match.groups())

    level = max((_bump_level(parse_commit(m)) for m in messages), default=_NONE)
    if major == 0 and level != _NONE:
        level = max(level - 1, _PATCH)

    if level == _MAJOR:
        return f"{major + 1}.0.0"
    if level == _MINOR:
        return f"{major}.{minor + 1}.0"
    if level == _PATCH:
        return f"{major}.{minor}.{patch + 1}"
    return f"{major}.{minor}.{patch}"


def _section(commit: ConventionalCommit) -> str:
    if commit.breaking:
        return "Breaking Changes"
    if commit.type == "feat":
        return "Features"
    if commit.type == "fix":
        return "Bug Fixes"
    return "Other Changes"


def _entry(commit: ConventionalCommit, section: str) -> str:
    if section == "Other Changes":
        if not commit.conventional:
            return f"- {commit.subject}"
        scope = f"({commit.scope})" if commit.scope else ""
        return f"- {commit.type}{scope}: {commit.subject}"
    scope = f"**{commit.scope}:** " if commit.scope else ""
    entry = f"- {scope}{commit.subject}"
    if commit.breaking_description:
        entry += f"\n  - {commit.breaking_description}"
    return entry


def _sort_key(commit: ConventionalCommit) -> tuple[str, str, str]:
    return (commit.scope or "", commit.type or "", commit.subject)


def render_release_notes(
    version: str, messages: Iterable[str], date: str | None = None
) -> str:
    """Render grouped Markdown release notes for ``version``."""
    grouped: dict[str, list[ConventionalCommit]] = {name: [] for name in _SECTIONS}
    for message in messages:
        commit = parse_commit(message)
        if commit.subject:
            grouped[_section(commit)].append(commit)

    heading = f"## {version}" + (f" ({date})" if date else "")
    blocks = [heading]
    for name in _SECTIONS:
        commits = sorted(grouped[name], key=_sort_key)
        if commits:
            entries = "\n".join(_entry(commit, name) for commit in commits)
            blocks.append(f"### {name}\n\n{entries}")
    if len(blocks) == 1:
        blocks.append("_No notable changes._")
    return "\n\n".join(blocks) + "\n"


def build_release(
    base_version: str, messages: Iterable[str], date: str | None = None
) -> tuple[str, str]:
    """Return ``(next_version, release_notes)`` for commits since ``base_version``."""
    messages = list(messages)
    version = next_version(base_version, messages)
    return version, render_release_notes(version, messages, date)
