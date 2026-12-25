"""Conventional Commits parser and deterministic SemVer release-notes builder.

``parse_commit`` understands the `Conventional Commits 1.0.0
<https://www.conventionalcommits.org/>`_ header ``type(scope)!: subject``
plus ``BREAKING CHANGE:`` / ``BREAKING-CHANGE:`` footers.  Messages that do
not follow the convention parse to ``None``.

``next_version`` bumps a ``MAJOR.MINOR.PATCH`` base version from a list of
commit messages:

- a breaking change bumps MAJOR, ``feat`` bumps MINOR, ``fix``/``perf`` bump
  PATCH, and anything else leaves the version unchanged;
- before 1.0.0 (``0.y.z``) a breaking change bumps MINOR instead of MAJOR, so
  a project only reaches 1.0.0 deliberately.

``render_release_notes`` groups commits into Markdown sections ordered
Breaking Changes, Features, Bug Fixes, Other Changes.  Each commit appears in
exactly one section, entries keep their input order, and empty sections are
omitted, so the same input always yields the same text.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass

__all__ = [
    "ConventionalCommit",
    "build_release",
    "next_version",
    "parse_commit",
    "render_release_notes",
]

_HEADER_RE = re.compile(
    r"^(?P<type>[A-Za-z][A-Za-z0-9-]*)"
    r"(?:\((?P<scope>[^()\r\n]*)\))?"
    r"(?P<bang>!)?: (?P<subject>\S.*)$"
)
_BREAKING_FOOTER_RE = re.compile(r"^BREAKING[ -]CHANGE: ?(?P<description>.*)$")
_FOOTER_TOKEN_RE = re.compile(r"^(?:[A-Za-z][A-Za-z0-9-]*: |[A-Za-z][A-Za-z0-9-]* #)")
_VERSION_RE = re.compile(r"^v?(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)$")

_FEATURE_TYPES = frozenset({"feat"})
_FIX_TYPES = frozenset({"fix", "perf"})

_SECTIONS = ("Breaking Changes", "Features", "Bug Fixes", "Other Changes")


@dataclass(frozen=True)
class ConventionalCommit:
    """A parsed Conventional Commit message."""

    type: str
    scope: str | None
    subject: str
    breaking: bool
    breaking_description: str | None = None


def parse_commit(message: str) -> ConventionalCommit | None:
    """Parse ``message``; return ``None`` if it is not a Conventional Commit."""
    lines = message.strip().splitlines()
    if not lines:
        return None
    match = _HEADER_RE.match(lines[0].strip())
    if match is None:
        return None
    scope = (match.group("scope") or "").strip() or None
    description = _breaking_footer(lines[1:])
    return ConventionalCommit(
        type=match.group("type").lower(),
        scope=scope,
        subject=match.group("subject").strip(),
        breaking=bool(match.group("bang")) or description is not None,
        breaking_description=description or None,
    )


def _breaking_footer(body_lines: list[str]) -> str | None:
    """Return the ``BREAKING CHANGE`` footer text, or ``None`` if absent.

    The description continues over following lines until a blank line or
    another footer token.  An empty string means the footer has no text.
    """
    for index, line in enumerate(body_lines):
        match = _BREAKING_FOOTER_RE.match(line)
        if match is None:
            continue
        parts = [match.group("description").strip()]
        for continuation in body_lines[index + 1 :]:
            if not continuation.strip() or _FOOTER_TOKEN_RE.match(continuation):
                break
            parts.append(continuation.strip())
        return " ".join(part for part in parts if part)
    return None


def _parse_version(version: str) -> tuple[int, int, int]:
    match = _VERSION_RE.match(version.strip())
    if match is None:
        raise ValueError(f"not a MAJOR.MINOR.PATCH version: {version!r}")
    major, minor, patch = (int(group) for group in match.groups())
    return major, minor, patch


def next_version(base_version: str, messages: Iterable[str]) -> str:
    """Return the version following ``base_version`` for ``messages``."""
    major, minor, patch = _parse_version(base_version)
    commits = [commit for commit in map(parse_commit, messages) if commit]
    breaking = any(commit.breaking for commit in commits)
    feature = any(commit.type in _FEATURE_TYPES for commit in commits)
    fix = any(commit.type in _FIX_TYPES for commit in commits)

    if breaking and major > 0:
        return f"{major + 1}.0.0"
    if breaking or feature:
        return f"{major}.{minor + 1}.0"
    if fix:
        return f"{major}.{minor}.{patch + 1}"
    return f"{major}.{minor}.{patch}"


def _entry(commit: ConventionalCommit, text: str) -> str:
    if commit.scope:
        return f"- **{commit.scope}:** {text}"
    return f"- {text}"


def _section_for(commit: ConventionalCommit) -> str:
    if commit.breaking:
        return "Breaking Changes"
    if commit.type in _FEATURE_TYPES:
        return "Features"
    if commit.type in _FIX_TYPES:
        return "Bug Fixes"
    return "Other Changes"


def render_release_notes(version: str, messages: Iterable[str]) -> str:
    """Render grouped Markdown release notes for ``version``."""
    sections: dict[str, list[str]] = {title: [] for title in _SECTIONS}
    for message in messages:
        commit = parse_commit(message)
        if commit is None:
            # Non-conventional commits are listed verbatim by their first line.
            message_lines = message.strip().splitlines()
            if message_lines:
                sections["Other Changes"].append(f"- {message_lines[0].strip()}")
            continue
        section = _section_for(commit)
        if section == "Breaking Changes":
            entry = _entry(commit, commit.breaking_description or commit.subject)
        elif section == "Other Changes":
            scope = f"({commit.scope})" if commit.scope else ""
            entry = f"- {commit.type}{scope}: {commit.subject}"
        else:
            entry = _entry(commit, commit.subject)
        sections[section].append(entry)

    lines = [f"## {version}"]
    for title in _SECTIONS:
        if sections[title]:
            lines.extend(["", f"### {title}", "", *sections[title]])
    if len(lines) == 1:
        lines.extend(["", "_No changes._"])
    return "\n".join(lines) + "\n"


def build_release(base_version: str, messages: Iterable[str]) -> tuple[str, str]:
    """Return ``(next_version, release_notes)`` for ``messages``."""
    commits = list(messages)
    version = next_version(base_version, commits)
    return version, render_release_notes(version, commits)
