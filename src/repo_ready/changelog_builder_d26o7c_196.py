"""Parse Conventional Commits and build deterministic Markdown releases."""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass
from enum import IntEnum
from html import escape
from typing import NamedTuple

__all__ = [
    "Changelog",
    "Commit",
    "build_changelog",
    "next_version",
    "parse_commit",
    "render_changelog",
]

_HEADER = re.compile(
    r"(?P<type>[A-Za-z][A-Za-z0-9-]*)"
    r"(?:\((?P<scope>[^()]+)\))?"
    r"(?P<breaking>!)?:[ \t]+(?P<subject>\S.*)"
)
_TRAILER = re.compile(
    r"(?P<token>BREAKING CHANGE|[A-Za-z0-9-]+)"
    r"(?::[ \t]+|[ \t]+(?=#))(?P<value>\S.*)"
)
_BREAKING_TOKENS = {"BREAKING CHANGE", "BREAKING-CHANGE"}
_NUMBER = r"0|[1-9][0-9]*"
_IDENTIFIER = r"[0-9A-Za-z-]+"
_SEMVER = re.compile(
    rf"({_NUMBER})\.({_NUMBER})\.({_NUMBER})"
    rf"(?:-({_IDENTIFIER}(?:\.{_IDENTIFIER})*))?"
    rf"(?:\+{_IDENTIFIER}(?:\.{_IDENTIFIER})*)?"
)
_MARKDOWN_SPECIAL = re.compile(r"([\\`*_{}\[\]~])")

@dataclass(frozen=True)
class Commit:
    """A parsed message; ``type=None`` denotes a non-conventional header."""

    type: str | None
    scope: str | None
    subject: str
    breaking: bool = False
    breaking_description: str | None = None

class Changelog(NamedTuple):
    """The selected version and its Markdown release notes."""

    version: str
    markdown: str

class _Bump(IntEnum):
    NONE = 0
    PATCH = 1
    MINOR = 2
    MAJOR = 3

def _breaking_footer(lines: list[str]) -> str | None:
    """Read breaking trailers from the final blank-line-delimited block."""
    start = len(lines) - 1
    while start > 0 and lines[start - 1].strip():
        start -= 1
    if start == 0 or not _TRAILER.fullmatch(lines[start]):
        return None

    descriptions: list[str] = []
    token = ""
    parts: list[str] = []
    for line in lines[start:]:
        match = _TRAILER.fullmatch(line)
        if match:
            if token in _BREAKING_TOKENS:
                descriptions.append("\n".join(parts))
            token = match["token"]
            parts = [match["value"].strip()]
        else:
            parts.append(line.strip())
    if token in _BREAKING_TOKENS:
        descriptions.append("\n".join(parts))
    return "\n\n".join(descriptions) if descriptions else None

def parse_commit(message: str) -> Commit | None:
    """Parse a full commit message, retaining non-conventional subjects.

    Blank messages return ``None``. Breaking trailers must start a footer
    entry, not merely appear as text inside the commit body.
    """
    lines = message.strip().splitlines()
    if not lines:
        return None

    header = lines[0].strip()
    match = _HEADER.fullmatch(header)
    if not match:
        return Commit(type=None, scope=None, subject=header)

    scope = match["scope"]
    if scope is not None:
        scope = scope.strip()
        if not scope:
            return Commit(type=None, scope=None, subject=header)

    description = _breaking_footer(lines)
    return Commit(
        type=match["type"].lower(),
        scope=scope,
        subject=match["subject"],
        breaking=bool(match["breaking"]) or description is not None,
        breaking_description=description,
    )

def _commits(messages: Iterable[str | Commit]) -> Iterable[Commit]:
    for message in messages:
        commit = message if isinstance(message, Commit) else parse_commit(message)
        if commit is not None:
            yield commit

def _bump_for(commit: Commit) -> _Bump:
    if commit.breaking:
        return _Bump.MAJOR
    if commit.type == "feat":
        return _Bump.MINOR
    if commit.type in {"fix", "perf"}:
        return _Bump.PATCH
    return _Bump.NONE

def _version_parts(version: str) -> tuple[int, int, int]:
    match = _SEMVER.fullmatch(version)
    if match is None:
        raise ValueError(f"Invalid SemVer version: {version!r}")

    major, minor, patch, prerelease = match.groups()
    if prerelease and any(
        part.isdigit() and len(part) > 1 and part.startswith("0")
        for part in prerelease.split(".")
    ):
        raise ValueError(f"Invalid SemVer version: {version!r}")
    return int(major), int(minor), int(patch)

def next_version(base_version: str, commits: Iterable[str | Commit]) -> str:
    """Return the version selected by the strongest commit in the release.

    Breaking changes bump major (minor for 0.x), features bump minor, and
    fixes and performance changes bump patch. Other changes do not bump.
    An actual bump resets lower components and drops prerelease/build
    suffixes; without a bump the exact base version is returned.
    """
    major, minor, patch = _version_parts(base_version)
    bump = max((_bump_for(commit) for commit in _commits(commits)), default=_Bump.NONE)
    if bump == _Bump.MAJOR and major:
        return f"{major + 1}.0.0"
    if bump >= _Bump.MINOR:
        return f"{major}.{minor + 1}.0"
    if bump == _Bump.PATCH:
        return f"{major}.{minor}.{patch + 1}"
    return base_version

def _markdown_text(value: str) -> str:
    single_line = " ".join(value.splitlines())
    escaped = _MARKDOWN_SPECIAL.sub(r"\\\1", single_line)
    return escape(escaped, quote=False)

def render_changelog(version: str, commits: Iterable[str | Commit]) -> str:
    """Render nonempty sections in release order, with sorted commit entries.

    Each commit appears once by category; breaking status takes precedence.
    Entries sort by scope and subject, case-insensitively with exact text
    as the tie-breaker. The result always ends with a newline.
    """
    sections = ("Breaking Changes", "Features", "Fixes", "Other Changes")
    groups: list[list[Commit]] = [[] for _ in sections]
    for commit in _commits(commits):
        if commit.breaking:
            index = 0
        elif commit.type == "feat":
            index = 1
        elif commit.type == "fix":
            index = 2
        else:
            index = 3
        groups[index].append(commit)

    lines = [f"## {_markdown_text(version)}"]
    for section, entries in zip(sections, groups):
        if not entries:
            continue
        lines.extend(("", f"### {section}", ""))
        for commit in sorted(
            entries,
            key=lambda item: (
                (item.scope or "").casefold(),
                item.subject.casefold(),
                item.scope or "",
                item.subject,
            ),
        ):
            scope = f"**{_markdown_text(commit.scope)}:** " if commit.scope else ""
            lines.append(f"- {scope}{_markdown_text(commit.subject)}")
    return "\n".join(lines) + "\n"

def build_changelog(base_version: str, commits: Iterable[str | Commit]) -> Changelog:
    """Select the next version and render release notes in one call."""
    parsed = tuple(_commits(commits))
    version = next_version(base_version, parsed)
    return Changelog(version, render_changelog(version, parsed))
