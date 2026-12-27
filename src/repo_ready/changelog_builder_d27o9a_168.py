"""Build release notes from full Conventional Commit messages.

Breaking changes bump the major version, or the minor version before 1.0.
Features bump the minor version, fixes bump the patch version, and other
changes do not trigger a release. The highest applicable bump wins.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from typing import NamedTuple

__all__ = [
    "Commit",
    "Changelog",
    "parse_commit",
    "next_version",
    "render_changelog",
    "build_changelog",
]

_HEADER = re.compile(
    r"(?P<type>[A-Za-z][A-Za-z0-9-]*)"
    r"(?:\((?P<scope>[^()]+)\))?"
    r"(?P<bang>!)?:[ \t]+(?P<subject>\S.*)"
)
_TRAILER = re.compile(
    r"(?P<token>BREAKING CHANGE|[A-Za-z0-9-]+)"
    r"(?P<separator>:[ \t]+|[ \t]+(?=#))(?P<value>.*)"
)
_BREAKING_TOKENS = {"BREAKING CHANGE", "BREAKING-CHANGE"}
_CORE_NUMBER = r"0|[1-9][0-9]*"
_IDENTIFIER = r"[0-9A-Za-z-]+"
_VERSION = re.compile(
    rf"({_CORE_NUMBER})\.({_CORE_NUMBER})\.({_CORE_NUMBER})"
    rf"(?:-(?P<prerelease>{_IDENTIFIER}(?:\.{_IDENTIFIER})*))?"
    rf"(?:\+{_IDENTIFIER}(?:\.{_IDENTIFIER})*)?"
)
_SECTIONS = ("Breaking Changes", "Features", "Fixes", "Other Changes")
_MARKDOWN_SPECIAL = re.compile(r"([\\`*_{}\[\]#!|~])")

@dataclass(frozen=True)
class Commit:
    """A parsed commit, with ``type=None`` for plain subjects in release notes."""

    type: str | None
    scope: str | None
    subject: str
    breaking: bool = False

class Changelog(NamedTuple):
    """The computed version and its Markdown release notes."""

    version: str
    markdown: str

def _has_breaking_footer(lines: list[str]) -> bool:
    # The trailer block starts after a blank line. Once it starts, a
    # non-trailer line can continue the preceding trailer's value.
    in_footer = False
    in_breaking_value = False
    for index in range(1, len(lines)):
        line = lines[index]
        trailer = _TRAILER.fullmatch(line)
        if not in_footer:
            if trailer is None or lines[index - 1].strip():
                continue
            in_footer = True

        if trailer is not None:
            in_breaking_value = (
                trailer["token"] in _BREAKING_TOKENS
                and trailer["separator"].startswith(":")
            )
            if in_breaking_value and trailer["value"].strip():
                return True
        elif in_breaking_value and line.strip():
            return True
    return False

def parse_commit(message: str) -> Commit | None:
    """Parse a full commit message, or return None for a non-conventional header."""
    lines = message.splitlines()
    if not lines:
        return None
    header = _HEADER.fullmatch(lines[0].rstrip())
    if header is None:
        return None
    scope = header["scope"]
    if scope is not None:
        scope = scope.strip()
        if not scope:
            return None

    return Commit(
        type=header["type"].lower(),
        scope=scope,
        subject=header["subject"],
        breaking=bool(header["bang"]) or _has_breaking_footer(lines),
    )

def _entries(messages: Iterable[str | Commit]) -> Iterator[Commit]:
    for message in messages:
        if isinstance(message, Commit):
            yield message
            continue
        parsed = parse_commit(message)
        if parsed is not None:
            yield parsed
        else:
            subject = next(
                (line.strip() for line in message.splitlines() if line.strip()),
                "",
            )
            if subject:
                yield Commit(type=None, scope=None, subject=subject)

def _version_core(version: str) -> tuple[int, int, int]:
    match = _VERSION.fullmatch(version)
    if match is None:
        raise ValueError(f"Invalid SemVer version: {version!r}")
    prerelease = match["prerelease"]
    if prerelease and any(
        part.isdigit() and len(part) > 1 and part.startswith("0")
        for part in prerelease.split(".")
    ):
        raise ValueError(f"Invalid SemVer version: {version!r}")
    return int(match[1]), int(match[2]), int(match[3])

def _group(commit: Commit) -> int:
    if commit.breaking:
        return 0
    if commit.type == "feat":
        return 1
    if commit.type == "fix":
        return 2
    return 3

def next_version(base_version: str, commits: Iterable[str | Commit]) -> str:
    """Return the next version, or the unchanged base if no commit warrants a bump.

    A bump increments the stable numeric core and drops any prerelease and
    build metadata. This function does not promote a prerelease to the same core.
    """
    major, minor, patch = _version_core(base_version)
    group = min((_group(commit) for commit in _entries(commits)), default=3)
    if group == 0 and major != 0:
        return f"{major + 1}.0.0"
    if group in (0, 1):
        return f"{major}.{minor + 1}.0"
    if group == 2:
        return f"{major}.{minor}.{patch + 1}"
    return base_version

def _inline_text(text: str) -> str:
    text = " ".join(line.strip() for line in text.splitlines() if line.strip())
    text = _MARKDOWN_SPECIAL.sub(r"\\\1", text)
    text = text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    # A subject at the start of a bullet must not open a nested list.
    return re.sub(r"^(?:[-+](?=\s)|[0-9]{1,9}[.)](?=\s))", _escape_list, text)

def _escape_list(match: re.Match[str]) -> str:
    marker = match[0]
    return marker[:-1] + "\\" + marker[-1]

def render_changelog(version: str, commits: Iterable[str | Commit]) -> str:
    """Render nonempty sections in priority order, preserving order within each."""
    _version_core(version)
    groups: list[list[str]] = [[] for _ in _SECTIONS]
    for commit in _entries(commits):
        subject = _inline_text(commit.subject)
        scope = _inline_text(commit.scope) if commit.scope else ""
        bullet = f"- **{scope}:** {subject}" if scope else f"- {subject}"
        groups[_group(commit)].append(bullet)

    blocks = [f"## {version}"]
    for title, bullets in zip(_SECTIONS, groups):
        if bullets:
            blocks.append("\n".join([f"### {title}", "", *bullets]))
    return "\n\n".join(blocks) + "\n"

def build_changelog(base_version: str, commits: Iterable[str | Commit]) -> Changelog:
    """Compute a version and render its notes, accepting single-pass iterables."""
    entries = list(_entries(commits))
    version = next_version(base_version, entries)
    return Changelog(version, render_changelog(version, entries))
