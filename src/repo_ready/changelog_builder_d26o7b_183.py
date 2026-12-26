"""Conventional Commits parser and deterministic SemVer changelog builder."""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass

_HEADER_RE = re.compile(
    r"^(?P<type>[A-Za-z][A-Za-z0-9_-]*)"
    r"(?:\((?P<scope>[^()\r\n]+)\))?"
    r"(?P<bang>!)?"
    r":[ \t]+(?P<subject>\S.*)$"
)
_FOOTER_RE = re.compile(r"^BREAKING[ -]CHANGE(?::[ \t]*|[ \t]+#)(?P<text>.*)$")
_SEMVER_RE = re.compile(r"^v?(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)$")

GROUP_TITLES = ("Breaking Changes", "Features", "Fixes", "Other Changes")


@dataclass(frozen=True)
class Commit:
    """A parsed commit. ``type`` is None for non-conventional messages."""

    type: str | None
    scope: str | None
    subject: str
    breaking: bool = False
    breaking_note: str | None = None

    @property
    def conventional(self) -> bool:
        return self.type is not None


def parse_commit(message: str) -> Commit:
    """Parse one commit message; non-conventional ones keep type None."""
    if not isinstance(message, str):
        raise TypeError("commit message must be a string")
    lines = message.strip().splitlines()
    header = lines[0].strip() if lines else ""
    note = None
    for line in lines[1:]:
        m = _FOOTER_RE.match(line.strip())
        if m:
            note = m.group("text").strip()
            break
    m = _HEADER_RE.match(header)
    if not m:
        return Commit(None, None, header, note is not None, note or None)
    breaking = bool(m.group("bang")) or note is not None
    return Commit(
        m.group("type").lower(),
        m.group("scope").strip() if m.group("scope") else None,
        m.group("subject").strip(),
        breaking,
        note or None,
    )


def parse_commits(messages: Iterable[str]) -> list[Commit]:
    return [parse_commit(m) for m in messages]


def _parse_version(version: str) -> tuple[int, int, int]:
    m = _SEMVER_RE.match(version.strip()) if isinstance(version, str) else None
    if not m:
        raise ValueError(f"invalid semantic version: {version!r}")
    return int(m.group(1)), int(m.group(2)), int(m.group(3))


def next_version(base: str, commits: Iterable[Commit | str]) -> str:
    """Next SemVer. Pre-1.0: breaking bumps minor, features bump patch."""
    major, minor, patch = _parse_version(base)
    parsed = [c if isinstance(c, Commit) else parse_commit(c) for c in commits]
    if any(c.breaking for c in parsed):
        level = "major"
    elif any(c.type == "feat" for c in parsed):
        level = "minor"
    elif any(c.type == "fix" for c in parsed):
        level = "patch"
    else:
        return f"{major}.{minor}.{patch}"
    if major == 0:
        level = {"major": "minor", "minor": "patch", "patch": "patch"}[level]
    if level == "major":
        return f"{major + 1}.0.0"
    if level == "minor":
        return f"{major}.{minor + 1}.0"
    return f"{major}.{minor}.{patch + 1}"


def _line(c: Commit, text: str) -> str:
    scope = f"**{c.scope}:** " if c.scope else ""
    return f"- {scope}{text}"


def render_changelog(version: str, commits: Iterable[Commit | str]) -> str:
    """Render Markdown notes grouped by breaking, features, fixes, other."""
    parsed = [c if isinstance(c, Commit) else parse_commit(c) for c in commits]
    groups: dict[str, list[str]] = {t: [] for t in GROUP_TITLES}
    for c in parsed:
        if c.breaking:
            groups[GROUP_TITLES[0]].append(_line(c, c.breaking_note or c.subject))
        if c.type == "feat":
            groups[GROUP_TITLES[1]].append(_line(c, c.subject))
        elif c.type == "fix":
            groups[GROUP_TITLES[2]].append(_line(c, c.subject))
        else:
            groups[GROUP_TITLES[3]].append(_line(c, c.subject))
    out = [f"## {version}"]
    for title in GROUP_TITLES:
        items = sorted(set(groups[title]))
        if items:
            out += ["", f"### {title}", *items]
    return "\n".join(out) + "\n"
