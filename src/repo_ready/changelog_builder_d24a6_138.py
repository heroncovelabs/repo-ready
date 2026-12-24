"""Conventional Commits parser and deterministic SemVer changelog builder."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable, Optional

_HEADER_RE = re.compile(
    r"^(?P<type>[A-Za-z]+)(?:\((?P<scope>[^()\r\n]*)\))?(?P<bang>!)?:[ \t]+(?P<subject>\S.*)$"
)
_BREAKING_FOOTER_RE = re.compile(r"^BREAKING[ -]CHANGE:[ \t]*(?P<text>.*)$")
_SEMVER_RE = re.compile(r"^v?(\d+)\.(\d+)\.(\d+)$")


@dataclass(frozen=True)
class Commit:
    """A parsed commit message."""

    type: Optional[str]
    scope: Optional[str]
    subject: str
    breaking: bool = False
    breaking_notes: tuple = ()
    conventional: bool = True


def parse_commit(message: str) -> Commit:
    """Parse a commit message; non-conventional messages yield ``conventional=False``."""
    lines = message.replace("\r\n", "\n").strip().split("\n")
    header = lines[0].strip()
    match = _HEADER_RE.match(header)
    notes = []
    for line in lines[1:]:
        m = _BREAKING_FOOTER_RE.match(line.strip())
        if m:
            notes.append(m.group("text").strip())
    notes_t = tuple(n for n in notes if n)
    if not match:
        return Commit(None, None, header, bool(notes), notes_t, False)
    scope = match.group("scope")
    scope = scope.strip() if scope is not None else None
    breaking = bool(match.group("bang")) or bool(notes)
    return Commit(
        match.group("type").lower(),
        scope or None,
        match.group("subject").strip(),
        breaking,
        notes_t,
        True,
    )


def parse_version(version: str) -> tuple:
    m = _SEMVER_RE.match(version.strip())
    if not m:
        raise ValueError(f"invalid semantic version: {version!r}")
    return tuple(int(g) for g in m.groups())


def _parsed(commits: Iterable) -> list:
    return [c if isinstance(c, Commit) else parse_commit(c) for c in commits]


def bump_level(commits: Iterable) -> Optional[str]:
    """Return 'major', 'minor', 'patch' or None (raw, ignoring 0.x rules)."""
    level = None
    for c in _parsed(commits):
        if c.breaking:
            return "major"
        if not c.conventional:
            continue
        if c.type == "feat":
            level = "minor"
        elif c.type == "fix" and level is None:
            level = "patch"
    return level


def next_version(base: str, commits: Iterable) -> str:
    """Compute the next version; in 0.x breaking bumps minor, anything else bumps patch."""
    major, minor, patch = parse_version(base)
    level = bump_level(commits)
    if level is None:
        return f"{major}.{minor}.{patch}"
    if major == 0:
        if level == "major":
            return f"0.{minor + 1}.0"
        return f"0.{minor}.{patch + 1}"
    if level == "major":
        return f"{major + 1}.0.0"
    if level == "minor":
        return f"{major}.{minor + 1}.0"
    return f"{major}.{minor}.{patch + 1}"


def _entry(c: Commit, text: Optional[str] = None) -> str:
    prefix = f"**{c.scope}:** " if c.scope else ""
    return f"- {prefix}{text if text is not None else c.subject}"


def render_changelog(version: str, commits: Iterable, date: Optional[str] = None) -> str:
    """Render deterministic Markdown notes grouped by category."""
    breaking, feats, fixes, other = [], [], [], []
    for c in _parsed(commits):
        if c.breaking:
            if c.breaking_notes:
                breaking.extend(_entry(c, n) for n in c.breaking_notes)
            else:
                breaking.append(_entry(c))
        if not c.conventional:
            if c.subject:
                other.append(f"- {c.subject}")
        elif c.type == "feat":
            feats.append(_entry(c))
        elif c.type == "fix":
            fixes.append(_entry(c))
        else:
            other.append(_entry(c))
    heading = f"## {version}" + (f" - {date}" if date else "")
    out = [heading]
    for title, items in (
        ("Breaking Changes", breaking),
        ("Features", feats),
        ("Bug Fixes", fixes),
        ("Other Changes", other),
    ):
        if items:
            out += ["", f"### {title}", ""] + sorted(set(items))
    return "\n".join(out) + "\n"


def build_release(base: str, commits: Iterable, date: Optional[str] = None) -> tuple:
    """Return ``(next_version, markdown_notes)``."""
    commits = _parsed(commits)
    version = next_version(base, commits)
    return version, render_changelog(version, commits, date)
