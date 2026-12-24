"""Conventional Commits parser and deterministic SemVer changelog builder.

``parse_commit`` turns a commit message into a :class:`Commit`.  ``next_version``
computes the next SemVer from a base version and commits (0.x rules: breaking
changes bump minor, everything else that releases bumps patch).  ``render_changelog``
produces grouped Markdown ordered breaking, features, fixes, other.  Standard
library only.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable, Optional, Tuple

__all__ = [
    "Commit",
    "parse_commit",
    "parse_version",
    "bump_kind",
    "next_version",
    "render_changelog",
]

_HEADER = re.compile(r"^(?P<type>[A-Za-z]+)(?:\((?P<scope>[^()\r\n]+)\))?(?P<bang>!)?:[ \t]+(?P<subject>\S.*)$")
_FOOTER = re.compile(r"^BREAKING[ -]CHANGE:[ \t]*(?P<text>.*)$")
_VERSION = re.compile(r"^v?(\d+)\.(\d+)\.(\d+)$")
_LEVELS = ("patch", "minor", "major")


@dataclass(frozen=True)
class Commit:
    type: Optional[str]
    scope: Optional[str]
    subject: str
    breaking: bool = False
    breaking_note: Optional[str] = None
    conventional: bool = True


def parse_commit(message: str) -> Commit:
    """Parse a commit message; non-conventional messages yield ``conventional=False``."""
    lines = message.replace("\r\n", "\n").strip().split("\n")
    header = lines[0].strip() if lines else ""
    note: Optional[str] = None
    for line in lines[1:]:
        m = _FOOTER.match(line.strip())
        if m:
            note = m.group("text").strip()
            break
    m = _HEADER.match(header)
    if not m:
        return Commit(None, None, header, note is not None, note or None, False)
    breaking = bool(m.group("bang")) or note is not None
    return Commit(
        m.group("type").lower(),
        m.group("scope").strip() if m.group("scope") else None,
        m.group("subject").strip(),
        breaking,
        note or None,
        True,
    )


def parse_version(version: str) -> Tuple[int, int, int]:
    m = _VERSION.match(version.strip())
    if not m:
        raise ValueError(f"invalid semantic version: {version!r}")
    return int(m.group(1)), int(m.group(2)), int(m.group(3))


def _as_commits(commits: Iterable) -> list:
    return [parse_commit(c) if isinstance(c, str) else c for c in commits]


def bump_kind(base: str, commits: Iterable) -> Optional[str]:
    """Return ``"major"``, ``"minor"``, ``"patch"`` or ``None`` (no release)."""
    major = parse_version(base)[0]
    kind: Optional[str] = None
    for c in _as_commits(commits):
        if c.breaking:
            level = "major" if major >= 1 else "minor"
        elif c.conventional and c.type == "feat":
            level = "minor" if major >= 1 else "patch"
        elif c.conventional and c.type == "fix":
            level = "patch"
        else:
            continue
        if kind is None or _LEVELS.index(level) > _LEVELS.index(kind):
            kind = level
    return kind


def next_version(base: str, commits: Iterable) -> str:
    major, minor, patch = parse_version(base)
    kind = bump_kind(base, commits)
    if kind == "major":
        return f"{major + 1}.0.0"
    if kind == "minor":
        return f"{major}.{minor + 1}.0"
    if kind == "patch":
        return f"{major}.{minor}.{patch + 1}"
    return f"{major}.{minor}.{patch}"


def _line(c: Commit) -> str:
    scope = f"**{c.scope}:** " if c.scope else ""
    return f"- {scope}{c.subject}"


def render_changelog(version: str, commits: Iterable, date: Optional[str] = None) -> str:
    items = _as_commits(commits)
    head = f"## {version}" + (f" ({date})" if date else "")
    breaking = [f"- {c.breaking_note}" if c.breaking_note else _line(c) for c in items if c.breaking]
    rest = [c for c in items if not c.breaking]
    feats = [_line(c) for c in rest if c.conventional and c.type == "feat"]
    fixes = [_line(c) for c in rest if c.conventional and c.type == "fix"]
    other = [_line(c) for c in rest if not (c.conventional and c.type in ("feat", "fix"))]
    out = [head]
    for title, lines in (
        ("Breaking Changes", breaking),
        ("Features", feats),
        ("Fixes", fixes),
        ("Other Changes", other),
    ):
        if lines:
            out += ["", f"### {title}", ""] + sorted(set(lines), key=lambda s: s.lower())
    return "\n".join(out) + "\n"
