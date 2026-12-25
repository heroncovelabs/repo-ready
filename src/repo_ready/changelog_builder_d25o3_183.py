"""Conventional Commits parser and deterministic SemVer changelog builder.

``parse_commit`` turns a commit message into a :class:`Commit`.  Messages that
do not follow the convention are kept with ``type=None``.  ``next_version``
computes the next SemVer from a base version and commits (0.x versions never
bump major automatically: breaking changes bump minor, features/fixes bump
patch).  ``render_changelog`` produces grouped Markdown in a stable order.
Only the standard library is used.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable, Optional

__all__ = [
    "Commit",
    "build_release",
    "bump_version",
    "next_version",
    "parse_commit",
    "render_changelog",
]

_HEADER = re.compile(
    r"^(?P<type>[A-Za-z]+)(?:\((?P<scope>[^()\r\n]*)\))?(?P<bang>!)?:[ \t]+(?P<subject>\S.*)$"
)
_FOOTER_BREAKING = re.compile(r"^BREAKING[ -]CHANGE:[ \t]*(?P<text>.*)$")
_SEMVER = re.compile(r"^v?(\d+)\.(\d+)\.(\d+)$")


@dataclass(frozen=True)
class Commit:
    type: Optional[str]
    scope: Optional[str]
    subject: str
    breaking: bool = False
    breaking_notes: tuple = ()
    body: str = ""


def parse_commit(message: str) -> Commit:
    """Parse a commit message; non-conventional ones get ``type=None``."""
    lines = message.replace("\r\n", "\n").strip().split("\n")
    header = lines[0].strip()
    rest = lines[1:]

    notes = []
    body_lines = []
    current = None
    for line in rest:
        m = _FOOTER_BREAKING.match(line)
        if m:
            current = [m.group("text").strip()]
            notes.append(current)
        elif current is not None and line.strip():
            current.append(line.strip())
        else:
            if not line.strip():
                current = None
            body_lines.append(line)
    note_texts = tuple(" ".join(p for p in n if p) for n in notes)
    body = "\n".join(body_lines).strip()

    m = _HEADER.match(header)
    if not m:
        return Commit(None, None, header, bool(notes), note_texts, body)
    scope = m.group("scope")
    scope = scope.strip() if scope is not None and scope.strip() else None
    return Commit(
        m.group("type").lower(),
        scope,
        m.group("subject").strip(),
        bool(m.group("bang")) or bool(notes),
        note_texts,
        body,
    )


def _parse_version(version: str) -> tuple:
    m = _SEMVER.match(version.strip())
    if not m:
        raise ValueError(f"invalid SemVer version: {version!r}")
    return tuple(int(x) for x in m.groups())


def _level(commits: Iterable[Commit]) -> str:
    level = "none"
    for c in commits:
        if c.breaking:
            return "breaking"
        if c.type == "feat":
            level = "feature"
        elif c.type == "fix" and level == "none":
            level = "fix"
    return level


def bump_version(version: str, level: str) -> str:
    """Bump ``version``; ``level`` is major, minor or patch."""
    major, minor, patch = _parse_version(version)
    if level == "major":
        return f"{major + 1}.0.0"
    if level == "minor":
        return f"{major}.{minor + 1}.0"
    if level == "patch":
        return f"{major}.{minor}.{patch + 1}"
    raise ValueError(f"invalid bump level: {level!r}")


def next_version(base: str, commits: Iterable[Commit]) -> str:
    """Next version; returns ``base`` (normalized) if nothing is releasable."""
    major, minor, patch = _parse_version(base)
    normalized = f"{major}.{minor}.{patch}"
    level = _level(list(commits))
    if level == "none":
        return normalized
    if major == 0:
        return bump_version(normalized, "minor" if level == "breaking" else "patch")
    levels = dict(breaking="major", feature="minor", fix="patch")
    return bump_version(normalized, levels[level])


def _item(c: Commit) -> str:
    return f"- **{c.scope}:** {c.subject}" if c.scope else f"- {c.subject}"


def _sorted(commits: Iterable[Commit]) -> list:
    return sorted(commits, key=lambda c: ((c.scope or ""), c.subject, c.type or ""))


def render_changelog(version: str, commits: Iterable[Commit], date: Optional[str] = None) -> str:
    """Render Markdown notes: breaking, features, fixes, then other changes."""
    commits = list(commits)
    heading = f"## {version}" + (f" ({date})" if date else "")
    breaking = []
    for c in _sorted(x for x in commits if x.breaking):
        for note in c.breaking_notes or (c.subject,):
            breaking.append(f"- **{c.scope}:** {note}" if c.scope else f"- {note}")
    sections = [
        ("Breaking Changes", breaking),
        ("Features", [_item(c) for c in _sorted(x for x in commits if x.type == "feat")]),
        ("Bug Fixes", [_item(c) for c in _sorted(x for x in commits if x.type == "fix")]),
        (
            "Other Changes",
            [_item(c) for c in _sorted(x for x in commits if x.type not in ("feat", "fix"))],
        ),
    ]
    out = [heading]
    for title, items in sections:
        if items:
            out.append("")
            out.append(f"### {title}")
            out.append("")
            out.extend(items)
    return "\n".join(out) + "\n"


def build_release(base: str, messages: Iterable[str], date: Optional[str] = None) -> tuple:
    """Parse messages and return ``(next_version, markdown)``."""
    commits = [parse_commit(m) for m in messages]
    version = next_version(base, commits)
    return version, render_changelog(version, commits, date)
