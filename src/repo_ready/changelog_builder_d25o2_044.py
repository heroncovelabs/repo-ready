"""Conventional Commits parser and deterministic SemVer changelog builder.

Pure standard library. 0.x rules: breaking changes bump minor, everything
else that releases (feat, fix, other) bumps patch. From 1.0.0: breaking ->
major, feat -> minor, anything else -> patch.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable

__all__ = [
    "Commit",
    "parse_commit",
    "next_version",
    "render_release_notes",
    "bump_kind",
]

_HEADER_RE = re.compile(
    r"^(?P<type>[A-Za-z]+)(?:\((?P<scope>[^()\r\n]+)\))?(?P<bang>!)?: (?P<subject>\S.*)$"
)
_FOOTER_RE = re.compile(r"^(BREAKING[ -]CHANGE)(?::[ ]|[ ]#)(?P<text>\S.*)$")
_VERSION_RE = re.compile(r"^v?(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)$")


@dataclass(frozen=True)
class Commit:
    type: str | None
    scope: str | None
    subject: str
    breaking: bool
    breaking_notes: tuple[str, ...]
    conventional: bool


def parse_commit(message: str) -> Commit:
    """Parse a commit message; non-conventional messages get ``conventional=False``."""
    if not isinstance(message, str):
        raise TypeError("commit message must be a string")
    lines = message.replace("\r\n", "\n").strip().split("\n")
    header = lines[0].strip() if lines else ""
    notes = tuple(
        m.group("text").strip()
        for m in (_FOOTER_RE.match(ln) for ln in lines[1:])
        if m
    )
    match = _HEADER_RE.match(header)
    if match is None:
        return Commit(None, None, header, bool(notes), notes, False)
    breaking = bool(match.group("bang")) or bool(notes)
    return Commit(
        match.group("type").lower(),
        match.group("scope"),
        match.group("subject").strip(),
        breaking,
        notes,
        True,
    )


def _parse_version(version: str) -> tuple[int, int, int]:
    if not isinstance(version, str):
        raise ValueError("version must be a string")
    m = _VERSION_RE.match(version.strip())
    if m is None:
        raise ValueError(f"invalid version: {version!r}")
    return int(m.group(1)), int(m.group(2)), int(m.group(3))


def _commits(messages: Iterable[str]) -> list[Commit]:
    return [parse_commit(m) for m in messages]


def bump_kind(base: str, messages: Iterable[str]) -> str | None:
    """Return 'major', 'minor', 'patch' or None when there are no commits."""
    major, _, _ = _parse_version(base)
    commits = _commits(messages)
    if not commits:
        return None
    if any(c.breaking for c in commits):
        return "minor" if major == 0 else "major"
    if major > 0 and any(c.type == "feat" for c in commits):
        return "minor"
    return "patch"


def next_version(base: str, messages: Iterable[str]) -> str:
    """Compute the next ``X.Y.Z`` version (no ``v`` prefix)."""
    major, minor, patch = _parse_version(base)
    kind = bump_kind(base, messages)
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


def render_release_notes(version: str, messages: Iterable[str]) -> str:
    """Render deterministic Markdown notes grouped by category."""
    commits = _commits(messages)
    breaking: list[str] = []
    feats: list[str] = []
    fixes: list[str] = []
    other: list[str] = []
    for c in commits:
        if c.breaking:
            breaking.append(_line(c))
            for note in c.breaking_notes:
                breaking.append(f"  - BREAKING CHANGE: {note}")
        elif c.type == "feat":
            feats.append(_line(c))
        elif c.type == "fix":
            fixes.append(_line(c))
        else:
            other.append(_line(c))
    out = [f"## {version}"]
    for title, items in (
        ("Breaking Changes", breaking),
        ("Features", feats),
        ("Bug Fixes", fixes),
        ("Other Changes", other),
    ):
        if not items:
            continue
        out.append("")
        out.append(f"### {title}")
        out.append("")
        if title == "Breaking Changes":
            out.extend(items)
        else:
            out.extend(sorted(items))
    return "\n".join(out) + "\n"
