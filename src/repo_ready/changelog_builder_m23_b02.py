"""Conventional Commits parser and deterministic SemVer changelog builder.

Pure standard library. 0.x rules: breaking changes bump minor, features and
fixes bump patch. From 1.0.0: breaking -> major, feat -> minor, fix -> patch.
Commits that are not conventional never trigger a bump.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable

__all__ = [
    "Commit",
    "parse_commit",
    "next_version",
    "render_changelog",
]

_HEADER_RE = re.compile(
    r"^(?P<type>[A-Za-z]+)(?:\((?P<scope>[^()\r\n]+)\))?(?P<bang>!)?: (?P<subject>\S.*)$"
)
_FOOTER_RE = re.compile(r"^BREAKING[ -]CHANGE: (?P<text>\S.*)$")
_VERSION_RE = re.compile(r"^v?(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)$")


@dataclass(frozen=True)
class Commit:
    type: str
    scope: str | None
    subject: str
    breaking: bool
    breaking_note: str | None
    conventional: bool = True


def parse_commit(message: str) -> Commit:
    """Parse a commit message; non-conventional ones get ``conventional=False``."""
    if not isinstance(message, str):
        raise TypeError("commit message must be a string")
    lines = message.strip().splitlines()
    header = lines[0].strip() if lines else ""
    match = _HEADER_RE.match(header)
    note = None
    for line in lines[1:]:
        foot = _FOOTER_RE.match(line.strip())
        if foot:
            note = foot.group("text").strip()
            break
    if match is None:
        return Commit("other", None, header, False, None, False)
    breaking = bool(match.group("bang")) or note is not None
    if match.group("bang") and note is None:
        note = match.group("subject").strip()
    return Commit(
        match.group("type").lower(),
        match.group("scope").strip() if match.group("scope") else None,
        match.group("subject").strip(),
        breaking,
        note,
    )


def _parse_version(version: str) -> tuple[int, int, int]:
    m = _VERSION_RE.match(version) if isinstance(version, str) else None
    if m is None:
        raise ValueError(f"invalid version: {version!r}")
    return int(m.group(1)), int(m.group(2)), int(m.group(3))


def _commits(messages: Iterable[str | Commit]) -> list[Commit]:
    return [m if isinstance(m, Commit) else parse_commit(m) for m in messages]


def next_version(base: str, messages: Iterable[str | Commit]) -> str:
    """Return the next ``MAJOR.MINOR.PATCH`` (no prefix) for the commits."""
    major, minor, patch = _parse_version(base)
    commits = [c for c in _commits(messages) if c.conventional]
    breaking = any(c.breaking for c in commits)
    feat = any(c.type == "feat" for c in commits)
    fix = any(c.type == "fix" for c in commits)
    if major == 0:
        if breaking:
            return f"0.{minor + 1}.0"
        if feat or fix:
            return f"0.{minor}.{patch + 1}"
        return f"0.{minor}.{patch}"
    if breaking:
        return f"{major + 1}.0.0"
    if feat:
        return f"{major}.{minor + 1}.0"
    if fix:
        return f"{major}.{minor}.{patch + 1}"
    return f"{major}.{minor}.{patch}"


def _line(c: Commit, text: str) -> str:
    scope = f"**{c.scope}:** " if c.scope else ""
    return f"- {scope}{text}"


def render_changelog(version: str, messages: Iterable[str | Commit]) -> str:
    """Render grouped Markdown notes: breaking, features, fixes, other."""
    commits = _commits(messages)
    sections: list[tuple[str, list[str]]] = [
        ("Breaking Changes", [_line(c, c.breaking_note or c.subject) for c in commits if c.breaking]),
        ("Features", [_line(c, c.subject) for c in commits if c.type == "feat" and c.conventional]),
        ("Fixes", [_line(c, c.subject) for c in commits if c.type == "fix" and c.conventional]),
        (
            "Other Changes",
            [
                _line(c, c.subject)
                for c in commits
                if not c.conventional or c.type not in ("feat", "fix")
            ],
        ),
    ]
    out = [f"## {version}"]
    for title, items in sections:
        if items:
            out += ["", f"### {title}", *sorted(items)]
    return "\n".join(out) + "\n"
