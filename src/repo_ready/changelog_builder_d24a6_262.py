"""Conventional Commits parser and deterministic SemVer changelog builder.

Bump rules (stable, major >= 1): breaking -> major, feat -> minor, fix -> patch.
Pre-1.0 (0.x): breaking -> minor, feat/fix -> patch. Other commits never bump.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable

__all__ = ["Commit", "parse_commit", "next_version", "render_release_notes"]

_HEADER_RE = re.compile(r"^([A-Za-z]+)(?:\(([^()\r\n]+)\))?(!)?: (\S.*)$")
_FOOTER_RE = re.compile(r"^BREAKING[ -]CHANGE: (\S.*)$")
_VERSION_RE = re.compile(r"^v?(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)$")


@dataclass(frozen=True)
class Commit:
    type: str | None
    scope: str | None
    subject: str
    breaking: bool = False
    breaking_note: str | None = None
    conventional: bool = True


def parse_commit(message: str) -> Commit:
    """Parse a commit message; non-conventional messages get ``conventional=False``."""
    if not isinstance(message, str):
        raise TypeError("message must be a string")
    lines = message.strip().splitlines()
    header = lines[0].strip() if lines else ""
    note = None
    for line in lines[1:]:
        m = _FOOTER_RE.match(line.strip())
        if m:
            note = m.group(1).strip()
            break
    match = _HEADER_RE.match(header)
    if match is None:
        return Commit(None, None, header, note is not None, note, False)
    ctype, scope, bang, subject = match.groups()
    return Commit(
        ctype.lower(), scope, subject.strip(), bool(bang) or note is not None,
        note, True,
    )


def _coerce(item: str | Commit) -> Commit:
    return item if isinstance(item, Commit) else parse_commit(item)


def next_version(base: str, commits: Iterable[str | Commit]) -> str:
    """Return the next ``MAJOR.MINOR.PATCH`` (no ``v`` prefix) for the commits."""
    m = _VERSION_RE.match(base.strip()) if isinstance(base, str) else None
    if m is None:
        raise ValueError(f"invalid version: {base!r}")
    major, minor, patch = (int(p) for p in m.groups())
    level = 0  # 3 breaking, 2 feat, 1 fix
    for c in map(_coerce, commits):
        if c.breaking:
            level = 3
        elif c.conventional and c.type == "feat":
            level = max(level, 2)
        elif c.conventional and c.type == "fix":
            level = max(level, 1)
    if level == 0:
        return f"{major}.{minor}.{patch}"
    if major == 0:
        if level == 3:
            return f"0.{minor + 1}.0"
        return f"0.{minor}.{patch + 1}"
    if level == 3:
        return f"{major + 1}.0.0"
    if level == 2:
        return f"{major}.{minor + 1}.0"
    return f"{major}.{minor}.{patch + 1}"


def _line(c: Commit, text: str) -> str:
    return f"- **{c.scope}:** {text}" if c.scope else f"- {text}"


def render_release_notes(version: str, commits: Iterable[str | Commit]) -> str:
    """Render grouped Markdown: breaking, features, fixes, other changes."""
    parsed = [_coerce(c) for c in commits]
    groups: list[tuple[str, list[str]]] = [
        ("Breaking Changes", []),
        ("Features", []),
        ("Fixes", []),
        ("Other Changes", []),
    ]
    for c in parsed:
        if c.breaking:
            groups[0][1].append(_line(c, c.breaking_note or c.subject))
        if c.conventional and c.type == "feat":
            groups[1][1].append(_line(c, c.subject))
        elif c.conventional and c.type == "fix":
            groups[2][1].append(_line(c, c.subject))
        elif not c.breaking or not c.conventional:
            groups[3][1].append(_line(c, c.subject))
        elif c.type not in ("feat", "fix"):
            groups[3][1].append(_line(c, c.subject))
    out = [f"## {version}"]
    for title, items in groups:
        if items:
            out += ["", f"### {title}", *sorted(set(items))]
    return "\n".join(out) + "\n"
