"""Conventional Commits parser and deterministic SemVer changelog builder."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable

__all__ = ["Commit", "parse_commit", "next_version", "render_changelog"]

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
    """Parse a commit message; non-conventional messages get type None."""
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
    m = _HEADER_RE.match(header)
    if not m:
        return Commit(None, None, header, note is not None, note, False)
    typ, scope, bang, subject = m.groups()
    return Commit(
        typ.lower(), scope, subject.strip(), bool(bang) or note is not None,
        note, True,
    )


def _parse_version(version: str) -> tuple[int, int, int]:
    m = _VERSION_RE.match(version.strip()) if isinstance(version, str) else None
    if not m:
        raise ValueError(f"invalid version: {version!r}")
    return int(m.group(1)), int(m.group(2)), int(m.group(3))


def _as_commits(commits: Iterable[object]) -> list[Commit]:
    return [c if isinstance(c, Commit) else parse_commit(c) for c in commits]  # type: ignore[arg-type]


def next_version(base: str, commits: Iterable[object]) -> str:
    """Next version. Pre-1.0: breaking bumps minor, feat/fix bump patch."""
    major, minor, patch = _parse_version(base)
    items = _as_commits(commits)
    breaking = any(c.breaking for c in items)
    feat = any(c.type == "feat" for c in items)
    fix = any(c.type == "fix" for c in items)
    if not (breaking or feat or fix):
        return f"{major}.{minor}.{patch}"
    if major == 0:
        if breaking:
            return f"0.{minor + 1}.0"
        return f"0.{minor}.{patch + 1}"
    if breaking:
        return f"{major + 1}.0.0"
    if feat:
        return f"{major}.{minor + 1}.0"
    return f"{major}.{minor}.{patch + 1}"


def _line(c: Commit, note: bool = False) -> str:
    text = c.breaking_note if note and c.breaking_note else c.subject
    if c.scope:
        return f"- **{c.scope}:** {text}"
    return f"- {text}"


def render_changelog(version: str, commits: Iterable[object]) -> str:
    """Render grouped Markdown notes; order within groups is sorted."""
    items = _as_commits(commits)
    groups = [
        ("Breaking Changes", sorted({_line(c, True) for c in items if c.breaking})),
        ("Features", sorted({_line(c) for c in items if c.type == "feat" and not c.breaking})),
        ("Fixes", sorted({_line(c) for c in items if c.type == "fix" and not c.breaking})),
        ("Other Changes", sorted({
            _line(c) for c in items
            if not c.breaking and c.type not in ("feat", "fix") and c.subject
        })),
    ]
    out = [f"## {version}"]
    for title, lines in groups:
        if lines:
            out += ["", f"### {title}", *lines]
    return "\n".join(out) + "\n"
