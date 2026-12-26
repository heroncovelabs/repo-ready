"""Conventional Commits parser and deterministic SemVer changelog builder.

Pre-1.0 (0.x) rules: breaking changes bump minor; features and fixes bump patch.
From 1.0.0: breaking -> major, feat -> minor, fix -> patch. Other commits
(and non-conventional messages) do not bump the version.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable

__all__ = ["Commit", "parse_commit", "next_version", "render_changelog"]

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
    breaking_notes: tuple[str, ...]
    conventional: bool
    raw: str


def parse_commit(message: str) -> Commit:
    """Parse a commit message; non-conventional ones get ``conventional=False``."""
    if not isinstance(message, str):
        raise TypeError("message must be a string")
    text = message.strip()
    lines = text.splitlines()
    header = lines[0].strip() if lines else ""
    match = _HEADER_RE.match(header)
    if match is None:
        return Commit("other", None, header, False, (), False, message)
    notes = []
    for line in lines[1:]:
        fm = _FOOTER_RE.match(line.strip())
        if fm:
            notes.append(fm.group("text").strip())
    return Commit(
        type=match.group("type").lower(),
        scope=match.group("scope"),
        subject=match.group("subject").strip(),
        breaking=bool(match.group("bang")) or bool(notes),
        breaking_notes=tuple(notes),
        conventional=True,
        raw=message,
    )


def _coerce(item: str | Commit) -> Commit:
    return item if isinstance(item, Commit) else parse_commit(item)


def _parse_version(version: str) -> tuple[int, int, int]:
    m = _VERSION_RE.match(version.strip()) if isinstance(version, str) else None
    if m is None:
        raise ValueError(f"invalid semver version: {version!r}")
    return int(m.group(1)), int(m.group(2)), int(m.group(3))


def next_version(base: str, commits: Iterable[str | Commit]) -> str:
    """Return the next ``MAJOR.MINOR.PATCH`` (no prefix) for the commits."""
    major, minor, patch = _parse_version(base)
    parsed = [_coerce(c) for c in commits]
    breaking = any(c.breaking for c in parsed)
    feat = any(c.type == "feat" for c in parsed)
    fix = any(c.type == "fix" for c in parsed)
    if major == 0:
        if breaking:
            return f"0.{minor + 1}.0"
        if feat or fix:
            return f"0.{minor}.{patch + 1}"
    else:
        if breaking:
            return f"{major + 1}.0.0"
        if feat:
            return f"{major}.{minor + 1}.0"
        if fix:
            return f"{major}.{minor}.{patch + 1}"
    return f"{major}.{minor}.{patch}"


def _line(c: Commit) -> str:
    scope = f"**{c.scope}:** " if c.scope else ""
    return f"- {scope}{c.subject}"


def render_changelog(version: str, commits: Iterable[str | Commit]) -> str:
    """Render deterministic Markdown notes grouped by section."""
    parsed = [_coerce(c) for c in commits]
    breaking: list[str] = []
    for c in parsed:
        if c.breaking:
            for note in c.breaking_notes or (c.subject,):
                scope = f"**{c.scope}:** " if c.scope else ""
                breaking.append(f"- {scope}{note}")
    sections = [
        ("Breaking Changes", breaking),
        ("Features", [_line(c) for c in parsed if c.type == "feat"]),
        ("Fixes", [_line(c) for c in parsed if c.type == "fix"]),
        ("Other Changes", [_line(c) for c in parsed if c.type not in ("feat", "fix")]),
    ]
    out = [f"## {version}"]
    for title, items in sections:
        if items:
            out.append("")
            out.append(f"### {title}")
            out.append("")
            out.extend(sorted(set(items)))
    return "\n".join(out) + "\n"
