"""Conventional Commits parser and deterministic SemVer changelog builder.

Pure standard library.

- ``parse_commit`` parses one message into a ``Commit``.
- ``next_version`` computes the next version from a base and commit messages.
  For 0.x bases breaking changes bump minor, everything else bumps patch.
- ``render_release_notes`` renders grouped Markdown: breaking changes,
  features, fixes, other changes.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable

__all__ = ["Commit", "parse_commit", "next_version", "render_release_notes"]

_HEADER_RE = re.compile(
    r"^(?P<type>[A-Za-z]+)(?:\((?P<scope>[^()\r\n]+)\))?(?P<bang>!)?: (?P<subject>\S.*)$"
)
_FOOTER_RE = re.compile(r"^(BREAKING[ -]CHANGE)(?:: | #)(?P<text>\S.*)$")
_VERSION_RE = re.compile(r"^v?(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)$")


@dataclass(frozen=True)
class Commit:
    raw: str
    conventional: bool
    type: str | None
    scope: str | None
    subject: str
    breaking: bool
    breaking_note: str | None = None


def parse_commit(message: str) -> Commit:
    """Parse a commit message; non-conventional ones get ``conventional=False``."""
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
    if m is None:
        return Commit(message, False, None, None, header, note is not None, note)
    breaking = bool(m.group("bang")) or note is not None
    return Commit(
        message,
        True,
        m.group("type").lower(),
        m.group("scope").strip() if m.group("scope") else None,
        m.group("subject").strip(),
        breaking,
        note,
    )


def _parse_all(messages: Iterable[str]) -> list[Commit]:
    return [m if isinstance(m, Commit) else parse_commit(m) for m in messages]


def next_version(base: str, messages: Iterable[str]) -> str:
    """Return the next ``MAJOR.MINOR.PATCH``; unchanged if nothing releasable."""
    m = _VERSION_RE.match(base.strip()) if isinstance(base, str) else None
    if m is None:
        raise ValueError(f"invalid base version: {base!r}")
    major, minor, patch = (int(p) for p in m.groups())
    commits = _parse_all(messages)
    if any(c.breaking for c in commits):
        level = "major"
    elif any(c.conventional and c.type == "feat" for c in commits):
        level = "minor"
    elif any(c.conventional and c.type == "fix" for c in commits):
        level = "patch"
    else:
        return f"{major}.{minor}.{patch}"
    if major == 0:
        # Pre-1.0: breaking -> minor; features and fixes -> patch.
        level = "minor" if level == "major" else "patch"
    if level == "major":
        return f"{major + 1}.0.0"
    if level == "minor":
        return f"{major}.{minor + 1}.0"
    return f"{major}.{minor}.{patch + 1}"


def _line(c: Commit, text: str) -> str:
    scope = f"**{c.scope}:** " if c.scope else ""
    return f"- {scope}{text}"


def render_release_notes(version: str, messages: Iterable[str]) -> str:
    """Render deterministic Markdown notes, preserving commit input order."""
    commits = _parse_all(messages)
    breaking = [_line(c, c.breaking_note or c.subject) for c in commits if c.breaking]
    feats = [_line(c, c.subject) for c in commits if c.conventional and c.type == "feat"]
    fixes = [_line(c, c.subject) for c in commits if c.conventional and c.type == "fix"]
    other = [
        _line(c, c.subject if c.conventional else c.subject)
        for c in commits
        if not (c.conventional and c.type in ("feat", "fix"))
    ]
    out = [f"## {version}"]
    for title, items in (
        ("Breaking Changes", breaking),
        ("Features", feats),
        ("Fixes", fixes),
        ("Other Changes", other),
    ):
        if items:
            out += ["", f"### {title}", *items]
    return "\n".join(out) + "\n"
