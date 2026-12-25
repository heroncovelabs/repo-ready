"""Conventional Commits parser and deterministic SemVer changelog builder.

``parse_commit`` turns a commit message into a :class:`Commit`;
``next_version`` computes the next SemVer from a base version and commits
(0.x rules: breaking changes bump minor, features and fixes bump patch);
``render_changelog`` renders grouped Markdown release notes.  Standard library
only; identical input always yields identical output.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

__all__ = [
    "Commit",
    "bump_level",
    "next_version",
    "parse_commit",
    "parse_version",
    "render_changelog",
]

_HEADER_RE = re.compile(r"^(?P<type>[A-Za-z]+)(?:\((?P<scope>[^()\r\n]*)\))?(?P<bang>!)?:[ \t]+(?P<subject>\S.*)$")
_FOOTER_RE = re.compile(r"^BREAKING[ -]CHANGE:[ \t]*(?P<text>.*)$")
_VERSION_RE = re.compile(r"^v?(\d+)\.(\d+)\.(\d+)$")


@dataclass(frozen=True)
class Commit:
    type: str | None
    scope: str | None
    subject: str
    breaking: bool = False
    breaking_note: str | None = None
    conventional: bool = True


def parse_commit(message: str) -> Commit:
    """Parse a commit message; non-conventional messages keep ``type=None``."""
    lines = message.replace("\r\n", "\n").strip().split("\n")
    header = lines[0].strip() if lines else ""
    note = None
    for line in lines[1:]:
        m = _FOOTER_RE.match(line.strip())
        if m:
            note = m.group("text").strip()
            break
    m = _HEADER_RE.match(header)
    if not m:
        return Commit(None, None, header, note is not None, note or None, False)
    scope = (m.group("scope") or "").strip() or None
    breaking = bool(m.group("bang")) or note is not None
    return Commit(m.group("type").lower(), scope, m.group("subject").strip(),
                  breaking, note or None, True)


def parse_version(version: str) -> tuple[int, int, int]:
    m = _VERSION_RE.match(version.strip())
    if not m:
        raise ValueError(f"invalid version: {version!r}")
    return int(m.group(1)), int(m.group(2)), int(m.group(3))


def _coerce(c) -> Commit:
    return c if isinstance(c, Commit) else parse_commit(c)


def bump_level(base: str, commits) -> str | None:
    """Return ``"major"``, ``"minor"``, ``"patch"`` or ``None`` (no bump)."""
    major = parse_version(base)[0]
    parsed = [_coerce(c) for c in commits]
    if any(c.breaking for c in parsed):
        return "major" if major >= 1 else "minor"
    if any(c.type == "feat" for c in parsed):
        return "minor" if major >= 1 else "patch"
    if any(c.type == "fix" for c in parsed):
        return "patch"
    return None


def next_version(base: str, commits) -> str:
    """Next version string (no ``v`` prefix); unchanged when nothing bumps."""
    major, minor, patch = parse_version(base)
    level = bump_level(base, commits)
    if level == "major":
        return f"{major + 1}.0.0"
    if level == "minor":
        return f"{major}.{minor + 1}.0"
    if level == "patch":
        return f"{major}.{minor}.{patch + 1}"
    return f"{major}.{minor}.{patch}"


def _line(c: Commit, text: str) -> str:
    return f"- **{c.scope}:** {text}" if c.scope else f"- {text}"


def render_changelog(version: str, commits, date: str | None = None) -> str:
    """Render Markdown notes: breaking changes, features, fixes, other."""
    parsed = [_coerce(c) for c in commits]
    title = f"## {version}" + (f" ({date})" if date else "")
    sections = [
        ("Breaking Changes", [_line(c, c.breaking_note or c.subject) for c in parsed if c.breaking]),
        ("Features", [_line(c, c.subject) for c in parsed if c.type == "feat" and not c.breaking]),
        ("Fixes", [_line(c, c.subject) for c in parsed if c.type == "fix" and not c.breaking]),
        ("Other Changes", [_line(c, c.subject) for c in parsed
                           if not c.breaking and c.type not in ("feat", "fix") and c.subject]),
    ]
    out = [title]
    for name, items in sections:
        if items:
            out += ["", f"### {name}", ""] + sorted(items)
    return "\n".join(out) + "\n"
