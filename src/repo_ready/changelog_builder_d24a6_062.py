"""Conventional Commits parser and deterministic SemVer changelog builder."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable, List, Optional, Tuple

_HEADER_RE = re.compile(
    r"^(?P<type>[A-Za-z]+)(?:\((?P<scope>[^()\r\n]*)\))?(?P<bang>!)?:[ \t]+(?P<subject>\S.*)$"
)
_BREAKING_RE = re.compile(r"^BREAKING[ -]CHANGE:[ \t]*(?P<text>.*)$")
_SEMVER_RE = re.compile(r"^v?(\d+)\.(\d+)\.(\d+)$")
_ORDER = {"patch": 1, "minor": 2, "major": 3}


@dataclass(frozen=True)
class Commit:
    type: Optional[str]
    scope: Optional[str]
    subject: str
    breaking: bool = False
    breaking_note: Optional[str] = None
    conventional: bool = True


def parse_commit(message: str) -> Commit:
    """Parse a commit message; non-conventional messages yield type None."""
    lines = message.strip().splitlines()
    header = lines[0].strip() if lines else ""
    match = _HEADER_RE.match(header)
    note: Optional[str] = None
    for line in lines[1:]:
        m = _BREAKING_RE.match(line.strip())
        if m:
            note = m.group("text").strip()
            break
    if not match:
        return Commit(None, None, header, note is not None, note or None, False)
    scope = match.group("scope")
    scope = scope.strip() if scope and scope.strip() else None
    breaking = bool(match.group("bang")) or note is not None
    return Commit(
        match.group("type").lower(),
        scope,
        match.group("subject").strip(),
        breaking,
        note or None,
        True,
    )


def parse_version(version: str) -> Tuple[int, int, int]:
    m = _SEMVER_RE.match(version.strip())
    if not m:
        raise ValueError(f"invalid semantic version: {version!r}")
    return int(m.group(1)), int(m.group(2)), int(m.group(3))


def _commits(items: Iterable) -> List[Commit]:
    return [c if isinstance(c, Commit) else parse_commit(c) for c in items]


def bump_level(base: str, messages: Iterable) -> Optional[str]:
    """Return 'major', 'minor', 'patch' or None for no releasable change."""
    major, _, _ = parse_version(base)
    level: Optional[str] = None
    for c in _commits(messages):
        if c.breaking:
            kind = "major"
        elif c.type == "feat":
            kind = "minor"
        elif c.type == "fix":
            kind = "patch"
        else:
            continue
        if major == 0 and kind == "major":
            kind = "minor"
        elif major == 0 and kind == "minor":
            kind = "patch"
        if level is None or _ORDER[kind] > _ORDER[level]:
            level = kind
    return level


def next_version(base: str, messages: Iterable) -> str:
    """Compute the next version; unchanged if nothing releasable."""
    major, minor, patch = parse_version(base)
    level = bump_level(base, messages)
    if level == "major":
        return f"{major + 1}.0.0"
    if level == "minor":
        return f"{major}.{minor + 1}.0"
    if level == "patch":
        return f"{major}.{minor}.{patch + 1}"
    return f"{major}.{minor}.{patch}"


def _line(c: Commit) -> str:
    return f"- **{c.scope}:** {c.subject}" if c.scope else f"- {c.subject}"


def render_changelog(version: str, messages: Iterable, date: Optional[str] = None) -> str:
    """Render deterministic Markdown release notes."""
    commits = _commits(messages)
    title = f"## {version}" + (f" ({date})" if date else "")
    breaking = sorted({(c.breaking_note or c.subject) for c in commits if c.breaking})
    groups = [
        ("Features", [c for c in commits if c.type == "feat"]),
        ("Bug Fixes", [c for c in commits if c.type == "fix"]),
        ("Other Changes", [c for c in commits if c.type not in ("feat", "fix")]),
    ]
    out = [title]
    if breaking:
        out += ["", "### Breaking Changes", ""] + [f"- {b}" for b in breaking]
    for name, items in groups:
        if not items:
            continue
        lines = sorted({_line(c) for c in items}, key=lambda s: (s.lower(), s))
        out += ["", f"### {name}", ""] + lines
    return "\n".join(out) + "\n"
