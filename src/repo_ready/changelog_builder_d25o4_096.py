"""Conventional Commits parser and deterministic SemVer changelog builder."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable, Optional, Sequence, Tuple

_HEADER_RE = re.compile(
    r"^(?P<type>[A-Za-z]+)(?:\((?P<scope>[^()\r\n]*)\))?(?P<bang>!)?:\s*(?P<subject>.+?)\s*$"
)
_FOOTER_RE = re.compile(r"^BREAKING[ -]CHANGE:\s*(?P<text>.*)$")
_SEMVER_RE = re.compile(r"^v?(\d+)\.(\d+)\.(\d+)(?:[-+].*)?$")


@dataclass(frozen=True)
class ParsedCommit:
    raw: str
    type: Optional[str]
    scope: Optional[str]
    subject: str
    breaking: bool = False
    breaking_note: Optional[str] = None
    conventional: bool = True


def parse_commit(message: str) -> ParsedCommit:
    """Parse a commit message; non-conventional messages yield conventional=False."""
    text = (message or "").replace("\r\n", "\n").strip()
    lines = text.split("\n") if text else [""]
    header = lines[0].strip()
    m = _HEADER_RE.match(header)
    if not m:
        return ParsedCommit(raw=message, type=None, scope=None, subject=header,
                            conventional=False)
    note = None
    rest = lines[1:]
    for i, line in enumerate(rest):
        fm = _FOOTER_RE.match(line.strip())
        if fm:
            parts = [fm.group("text").strip()]
            for cont in rest[i + 1:]:
                if not cont.strip():
                    break
                parts.append(cont.strip())
            note = " ".join(p for p in parts if p)
            break
    breaking = bool(m.group("bang")) or note is not None
    if breaking and not note:
        note = m.group("subject")
    scope = m.group("scope")
    return ParsedCommit(
        raw=message,
        type=m.group("type").lower(),
        scope=scope.strip() if scope and scope.strip() else None,
        subject=m.group("subject"),
        breaking=breaking,
        breaking_note=note if breaking else None,
    )


def parse_version(version: str) -> Tuple[int, int, int]:
    m = _SEMVER_RE.match(version.strip())
    if not m:
        raise ValueError(f"invalid semver: {version!r}")
    return int(m.group(1)), int(m.group(2)), int(m.group(3))


def _coerce(commits: Iterable) -> list:
    return [c if isinstance(c, ParsedCommit) else parse_commit(c) for c in commits]


def determine_bump(base_version: str, commits: Iterable) -> Optional[str]:
    """Return 'major', 'minor', 'patch' or None. Pre-1.0: breaking->minor, feat->patch."""
    major = parse_version(base_version)[0]
    level = 0
    for c in _coerce(commits):
        if not c.conventional:
            continue
        if c.breaking:
            level = max(level, 3)
        elif c.type == "feat":
            level = max(level, 2)
        elif c.type == "fix":
            level = max(level, 1)
    if level == 0:
        return None
    if major == 0:
        return "minor" if level == 3 else "patch"
    return {3: "major", 2: "minor", 1: "patch"}[level]


def next_version(base_version: str, commits: Iterable) -> str:
    """Compute the next version; unchanged when no releasable commits exist."""
    major, minor, patch = parse_version(base_version)
    bump = determine_bump(base_version, commits)
    if bump == "major":
        return f"{major + 1}.0.0"
    if bump == "minor":
        return f"{major}.{minor + 1}.0"
    if bump == "patch":
        return f"{major}.{minor}.{patch + 1}"
    return f"{major}.{minor}.{patch}"


def _entry(c: ParsedCommit) -> str:
    if not c.conventional:
        return c.subject
    return f"**{c.scope}:** {c.subject}" if c.scope else c.subject


def _breaking_entry(c: ParsedCommit) -> str:
    text = c.breaking_note or c.subject
    return f"**{c.scope}:** {text}" if c.scope else text


def _key(c: ParsedCommit):
    return (c.type or "", c.scope is None, c.scope or "", c.subject)


def render_changelog(version: str, commits: Sequence, date: Optional[str] = None) -> str:
    """Render deterministic Markdown: breaking, features, fixes, other."""
    parsed = _coerce(commits)
    breaking = [c for c in parsed if c.conventional and c.breaking]
    feats = [c for c in parsed if c.conventional and not c.breaking and c.type == "feat"]
    fixes = [c for c in parsed if c.conventional and not c.breaking and c.type == "fix"]
    used = {id(c) for c in breaking + feats + fixes}
    other = [c for c in parsed if id(c) not in used]

    out = [f"## {version}" + (f" ({date})" if date else "")]
    sections = [
        ("Breaking Changes", breaking, _breaking_entry),
        ("Features", feats, _entry),
        ("Bug Fixes", fixes, _entry),
        ("Other Changes", other, _entry),
    ]
    for title, items, fmt in sections:
        if not items:
            continue
        out.extend(["", f"### {title}", ""])
        seen = []
        for c in sorted(items, key=_key):
            line = f"- {fmt(c)}"
            if line not in seen:
                seen.append(line)
        out.extend(seen)
    return "\n".join(out) + "\n"


def build_release(base_version: str, commits: Sequence, date: Optional[str] = None):
    """Return (next_version, markdown)."""
    parsed = _coerce(commits)
    v = next_version(base_version, parsed)
    return v, render_changelog(v, parsed, date)
