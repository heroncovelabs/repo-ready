"""Conventional Commits parser and deterministic SemVer changelog builder."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable, List, Optional, Tuple

_HEADER_RE = re.compile(
    r"^(?P<type>[A-Za-z]+)(?:\((?P<scope>[^()\r\n]+)\))?(?P<bang>!)?:[ \t]+(?P<subject>\S.*)$"
)
_FOOTER_RE = re.compile(r"^(BREAKING[ -]CHANGE)(?::[ \t]*| #)(.*)$")
_SEMVER_RE = re.compile(r"^v?(\d+)\.(\d+)\.(\d+)$")
_RANK = {"patch": 1, "minor": 2, "major": 3}


@dataclass(frozen=True)
class Commit:
    """A parsed commit message."""

    type: Optional[str]
    scope: Optional[str]
    subject: str
    breaking: bool = False
    breaking_note: Optional[str] = None
    body: str = ""
    conventional: bool = True


def parse_commit(message: str) -> Commit:
    """Parse a commit message; non-conventional messages yield conventional=False."""
    lines = message.replace("\r\n", "\n").strip().split("\n")
    header = lines[0].strip()
    rest = lines[1:]
    note: Optional[str] = None
    for i, line in enumerate(rest):
        m = _FOOTER_RE.match(line.strip())
        if m:
            parts = [m.group(2).strip()] + [x.strip() for x in rest[i + 1 :]]
            note = " ".join(p for p in parts if p)
            break
    body = "\n".join(rest).strip()
    m = _HEADER_RE.match(header)
    if not m:
        return Commit(None, None, header, note is not None, note or None, body, False)
    scope = m.group("scope")
    subject = m.group("subject").strip()
    bang = bool(m.group("bang"))
    return Commit(
        m.group("type").lower(),
        scope.strip() if scope else None,
        subject,
        bang or note is not None,
        note if note else (subject if bang else None),
        body,
        True,
    )


def parse_version(version: str) -> Tuple[int, int, int]:
    m = _SEMVER_RE.match(version.strip())
    if not m:
        raise ValueError(f"invalid semantic version: {version!r}")
    return int(m.group(1)), int(m.group(2)), int(m.group(3))


def _coerce(commits: Iterable) -> List[Commit]:
    return [c if isinstance(c, Commit) else parse_commit(c) for c in commits]


def bump_level(version: str, commits: Iterable) -> Optional[str]:
    """Return 'major', 'minor', 'patch' or None; 0.x demotes major->minor, minor->patch."""
    major = parse_version(version)[0]
    level: Optional[str] = None
    for c in _coerce(commits):
        if c.breaking:
            cur = "major"
        elif c.conventional and c.type == "feat":
            cur = "minor"
        elif c.conventional and c.type == "fix":
            cur = "patch"
        else:
            continue
        if major == 0 and cur != "patch":
            cur = "minor" if cur == "major" else "patch"
        if level is None or _RANK[cur] > _RANK[level]:
            level = cur
    return level


def next_version(version: str, commits: Iterable) -> str:
    """Compute the next SemVer version; unchanged if no releasable commits."""
    ma, mi, pa = parse_version(version)
    level = bump_level(version, commits)
    if level == "major":
        return f"{ma + 1}.0.0"
    if level == "minor":
        return f"{ma}.{mi + 1}.0"
    if level == "patch":
        return f"{ma}.{mi}.{pa + 1}"
    return f"{ma}.{mi}.{pa}"


def _line(c: Commit, text: str) -> str:
    return f"- **{c.scope}:** {text}" if c.scope else f"- {text}"


def render_changelog(version: str, commits: Iterable, date: Optional[str] = None) -> str:
    """Render deterministic Markdown notes: breaking, features, fixes, other."""
    cs = _coerce(commits)
    heading = f"## {version}" + (f" ({date})" if date else "")
    sections = [
        ("Breaking Changes", [_line(c, c.breaking_note or c.subject) for c in cs if c.breaking]),
        (
            "Features",
            [_line(c, c.subject) for c in cs if not c.breaking and c.conventional and c.type == "feat"],
        ),
        (
            "Fixes",
            [_line(c, c.subject) for c in cs if not c.breaking and c.conventional and c.type == "fix"],
        ),
        (
            "Other Changes",
            [
                _line(c, c.subject)
                for c in cs
                if not c.breaking and c.subject and not (c.conventional and c.type in ("feat", "fix"))
            ],
        ),
    ]
    out = [heading]
    for title, items in sections:
        if items:
            out += ["", f"### {title}", ""] + sorted(items)
    return "\n".join(out) + "\n"


def build_release(version: str, commits: Iterable, date: Optional[str] = None) -> Tuple[str, str]:
    """Return (next_version, markdown notes)."""
    cs = _coerce(commits)
    nv = next_version(version, cs)
    return nv, render_changelog(nv, cs, date)
