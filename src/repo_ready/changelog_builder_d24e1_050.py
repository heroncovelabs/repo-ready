"""Conventional Commits parser and deterministic SemVer changelog builder.

``parse_commit`` turns a commit message into a :class:`Commit`.
``next_version`` computes the next SemVer from a base version and commits
(0.x rules: breaking changes bump minor, everything else bumps patch).
``render_changelog`` renders grouped Markdown ordered by breaking changes,
features, fixes and other changes.  Only the standard library is used.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable, Sequence

__all__ = [
    "Commit",
    "parse_commit",
    "parse_version",
    "bump_level",
    "next_version",
    "render_changelog",
    "build_release",
]

_HEADER_RE = re.compile(
    r"^(?P<type>[A-Za-z]+)(?:\((?P<scope>[^()\r\n]*)\))?(?P<bang>!)?:[ \t]+(?P<subject>\S.*)$"
)
_BREAKING_FOOTER_RE = re.compile(r"^BREAKING[ -]CHANGE(?::[ \t]*| #)(?P<text>.*)$")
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
    """Parse a commit message; non-conventional messages get ``type=None``."""
    lines = message.replace("\r\n", "\n").replace("\r", "\n").strip().split("\n")
    header = lines[0].strip()
    body = lines[1:]

    note: str | None = None
    for i, line in enumerate(body):
        m = _BREAKING_FOOTER_RE.match(line.strip())
        if m:
            parts = [m.group("text").strip()]
            for cont in body[i + 1:]:
                if not cont.strip():
                    break
                parts.append(cont.strip())
            note = " ".join(p for p in parts if p)
            break

    m = _HEADER_RE.match(header)
    if not m:
        return Commit(None, None, header, note is not None, note or None, False)
    scope = (m.group("scope") or "").strip() or None
    breaking = bool(m.group("bang")) or note is not None
    return Commit(
        m.group("type").lower(), scope, m.group("subject").strip(), breaking, note, True
    )


def parse_version(version: str) -> tuple[int, int, int]:
    m = _VERSION_RE.match(version.strip())
    if not m:
        raise ValueError(f"invalid semantic version: {version!r}")
    return int(m.group(1)), int(m.group(2)), int(m.group(3))


def _coerce(commits: Iterable[Commit | str]) -> list[Commit]:
    return [c if isinstance(c, Commit) else parse_commit(c) for c in commits]


def bump_level(base: str, commits: Iterable[Commit | str]) -> str | None:
    """Return ``"major"``, ``"minor"``, ``"patch"`` or ``None`` (no release)."""
    major = parse_version(base)[0]
    parsed = _coerce(commits)
    if not parsed:
        return None
    if any(c.breaking for c in parsed):
        return "major" if major >= 1 else "minor"
    if any(c.conventional and c.type == "feat" for c in parsed):
        return "minor" if major >= 1 else "patch"
    return "patch"


def next_version(base: str, commits: Iterable[Commit | str]) -> str:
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
    scope = f"**{c.scope}:** " if c.scope else ""
    return f"- {scope}{text}"


def render_changelog(
    version: str, commits: Sequence[Commit | str], date: str | None = None
) -> str:
    parsed = _coerce(commits)
    title = f"## {version}" + (f" ({date})" if date else "")
    breaking = [_line(c, c.breaking_note or c.subject) for c in parsed if c.breaking]
    feats = [_line(c, c.subject) for c in parsed if c.conventional and c.type == "feat"]
    fixes = [_line(c, c.subject) for c in parsed if c.conventional and c.type == "fix"]
    other = [
        _line(c, c.subject)
        for c in parsed
        if not (c.conventional and c.type in ("feat", "fix"))
    ]
    out = [title]
    for heading, items in (
        ("Breaking Changes", breaking),
        ("Features", feats),
        ("Bug Fixes", fixes),
        ("Other Changes", other),
    ):
        if items:
            out += ["", f"### {heading}", ""] + sorted(items)
    return "\n".join(out) + "\n"


def build_release(
    base: str, commits: Sequence[Commit | str], date: str | None = None
) -> tuple[str, str]:
    """Return ``(next_version, markdown)``."""
    version = next_version(base, commits)
    return version, render_changelog(version, commits, date)
