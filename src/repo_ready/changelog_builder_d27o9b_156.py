"""Conventional Commits parser and deterministic SemVer changelog builder.

Pure standard library. Pre-1.0 rules (base major == 0): breaking changes bump
minor, features and fixes bump patch. From 1.0.0: breaking -> major,
feat -> minor, fix -> patch. Other commits never trigger a bump.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable

__all__ = ["ParsedCommit", "parse_commit", "next_version", "render_changelog"]

_HEADER_RE = re.compile(
    r"^(?P<type>[A-Za-z]+)(?:\((?P<scope>[^()\r\n]+)\))?(?P<bang>!)?: (?P<subject>\S.*)$"
)
_FOOTER_RE = re.compile(r"^BREAKING[ -]CHANGE: (?P<text>\S.*)$")
_VERSION_RE = re.compile(r"^(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)$")


@dataclass(frozen=True)
class ParsedCommit:
    type: str | None
    scope: str | None
    subject: str
    breaking: bool
    breaking_note: str | None
    conventional: bool


def parse_commit(message: str) -> ParsedCommit:
    """Parse a commit message; non-conventional ones get ``conventional=False``."""
    if not isinstance(message, str):
        raise TypeError("commit message must be a string")
    lines = message.replace("\r\n", "\n").strip().split("\n")
    header = lines[0].strip()
    note = None
    for line in lines[1:]:
        m = _FOOTER_RE.match(line.strip())
        if m:
            note = m.group("text").strip()
            break
    m = _HEADER_RE.match(header)
    if m is None:
        return ParsedCommit(None, None, header, note is not None, note, False)
    subject = m.group("subject").strip()
    bang = m.group("bang") is not None
    return ParsedCommit(
        m.group("type").lower(),
        m.group("scope").strip() if m.group("scope") else None,
        subject,
        bang or note is not None,
        note if note is not None else (subject if bang else None),
        True,
    )


def _parse_version(version: str) -> tuple[int, int, int]:
    if not isinstance(version, str):
        raise ValueError("invalid version: %r" % (version,))
    m = _VERSION_RE.match(version)
    if m is None:
        raise ValueError("invalid version: %r" % (version,))
    a, b, c = (int(p) for p in m.groups())
    return a, b, c


def _as_parsed(commits: Iterable[object]) -> list[ParsedCommit]:
    return [c if isinstance(c, ParsedCommit) else parse_commit(c) for c in commits]  # type: ignore[arg-type]


def next_version(base: str, commits: Iterable[object]) -> str:
    """Return the next version for ``base`` (``X.Y.Z``) given commits."""
    major, minor, patch = _parse_version(base)
    parsed = _as_parsed(commits)
    if any(c.breaking for c in parsed):
        level = "major"
    elif any(c.conventional and c.type == "feat" for c in parsed):
        level = "minor"
    elif any(c.conventional and c.type == "fix" for c in parsed):
        level = "patch"
    else:
        return base
    if major == 0 and level == "major":
        level = "minor"
    elif major == 0 and level == "minor":
        level = "patch"
    if level == "major":
        return "%d.0.0" % (major + 1)
    if level == "minor":
        return "%d.%d.0" % (major, minor + 1)
    return "%d.%d.%d" % (major, minor, patch + 1)


def _line(c: ParsedCommit, text: str) -> str:
    return "- **%s:** %s" % (c.scope, text) if c.scope else "- %s" % text


def render_changelog(base: str, commits: Iterable[object]) -> str:
    """Render deterministic Markdown release notes for the next version."""
    parsed = _as_parsed(list(commits))
    version = next_version(base, parsed)
    sections: list[tuple[str, list[str]]] = [
        ("Breaking Changes", []),
        ("Features", []),
        ("Fixes", []),
        ("Other Changes", []),
    ]
    for c in parsed:
        if c.breaking:
            sections[0][1].append(_line(c, c.breaking_note or c.subject))
        elif c.conventional and c.type == "feat":
            sections[1][1].append(_line(c, c.subject))
        elif c.conventional and c.type == "fix":
            sections[2][1].append(_line(c, c.subject))
        else:
            sections[3][1].append(_line(c, c.subject))
    out = ["## %s" % version]
    for title, items in sections:
        if items:
            out += ["", "### %s" % title] + sorted(items)
    return "\n".join(out) + "\n"
