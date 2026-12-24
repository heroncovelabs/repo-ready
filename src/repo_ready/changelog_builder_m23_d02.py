"""Conventional Commits parser and deterministic SemVer changelog builder.

Pre-1.0 rule (base major == 0): breaking changes bump minor, features and
fixes bump patch. From 1.0 on: breaking -> major, feat -> minor, fix -> patch.
Commits that bring no releasable change (chore, docs, non-conventional...)
leave the version unchanged.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable

__all__ = ["Commit", "parse_commit", "next_version", "render_release_notes"]

_HEADER_RE = re.compile(
    r"^(?P<type>[A-Za-z][A-Za-z0-9-]*)(?:\((?P<scope>[^()\r\n]+)\))?(?P<bang>!)?: (?P<subject>\S.*)$"
)
_FOOTER_RE = re.compile(r"^(BREAKING[ -]CHANGE)(?:: | #)(?P<text>.*)$")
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
    """Parse a commit message; non-conventional ones get ``conventional=False``."""
    if not isinstance(message, str):
        raise TypeError("message must be a string")
    lines = message.replace("\r\n", "\n").strip().split("\n")
    header = lines[0].strip() if lines else ""
    match = _HEADER_RE.match(header)
    if match is None:
        return Commit(None, None, header, False, None, False)
    breaking = match.group("bang") is not None
    note = None
    for line in lines[1:]:
        foot = _FOOTER_RE.match(line.strip())
        if foot:
            breaking = True
            note = foot.group("text").strip() or None
            break
    return Commit(
        match.group("type").lower(),
        match.group("scope").strip() if match.group("scope") else None,
        match.group("subject").strip(),
        breaking,
        note,
        True,
    )


def _as_commit(item: object) -> Commit:
    return item if isinstance(item, Commit) else parse_commit(item)  # type: ignore[arg-type]


def _parse_version(version: str) -> tuple[int, int, int]:
    match = _VERSION_RE.match(version) if isinstance(version, str) else None
    if match is None:
        raise ValueError(f"invalid semantic version: {version!r}")
    return int(match.group(1)), int(match.group(2)), int(match.group(3))


def next_version(base: str, commits: Iterable[object]) -> str:
    """Return the next ``MAJOR.MINOR.PATCH`` for ``base`` and commit messages."""
    major, minor, patch = _parse_version(base)
    level = 0  # 0 none, 1 patch, 2 minor, 3 major
    for item in commits:
        c = _as_commit(item)
        if not c.conventional:
            continue
        if c.breaking:
            level = max(level, 3)
        elif c.type == "feat":
            level = max(level, 2)
        elif c.type == "fix":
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


def _line(c: Commit, text: str | None = None) -> str:
    scope = f"**{c.scope}:** " if c.scope else ""
    return f"- {scope}{text if text is not None else c.subject}"


def render_release_notes(version: str, commits: Iterable[object]) -> str:
    """Render deterministic Markdown notes grouped by change kind."""
    parsed = [_as_commit(i) for i in commits]
    groups: list[tuple[str, list[str]]] = [
        ("Breaking Changes", []),
        ("Features", []),
        ("Fixes", []),
        ("Other Changes", []),
    ]
    for c in parsed:
        if c.breaking:
            groups[0][1].append(_line(c, c.breaking_note or c.subject))
        elif c.type == "feat":
            groups[1][1].append(_line(c))
        elif c.type == "fix":
            groups[2][1].append(_line(c))
        elif c.conventional:
            groups[3][1].append(_line(c, f"{c.type}: {c.subject}"))
        else:
            groups[3][1].append(_line(c))
    out = [f"## {version}"]
    for title, items in groups:
        if items:
            out += ["", f"### {title}", ""] + sorted(items)
    return "\n".join(out) + "\n"
