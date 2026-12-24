"""Conventional Commits parser and deterministic SemVer changelog builder."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable, Sequence

_HEADER_RE = re.compile(
    r"^(?P<type>[A-Za-z]+)(?:\((?P<scope>[^()\r\n]*)\))?(?P<bang>!)?:[ \t]+(?P<subject>\S.*)$"
)
_FOOTER_RE = re.compile(r"^BREAKING[ -]CHANGE:[ \t]*(?P<text>.*)$")
_OTHER_FOOTER_RE = re.compile(r"^[\w-]+(: | #)")
_SEMVER_RE = re.compile(r"^v?(\d+)\.(\d+)\.(\d+)$")
_LEVELS = ("patch", "minor", "major")


@dataclass(frozen=True)
class Commit:
    """A parsed commit message."""

    type: str
    scope: str | None
    subject: str
    breaking: bool = False
    breaking_notes: tuple[str, ...] = ()
    conventional: bool = True
    raw: str = ""


def parse_commit(message: str) -> Commit:
    """Parse a commit message; non-conventional messages yield type 'other'."""
    text = message.replace("\r\n", "\n").strip()
    lines = text.split("\n") if text else [""]
    header = lines[0].strip()
    notes: list[list[str]] = []
    current: list[str] | None = None
    for line in lines[1:]:
        m = _FOOTER_RE.match(line)
        if m:
            current = [m.group("text").strip()]
            notes.append(current)
        elif current is not None and line.strip() and not _OTHER_FOOTER_RE.match(line):
            current.append(line.strip())
        else:
            current = None
    note_texts = tuple(" ".join(p for p in n if p) for n in notes)
    m = _HEADER_RE.match(header)
    if not m:
        return Commit("other", None, header, bool(note_texts), note_texts, False, message)
    scope = (m.group("scope") or "").strip() or None
    return Commit(
        m.group("type").lower(),
        scope,
        m.group("subject").strip(),
        bool(m.group("bang")) or bool(note_texts),
        note_texts,
        True,
        message,
    )


def _coerce(c: Commit | str) -> Commit:
    return c if isinstance(c, Commit) else parse_commit(c)


def parse_version(version: str) -> tuple[int, int, int]:
    m = _SEMVER_RE.match(version.strip())
    if not m:
        raise ValueError(f"invalid semver: {version!r}")
    return int(m.group(1)), int(m.group(2)), int(m.group(3))


def bump_level(commits: Iterable[Commit | str], base: str = "0.0.0") -> str | None:
    """Return 'major', 'minor', 'patch' or None, applying 0.x rules."""
    major = parse_version(base)[0]
    level = None
    for c in map(_coerce, commits):
        if c.breaking:
            cur = "major"
        elif c.type == "feat":
            cur = "minor"
        elif c.type == "fix":
            cur = "patch"
        else:
            continue
        if major == 0:
            # pre-1.0: breaking -> minor, features/fixes -> patch
            cur = {"major": "minor", "minor": "patch", "patch": "patch"}[cur]
        if level is None or _LEVELS.index(cur) > _LEVELS.index(level):
            level = cur
    return level


def next_version(base: str, commits: Iterable[Commit | str]) -> str:
    """Compute the next version; unchanged if no releasable commits."""
    ma, mi, pa = parse_version(base)
    level = bump_level(list(commits), base)
    if level == "major":
        return f"{ma + 1}.0.0"
    if level == "minor":
        return f"{ma}.{mi + 1}.0"
    if level == "patch":
        return f"{ma}.{mi}.{pa + 1}"
    return f"{ma}.{mi}.{pa}"


def _line(c: Commit, note: str | None = None) -> str:
    scope = f"**{c.scope}:** " if c.scope else ""
    return f"- {scope}{note if note is not None else c.subject}"


def render_changelog(
    version: str, commits: Sequence[Commit | str], date: str | None = None
) -> str:
    """Render deterministic Markdown release notes."""
    parsed = [_coerce(c) for c in commits]
    heading = f"## {version}" + (f" ({date})" if date else "")
    breaking = []
    for c in parsed:
        if c.breaking:
            for n in c.breaking_notes or (c.subject,):
                breaking.append(_line(c, n))
    sections = [
        ("Breaking Changes", breaking),
        ("Features", [_line(c) for c in parsed if c.type == "feat"]),
        ("Bug Fixes", [_line(c) for c in parsed if c.type == "fix"]),
        ("Other Changes", [_line(c) for c in parsed if c.type not in ("feat", "fix")]),
    ]
    out = [heading]
    for title, items in sections:
        if items:
            out += ["", f"### {title}", ""] + sorted(set(items))
    return "\n".join(out) + "\n"


def build_release(
    base: str, messages: Sequence[str], date: str | None = None
) -> tuple[str, str]:
    """Return (next_version, markdown notes)."""
    parsed = [parse_commit(m) for m in messages]
    v = next_version(base, parsed)
    return v, render_changelog(v, parsed, date)
