"""Conventional Commits parser and deterministic SemVer release builder.

``parse_commit`` splits a commit message into the parts defined by the
`Conventional Commits <https://www.conventionalcommits.org/>`_ spec: the
type, an optional ``(scope)``, the ``!`` breaking marker, the subject and
any ``BREAKING CHANGE:`` / ``BREAKING-CHANGE:`` footers.  Messages whose
header does not follow the convention are kept as non-conventional commits
so they still show up in release notes.

``next_version`` derives the next ``MAJOR.MINOR.PATCH`` from a base version:

- ``>= 1.0.0``: breaking -> major, ``feat`` -> minor, ``fix`` -> patch;
- ``0.x.y``: the public API is not stable yet, so breaking -> minor and
  ``feat`` / ``fix`` -> patch;
- anything else (docs, chores, non-conventional commits) does not trigger a
  release and the base version is returned unchanged.

``render_release_notes`` produces Markdown grouped into Breaking Changes,
Features, Bug Fixes and Other Changes.  Entries inside each group are sorted,
so the output does not depend on the order the commits were supplied in.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass

__all__ = [
    "ParsedCommit",
    "build_release",
    "bump_level",
    "next_version",
    "parse_commit",
    "render_release_notes",
]

_HEADER_RE = re.compile(
    r"^(?P<type>[A-Za-z][A-Za-z0-9-]*)"
    r"(?:\((?P<scope>[^()\r\n]*)\))?"
    r"(?P<bang>!)?: (?P<subject>.*\S)\s*$"
)
_BREAKING_FOOTER_RE = re.compile(r"^BREAKING[ -]CHANGE: ?(?P<value>.*)$")
_FOOTER_TOKEN_RE = re.compile(r"^(?:[A-Za-z][A-Za-z0-9-]*: |[A-Za-z][A-Za-z0-9-]* #)")
_VERSION_RE = re.compile(r"^(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)$")

_LEVELS = ("patch", "minor", "major")


@dataclass(frozen=True)
class ParsedCommit:
    """A commit message split into its Conventional Commits parts.

    ``type`` and ``scope`` are ``None`` for non-conventional messages, whose
    ``subject`` is simply the first line of the message.
    """

    subject: str
    type: str | None = None
    scope: str | None = None
    breaking: bool = False
    breaking_notes: tuple[str, ...] = ()

    @property
    def conventional(self) -> bool:
        return self.type is not None


def _breaking_notes(lines: list[str]) -> tuple[str, ...]:
    """Collect ``BREAKING CHANGE`` footer values, including continuation lines."""
    notes: list[str] = []
    current: list[str] | None = None
    for line in lines:
        match = _BREAKING_FOOTER_RE.match(line)
        if match:
            if current is not None:
                notes.append(" ".join(current))
            current = [match.group("value").strip()]
        elif current is not None and line.strip() and not _FOOTER_TOKEN_RE.match(line):
            current.append(line.strip())
        elif current is not None:
            notes.append(" ".join(current))
            current = None
    if current is not None:
        notes.append(" ".join(current))
    return tuple(note for note in notes if note)


def parse_commit(message: str) -> ParsedCommit:
    """Parse one commit message into a :class:`ParsedCommit`."""
    lines = message.strip().splitlines() or [""]
    header = lines[0].strip()
    match = _HEADER_RE.match(header)
    if not match:
        return ParsedCommit(subject=header)
    scope = (match.group("scope") or "").strip() or None
    notes = _breaking_notes(lines[1:])
    return ParsedCommit(
        subject=match.group("subject").strip(),
        type=match.group("type").lower(),
        scope=scope,
        breaking=bool(match.group("bang")) or bool(notes),
        breaking_notes=notes,
    )


def _parse_all(commits: Iterable[str | ParsedCommit]) -> list[ParsedCommit]:
    return [c if isinstance(c, ParsedCommit) else parse_commit(c) for c in commits]


def bump_level(commits: Iterable[str | ParsedCommit]) -> str | None:
    """Return ``"major"``, ``"minor"``, ``"patch"`` or ``None`` (no release).

    This is the bump implied by the commits for a stable (``>= 1.0.0``)
    version; :func:`next_version` adjusts it for ``0.x`` versions.
    """
    level = -1
    for commit in _parse_all(commits):
        if commit.breaking:
            level = max(level, 2)
        elif commit.type == "feat":
            level = max(level, 1)
        elif commit.type == "fix":
            level = max(level, 0)
    return _LEVELS[level] if level >= 0 else None


def next_version(base_version: str, commits: Iterable[str | ParsedCommit]) -> str:
    """Compute the next ``MAJOR.MINOR.PATCH`` version after ``base_version``."""
    match = _VERSION_RE.match(base_version.strip())
    if not match:
        raise ValueError(f"invalid base version: {base_version!r}")
    major, minor, patch = (int(part) for part in match.groups())
    level = bump_level(commits)
    if major == 0 and level is not None:
        level = "minor" if level == "major" else "patch"
    if level == "major":
        return f"{major + 1}.0.0"
    if level == "minor":
        return f"{major}.{minor + 1}.0"
    if level == "patch":
        return f"{major}.{minor}.{patch + 1}"
    return f"{major}.{minor}.{patch}"


def _sort_key(commit: ParsedCommit) -> tuple[bool, str, str, str]:
    return (commit.scope is not None, commit.scope or "", commit.subject.lower(), commit.subject)


def _entry(commit: ParsedCommit) -> str:
    if commit.scope:
        return f"- **{commit.scope}:** {commit.subject}"
    return f"- {commit.subject}"


def _other_entry(commit: ParsedCommit) -> str:
    if not commit.conventional:
        return f"- {commit.subject}"
    scope = f"({commit.scope})" if commit.scope else ""
    return f"- {commit.type}{scope}: {commit.subject}"


def _other_sort_key(commit: ParsedCommit) -> tuple[str, bool, str, str, str]:
    return (commit.type or "~", *_sort_key(commit))


def render_release_notes(version: str, commits: Iterable[str | ParsedCommit]) -> str:
    """Render grouped Markdown release notes for ``version``."""
    parsed = _parse_all(commits)
    breaking = sorted((c for c in parsed if c.breaking), key=_sort_key)
    features = sorted((c for c in parsed if not c.breaking and c.type == "feat"), key=_sort_key)
    fixes = sorted((c for c in parsed if not c.breaking and c.type == "fix"), key=_sort_key)
    others = sorted(
        (c for c in parsed if not c.breaking and c.type not in ("feat", "fix")),
        key=_other_sort_key,
    )

    lines = [f"## {version}"]
    if breaking:
        lines += ["", "### Breaking Changes", ""]
        for commit in breaking:
            lines.append(_entry(commit))
            lines.extend(f"  - {note}" for note in commit.breaking_notes)
    for title, group in (("Features", features), ("Bug Fixes", fixes)):
        if group:
            lines += ["", f"### {title}", ""]
            lines.extend(_entry(commit) for commit in group)
    if others:
        lines += ["", "### Other Changes", ""]
        lines.extend(_other_entry(commit) for commit in others)
    if not parsed:
        lines += ["", "_No changes._"]
    return "\n".join(lines) + "\n"


def build_release(base_version: str, commits: Iterable[str | ParsedCommit]) -> tuple[str, str]:
    """Return ``(next_version, release_notes)`` for the given commits."""
    parsed = _parse_all(commits)
    version = next_version(base_version, parsed)
    return version, render_release_notes(version, parsed)
