"""Parse Conventional Commits and build SemVer release notes.

Pure standard library.  :func:`parse_commit` turns a raw commit message into a
:class:`Commit`; :func:`next_version` computes the next SemVer version from a
base version and a list of commits; :func:`render_release_notes` renders
grouped Markdown; :func:`build_release` does all three at once.

Bump rules:

- a breaking change (``!`` after the type/scope, or a ``BREAKING CHANGE:`` /
  ``BREAKING-CHANGE:`` footer) bumps major;
- a ``feat`` commit bumps minor;
- a ``fix`` commit bumps patch;
- any other commit, conventional or not, does not bump the version.

Before 1.0.0 the public API is unstable, so every level shifts down by one:
a breaking change bumps minor and a ``feat`` bumps patch (``fix`` stays patch).

Release notes list sections in :data:`SECTIONS` order and omit empty ones.
Entries within a section are sorted by scope (unscoped first), then subject,
so the output does not depend on commit order.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

__all__ = [
    "SECTIONS",
    "Commit",
    "build_release",
    "bump_level",
    "next_version",
    "parse_commit",
    "parse_version",
    "render_release_notes",
]

#: Release-note section titles, in render order.
SECTIONS: tuple[str, ...] = ("Breaking Changes", "Features", "Bug Fixes", "Other Changes")

_HEADER_RE = re.compile(
    r"^(?P<type>[A-Za-z]+)"
    r"(?:\((?P<scope>[^()\s][^()]*)\))?"
    r"(?P<bang>!)?"
    r": (?P<subject>\S.*)$"
)
_BREAKING_FOOTER_RE = re.compile(r"^BREAKING[ -]CHANGE: *(?P<note>.*)$")
_VERSION_RE = re.compile(r"^v?(?P<major>0|[1-9]\d*)\.(?P<minor>0|[1-9]\d*)\.(?P<patch>0|[1-9]\d*)$")
_LEVELS: tuple[str, ...] = ("patch", "minor", "major")


@dataclass(frozen=True)
class Commit:
    """One parsed commit message.

    ``type`` is ``None`` for non-conventional commits, whose ``subject`` is the
    whole first line.  ``breaking_note`` holds the ``BREAKING CHANGE`` footer
    text, if any.
    """

    type: str | None
    scope: str | None
    subject: str
    breaking: bool = False
    breaking_note: str | None = None

    @property
    def conventional(self) -> bool:
        return self.type is not None


def parse_commit(message: str) -> Commit:
    """Parse a raw commit message into a :class:`Commit`."""
    lines = message.strip().splitlines()
    header = lines[0].strip() if lines else ""
    match = _HEADER_RE.match(header)
    if match is None:
        return Commit(type=None, scope=None, subject=header)

    footers = (_BREAKING_FOOTER_RE.match(line.strip()) for line in lines[1:])
    footer = next((f for f in footers if f is not None), None)
    scope = match.group("scope")
    return Commit(
        type=match.group("type").lower(),
        scope=scope.strip() if scope else None,
        subject=match.group("subject").strip(),
        breaking=bool(match.group("bang")) or footer is not None,
        breaking_note=(footer.group("note").strip() or None) if footer else None,
    )


def parse_version(version: str) -> tuple[int, int, int]:
    """Parse ``MAJOR.MINOR.PATCH`` (optionally prefixed with ``v``)."""
    match = _VERSION_RE.match(version.strip())
    if match is None:
        raise ValueError(f"invalid SemVer version: {version!r}")
    return int(match.group("major")), int(match.group("minor")), int(match.group("patch"))


def _as_commits(commits: Iterable[str | Commit]) -> list[Commit]:
    return [c if isinstance(c, Commit) else parse_commit(c) for c in commits]


def bump_level(commits: Iterable[str | Commit]) -> str | None:
    """Return ``"major"``, ``"minor"``, ``"patch"`` or ``None`` for ``commits``.

    This is the level before applying pre-1.0 rules; see :func:`next_version`.
    """
    best = -1
    for commit in _as_commits(commits):
        if commit.breaking:
            level = "major"
        elif commit.type == "feat":
            level = "minor"
        elif commit.type == "fix":
            level = "patch"
        else:
            continue
        best = max(best, _LEVELS.index(level))
    return _LEVELS[best] if best >= 0 else None


def next_version(base: str, commits: Iterable[str | Commit]) -> str:
    """Return the version following ``base`` after ``commits``.

    Returns ``base`` normalised (without a ``v`` prefix) when nothing bumps.
    """
    major, minor, patch = parse_version(base)
    level = bump_level(commits)
    if level is not None and major == 0:
        level = "minor" if level == "major" else "patch"
    if level == "major":
        return f"{major + 1}.0.0"
    if level == "minor":
        return f"{major}.{minor + 1}.0"
    if level == "patch":
        return f"{major}.{minor}.{patch + 1}"
    return f"{major}.{minor}.{patch}"


def _section(commit: Commit) -> str:
    if commit.breaking:
        return "Breaking Changes"
    if commit.type == "feat":
        return "Features"
    if commit.type == "fix":
        return "Bug Fixes"
    return "Other Changes"


def _entry(commit: Commit) -> str:
    text = f"**{commit.scope}:** {commit.subject}" if commit.scope else commit.subject
    if commit.breaking_note and commit.breaking_note != commit.subject:
        text += f"\n  - {commit.breaking_note}"
    return f"- {text}"


def _sort_key(commit: Commit) -> tuple[bool, str, str, str]:
    return (commit.scope is not None, commit.scope or "", commit.subject.lower(), commit.subject)


def render_release_notes(version: str, commits: Iterable[str | Commit]) -> str:
    """Render grouped Markdown release notes for ``version``."""
    grouped: dict[str, list[Commit]] = {title: [] for title in SECTIONS}
    for commit in _as_commits(commits):
        if commit.subject:
            grouped[_section(commit)].append(commit)

    parts = [f"## {version}"]
    for title in SECTIONS:
        entries = sorted(grouped[title], key=_sort_key)
        if entries:
            parts.append(f"### {title}\n\n" + "\n".join(_entry(c) for c in entries))
    if len(parts) == 1:
        parts.append("_No changes._")
    return "\n\n".join(parts) + "\n"


def build_release(base: str, messages: Sequence[str | Commit]) -> tuple[str, str]:
    """Return ``(next_version, release_notes)`` for ``messages`` after ``base``."""
    commits = _as_commits(messages)
    version = next_version(base, commits)
    return version, render_release_notes(version, commits)
