"""Conventional Commits parser and deterministic SemVer changelog builder.

``parse_commit`` splits a commit message into its `Conventional Commits
<https://www.conventionalcommits.org/>`_ parts: type, optional scope,
breaking ``!`` marker, subject and ``BREAKING CHANGE`` footers.  Messages
whose header does not follow the convention are kept as non-conventional
commits so they can still be listed in release notes.

``next_version`` computes the next ``MAJOR.MINOR.PATCH`` version from a base
version and a list of commits:

- ``>= 1.0.0``: breaking change -> major, ``feat`` -> minor, ``fix`` -> patch;
- ``0.x.y`` (pre-1.0, the public API is not yet stable): breaking change ->
  minor, ``feat`` or ``fix`` -> patch.

Any other commit (``chore``, ``docs``, non-conventional messages, ...) does
not trigger a release, so the base version is returned unchanged.

``render_release_notes`` produces grouped Markdown ordered as Breaking
Changes, Features, Bug Fixes and Other Changes.  Entries inside a group are
sorted by scope and text, so the output does not depend on commit order.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable, Optional, Sequence

__all__ = [
    "Commit",
    "bump_level",
    "next_version",
    "parse_commit",
    "render_release_notes",
]

_HEADER_RE = re.compile(
    r"^(?P<type>[A-Za-z][A-Za-z0-9-]*)"
    r"(?:\((?P<scope>[^()\r\n]*)\))?"
    r"(?P<bang>!)?: (?P<subject>.*\S.*)$"
)
_BREAKING_FOOTER_RE = re.compile(r"^BREAKING[ -]CHANGE: ?(?P<text>.*)$")
_FOOTER_TOKEN_RE = re.compile(r"^[A-Za-z][A-Za-z0-9-]*(?:: | #)")
_VERSION_RE = re.compile(
    r"^v?(?P<major>0|[1-9]\d*)\.(?P<minor>0|[1-9]\d*)\.(?P<patch>0|[1-9]\d*)$"
)

_LEVELS = ("patch", "minor", "major")


@dataclass(frozen=True)
class Commit:
    """A parsed commit message.

    ``type`` and ``scope`` are ``None`` for non-conventional commits, whose
    ``subject`` is the first line of the message.
    """

    type: Optional[str]
    scope: Optional[str]
    subject: str
    breaking: bool = False
    breaking_notes: tuple[str, ...] = ()

    @property
    def conventional(self) -> bool:
        return self.type is not None


def parse_commit(message: str) -> Commit:
    """Parse a commit message into a :class:`Commit`."""
    lines = message.strip().splitlines()
    header = lines[0].strip() if lines else ""
    match = _HEADER_RE.match(header)
    if match is None:
        return Commit(type=None, scope=None, subject=header)

    scope = (match.group("scope") or "").strip() or None
    notes = _breaking_notes(lines[1:])
    return Commit(
        type=match.group("type").lower(),
        scope=scope,
        subject=match.group("subject").strip(),
        breaking=bool(match.group("bang")) or bool(notes),
        breaking_notes=notes,
    )


def _breaking_notes(body_lines: Sequence[str]) -> tuple[str, ...]:
    """Collect ``BREAKING CHANGE`` footer values, joining continuation lines."""
    notes: list[list[str]] = []
    current: Optional[list[str]] = None
    for line in body_lines:
        footer = _BREAKING_FOOTER_RE.match(line)
        if footer is not None:
            current = [footer.group("text").strip()]
            notes.append(current)
        elif _FOOTER_TOKEN_RE.match(line):
            current = None
        elif current is not None:
            current.append(line.strip())
    joined = (" ".join(part for part in note if part) for note in notes)
    return tuple(text for text in joined if text)


def bump_level(commits: Iterable[Commit]) -> Optional[str]:
    """Return ``"major"``, ``"minor"``, ``"patch"`` or ``None`` (no release).

    This is the stable (``>= 1.0.0``) level; ``next_version`` applies the
    pre-1.0 downgrade.
    """
    best = -1
    for commit in commits:
        if commit.breaking:
            return "major"
        if commit.type == "feat":
            best = max(best, _LEVELS.index("minor"))
        elif commit.type == "fix":
            best = max(best, _LEVELS.index("patch"))
    return _LEVELS[best] if best >= 0 else None


def next_version(base: str, commits: Iterable[Commit]) -> str:
    """Return the next version after ``base`` for ``commits``.

    ``base`` is ``MAJOR.MINOR.PATCH`` with an optional ``v`` prefix; the
    result never has the prefix.  Raises :class:`ValueError` for any other
    version format.
    """
    match = _VERSION_RE.match(base.strip())
    if match is None:
        raise ValueError(f"invalid base version: {base!r}")
    major, minor, patch = (int(match.group(name)) for name in ("major", "minor", "patch"))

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


def _entry(scope: Optional[str], text: str) -> tuple[str, str]:
    return (scope or "", f"- **{scope}:** {text}" if scope else f"- {text}")


def render_release_notes(
    version: str, commits: Iterable[Commit], date: Optional[str] = None
) -> str:
    """Render grouped Markdown release notes for ``version``.

    Empty groups are omitted.  ``date`` (e.g. ``"2026-12-24"``) is appended
    to the heading when given.
    """
    breaking: list[tuple[str, str]] = []
    features: list[tuple[str, str]] = []
    fixes: list[tuple[str, str]] = []
    other: list[tuple[str, str]] = []
    for commit in commits:
        if commit.breaking:
            for note in commit.breaking_notes or (commit.subject,):
                breaking.append(_entry(commit.scope, note))
        entry = _entry(commit.scope, commit.subject)
        if commit.type == "feat":
            features.append(entry)
        elif commit.type == "fix":
            fixes.append(entry)
        else:
            other.append(entry)

    heading = f"## {version}" + (f" ({date})" if date else "")
    lines = [heading]
    groups = (
        ("Breaking Changes", breaking),
        ("Features", features),
        ("Bug Fixes", fixes),
        ("Other Changes", other),
    )
    for title, entries in groups:
        if entries:
            lines += ["", f"### {title}", ""]
            lines += [text for _, text in sorted(entries)]
    if len(lines) == 1:
        lines += ["", "_No changes._"]
    return "\n".join(lines) + "\n"
