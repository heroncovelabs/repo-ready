"""Conventional Commits parser and deterministic SemVer changelog builder.

Pure standard library.

- ``parse_commit`` turns a commit message into a ``Commit``: type, optional
  scope, breaking marker (``!`` in the header or a ``BREAKING CHANGE:`` /
  ``BREAKING-CHANGE:`` footer) and subject. Messages whose header does not
  follow ``type(scope)!: subject`` are kept as non-conventional commits.
- ``bump_level`` / ``next_version`` compute the next ``MAJOR.MINOR.PATCH``
  version from a base version and a list of commits:

  * ``>= 1.0.0``: breaking -> major, ``feat`` -> minor, ``fix``/``perf`` -> patch.
  * ``0.x`` (pre-1.0): breaking -> minor, ``feat``/``fix``/``perf`` -> patch;
    a 0.x line never jumps to 1.0.0 automatically.
  * Any other commit (``docs``, ``chore``, non-conventional, ...) does not
    trigger a release; the base version is returned unchanged.

- ``render_release_notes`` renders grouped Markdown in the fixed order
  Breaking Changes, Features, Bug Fixes, Other Changes. Entries within a
  group are sorted, so the output does not depend on commit order.
- ``build_release`` ties it all together from raw commit messages.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable, Sequence

__all__ = [
    "Commit",
    "Release",
    "build_release",
    "bump_level",
    "next_version",
    "parse_commit",
    "render_release_notes",
]

_HEADER_RE = re.compile(
    r"^(?P<type>[A-Za-z][A-Za-z0-9-]*)"
    r"(?:\((?P<scope>[^()\s][^()]*)\))?"
    r"(?P<bang>!)?: (?P<subject>\S.*)$"
)
_FOOTER_RE = re.compile(r"^(?P<token>BREAKING[ -]CHANGE|[A-Za-z][A-Za-z0-9-]*)(?:: | #)(?P<value>.*)$")
_VERSION_RE = re.compile(r"^(?P<prefix>v?)(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)$")

_PATCH_TYPES = frozenset({"fix", "perf"})
_BUMP_RANK = {None: 0, "patch": 1, "minor": 2, "major": 3}

_GROUPS = (
    ("breaking", "Breaking Changes"),
    ("features", "Features"),
    ("fixes", "Bug Fixes"),
    ("other", "Other Changes"),
)


@dataclass(frozen=True)
class Commit:
    """A parsed commit message."""

    subject: str
    type: str | None = None
    scope: str | None = None
    breaking: bool = False
    breaking_note: str | None = None

    @property
    def conventional(self) -> bool:
        return self.type is not None


@dataclass(frozen=True)
class Release:
    """Result of ``build_release``."""

    version: str
    bump: str | None
    notes: str


def _parse_breaking_footer(body_lines: Sequence[str]) -> str | None:
    """Return the ``BREAKING CHANGE`` footer text, or ``None`` if absent."""
    note: list[str] | None = None
    for line in body_lines:
        match = _FOOTER_RE.match(line)
        if note is None:
            if match and match.group("token") in ("BREAKING CHANGE", "BREAKING-CHANGE"):
                note = [match.group("value").strip()]
            continue
        if match or not line.strip():
            break
        note.append(line.strip())
    if note is None:
        return None
    return " ".join(part for part in note if part)


def parse_commit(message: str) -> Commit:
    """Parse a commit message according to Conventional Commits 1.0.0."""
    lines = message.strip().splitlines()
    header = lines[0].strip() if lines else ""
    match = _HEADER_RE.match(header)
    if match is None:
        return Commit(subject=header)

    note = _parse_breaking_footer(lines[1:])
    scope = match.group("scope")
    return Commit(
        subject=match.group("subject").strip(),
        type=match.group("type").lower(),
        scope=scope.strip() if scope else None,
        breaking=bool(match.group("bang")) or note is not None,
        breaking_note=note or None,
    )


def _parse_version(version: str) -> tuple[str, int, int, int]:
    match = _VERSION_RE.match(version)
    if match is None:
        raise ValueError(f"invalid version {version!r}; expected MAJOR.MINOR.PATCH")
    prefix, major, minor, patch = match.groups()
    return prefix, int(major), int(minor), int(patch)


def bump_level(commits: Iterable[Commit], base_version: str = "1.0.0") -> str | None:
    """Return ``"major"``, ``"minor"``, ``"patch"`` or ``None`` for ``commits``."""
    _, major, _, _ = _parse_version(base_version)
    pre_1_0 = major == 0
    level: str | None = None
    for commit in commits:
        if commit.breaking:
            candidate = "minor" if pre_1_0 else "major"
        elif commit.type == "feat":
            candidate = "patch" if pre_1_0 else "minor"
        elif commit.type in _PATCH_TYPES:
            candidate = "patch"
        else:
            continue
        if _BUMP_RANK[candidate] > _BUMP_RANK[level]:
            level = candidate
    return level


def next_version(base_version: str, commits: Iterable[Commit]) -> str:
    """Return the version following ``base_version`` given ``commits``."""
    prefix, major, minor, patch = _parse_version(base_version)
    level = bump_level(commits, base_version)
    if level == "major":
        major, minor, patch = major + 1, 0, 0
    elif level == "minor":
        minor, patch = minor + 1, 0
    elif level == "patch":
        patch += 1
    return f"{prefix}{major}.{minor}.{patch}"


def _group_of(commit: Commit) -> str:
    if commit.breaking:
        return "breaking"
    if commit.type == "feat":
        return "features"
    if commit.type == "fix":
        return "fixes"
    return "other"


def _entry(commit: Commit, group: str) -> str:
    text = commit.subject
    if commit.scope:
        text = f"**{commit.scope}:** {text}"
    if group == "other" and commit.conventional:
        text = f"{commit.type}: {text}"
    if group == "breaking" and commit.breaking_note:
        text = f"{text}\n  {commit.breaking_note}"
    return f"- {text}"


def render_release_notes(version: str, commits: Iterable[Commit], date: str | None = None) -> str:
    """Render grouped Markdown release notes for ``version``."""
    grouped: dict[str, list[Commit]] = {key: [] for key, _ in _GROUPS}
    for commit in commits:
        grouped[_group_of(commit)].append(commit)

    title = f"## {version}" + (f" - {date}" if date else "")
    sections = [title]
    for key, heading in _GROUPS:
        entries = sorted(_entry(commit, key) for commit in grouped[key])
        if entries:
            sections.append(f"### {heading}\n\n" + "\n".join(entries))
    if len(sections) == 1:
        sections.append("No notable changes.")
    return "\n\n".join(sections) + "\n"


def build_release(base_version: str, messages: Iterable[str], date: str | None = None) -> Release:
    """Parse ``messages`` and return the next version with its release notes."""
    commits = [parse_commit(message) for message in messages]
    version = next_version(base_version, commits)
    return Release(
        version=version,
        bump=bump_level(commits, base_version),
        notes=render_release_notes(version, commits, date),
    )
