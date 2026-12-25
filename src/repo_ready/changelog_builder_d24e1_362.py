"""Parse Conventional Commits and build SemVer bumps and Markdown release notes.

Pure standard library.

- ``parse_commit`` turns a commit message into a ``Commit``: type, optional
  scope, subject, and whether it is breaking (``!`` after the type/scope or a
  ``BREAKING CHANGE:`` / ``BREAKING-CHANGE:`` footer). Messages that do not
  follow the ``type(scope)!: subject`` header are kept as non-conventional
  commits so they still show up under "Other Changes".
- ``bump_level`` / ``next_version`` compute the release bump. From 1.0.0 on:
  breaking -> major, ``feat`` -> minor, ``fix``/``perf`` -> patch. Before
  1.0.0 (``0.y.z``) the minor number acts as the major one: breaking -> minor,
  ``feat``/``fix``/``perf`` -> patch. Other commits do not trigger a release.
- ``render_release_notes`` renders grouped Markdown in a fixed section order
  (Breaking Changes, Features, Bug Fixes, Other Changes). Entries are sorted
  within each section so the output does not depend on commit order.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable

__all__ = [
    "Commit",
    "bump_level",
    "next_version",
    "parse_commit",
    "parse_version",
    "render_release_notes",
]

_HEADER_RE = re.compile(
    r"^(?P<type>[A-Za-z]+)(?:\((?P<scope>[^()\s]+)\))?(?P<bang>!)?: (?P<subject>\S.*)$"
)
_BREAKING_FOOTER_RE = re.compile(r"^BREAKING[ -]CHANGE: ?(?P<note>.*)$")
_FOOTER_RE = re.compile(r"^(?:[A-Za-z-]+|BREAKING CHANGE)(?:: | #)")
_VERSION_RE = re.compile(r"^(?P<prefix>v?)(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)$")

_PATCH_TYPES = frozenset({"fix", "perf"})
_LEVELS = ("patch", "minor", "major")


@dataclass(frozen=True)
class Commit:
    subject: str
    type: str | None = None
    scope: str | None = None
    breaking: bool = False
    breaking_note: str | None = None

    @property
    def conventional(self) -> bool:
        return self.type is not None


def _breaking_note(body_lines: list[str]) -> str | None:
    """Return the ``BREAKING CHANGE`` footer text, joining continuation lines."""
    for index, line in enumerate(body_lines):
        match = _BREAKING_FOOTER_RE.match(line)
        if match is None:
            continue
        parts = [match.group("note").strip()]
        for follow in body_lines[index + 1 :]:
            if not follow.strip() or _FOOTER_RE.match(follow):
                break
            parts.append(follow.strip())
        return " ".join(part for part in parts if part)
    return None


def parse_commit(message: str) -> Commit:
    """Parse one commit message into a ``Commit``."""
    lines = message.strip().splitlines()
    header = lines[0].strip() if lines else ""
    match = _HEADER_RE.match(header)
    if match is None:
        return Commit(subject=header)
    note = _breaking_note(lines[1:])
    return Commit(
        subject=match.group("subject").strip(),
        type=match.group("type").lower(),
        scope=match.group("scope"),
        breaking=bool(match.group("bang")) or note is not None,
        breaking_note=note or None,
    )


def parse_version(version: str) -> tuple[int, int, int]:
    """Return ``(major, minor, patch)`` for ``X.Y.Z`` or ``vX.Y.Z``."""
    match = _VERSION_RE.match(version.strip())
    if match is None:
        raise ValueError(f"invalid semantic version: {version!r}")
    major, minor, patch = (int(part) for part in match.groups()[1:])
    return major, minor, patch


def bump_level(commits: Iterable[Commit], *, pre_1_0: bool = False) -> str | None:
    """Return ``"major"``, ``"minor"``, ``"patch"`` or ``None`` for ``commits``."""
    level = -1
    for commit in commits:
        if commit.breaking:
            level = max(level, 1 if pre_1_0 else 2)
        elif commit.type == "feat":
            level = max(level, 0 if pre_1_0 else 1)
        elif commit.type in _PATCH_TYPES:
            level = max(level, 0)
    return _LEVELS[level] if level >= 0 else None


def next_version(base: str, commits: Iterable[Commit | str]) -> str:
    """Return the next version after ``base``, keeping an optional ``v`` prefix.

    Returns ``base`` unchanged when no commit warrants a release.
    """
    major, minor, patch = parse_version(base)
    prefix = "v" if base.strip().startswith("v") else ""
    parsed = [c if isinstance(c, Commit) else parse_commit(c) for c in commits]
    level = bump_level(parsed, pre_1_0=major == 0)
    if level == "major":
        major, minor, patch = major + 1, 0, 0
    elif level == "minor":
        minor, patch = minor + 1, 0
    elif level == "patch":
        patch += 1
    return f"{prefix}{major}.{minor}.{patch}"


def _entry(commit: Commit, text: str, with_type: bool = False) -> str:
    label = f"**{commit.scope}:** " if commit.scope else ""
    kind = f"{commit.type}: " if with_type and commit.type else ""
    return f"- {kind}{label}{text}"


def _sort_key(commit: Commit) -> tuple[str, str, str]:
    return (commit.type or "", commit.scope or "", commit.subject)


def render_release_notes(version: str, commits: Iterable[Commit | str]) -> str:
    """Render grouped Markdown release notes for ``version``."""
    parsed = sorted(
        (c if isinstance(c, Commit) else parse_commit(c) for c in commits),
        key=_sort_key,
    )
    breaking = [_entry(c, c.breaking_note or c.subject) for c in parsed if c.breaking]
    features = [_entry(c, c.subject) for c in parsed if not c.breaking and c.type == "feat"]
    fixes = [_entry(c, c.subject) for c in parsed if not c.breaking and c.type == "fix"]
    other = [
        _entry(c, c.subject, with_type=True)
        for c in parsed
        if not c.breaking and c.type not in ("feat", "fix")
    ]
    sections = (
        ("Breaking Changes", breaking),
        ("Features", features),
        ("Bug Fixes", fixes),
        ("Other Changes", other),
    )
    out = [f"## {version}", ""]
    for title, entries in sections:
        if entries:
            out.extend([f"### {title}", "", *entries, ""])
    if len(out) == 2:
        out.extend(["No changes.", ""])
    return "\n".join(out)
