"""Conventional Commits parser and deterministic SemVer changelog builder.

``parse_commit`` splits a commit message following the `Conventional Commits
<https://www.conventionalcommits.org/>`_ convention into its type, optional
scope, breaking marker (``!`` or a ``BREAKING CHANGE:`` / ``BREAKING-CHANGE:``
footer) and subject.  Messages that do not follow the convention are kept as
non-conventional commits instead of being rejected.

``next_version`` derives the next semantic version from a base version and a
list of commits:

- ``>= 1.0.0``: a breaking change bumps major, ``feat`` bumps minor and
  ``fix``/``perf`` bump patch;
- ``0.x.y`` (pre-1.0): a breaking change bumps minor, while ``feat``,
  ``fix`` and ``perf`` bump patch, so nothing ever jumps to ``1.0.0``
  implicitly;
- any other commit (``docs``, ``chore``, non-conventional, ...) does not
  trigger a release and leaves the version unchanged.

``render_release_notes`` renders grouped Markdown with the sections ordered
Breaking Changes, Features, Bug Fixes, Other Changes.  Entries inside a
section are sorted by scope and subject so the output does not depend on the
order of the input commits.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass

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
    r"(?P<bang>!)?: (?P<subject>.*\S)\s*$"
)
_BREAKING_FOOTER_RE = re.compile(r"^BREAKING[ -]CHANGE: ?(?P<text>.*)$")
_FOOTER_TOKEN_RE = re.compile(r"^(?:[A-Za-z][A-Za-z0-9-]*|BREAKING CHANGE)(?:: | #)")
_VERSION_RE = re.compile(
    r"^v?(?P<major>0|[1-9]\d*)\.(?P<minor>0|[1-9]\d*)\.(?P<patch>0|[1-9]\d*)$"
)

_FEATURE_TYPES = frozenset({"feat"})
_FIX_TYPES = frozenset({"fix", "perf"})
_LEVELS = ("patch", "minor", "major")


@dataclass(frozen=True)
class Commit:
    """A parsed commit message.

    ``type`` and ``scope`` are ``None`` for non-conventional commits, whose
    ``subject`` is the first line of the message.  ``breaking_notes`` holds
    the descriptions given in ``BREAKING CHANGE`` footers, in message order.
    """

    header: str
    subject: str
    type: str | None = None
    scope: str | None = None
    breaking: bool = False
    breaking_notes: tuple[str, ...] = ()

    @property
    def conventional(self) -> bool:
        return self.type is not None


def _breaking_notes(lines: list[str]) -> tuple[str, ...]:
    """Collect ``BREAKING CHANGE`` footer texts, including continuation lines."""
    notes: list[str] = []
    current: list[str] | None = None
    for line in lines:
        match = _BREAKING_FOOTER_RE.match(line)
        if match:
            if current is not None:
                notes.append(" ".join(current).strip())
            current = [match.group("text").strip()]
        elif current is not None:
            if not line.strip() or _FOOTER_TOKEN_RE.match(line):
                notes.append(" ".join(current).strip())
                current = None
            else:
                current.append(line.strip())
    if current is not None:
        notes.append(" ".join(current).strip())
    return tuple(notes)


def parse_commit(message: str) -> Commit:
    """Parse one commit message; raise ``ValueError`` if it is empty."""
    lines = message.strip().splitlines()
    if not lines:
        raise ValueError("commit message is empty")
    header = lines[0].strip()
    match = _HEADER_RE.match(header)
    if match is None:
        return Commit(header=header, subject=header)

    scope = (match.group("scope") or "").strip() or None
    notes = _breaking_notes(lines[1:])
    return Commit(
        header=header,
        subject=match.group("subject").strip(),
        type=match.group("type").lower(),
        scope=scope,
        breaking=bool(match.group("bang")) or bool(notes),
        breaking_notes=notes,
    )


def bump_level(commits: Iterable[Commit]) -> str | None:
    """Return ``"major"``, ``"minor"``, ``"patch"`` or ``None`` (no release).

    This is the SemVer level implied by the commits, before the pre-1.0
    adjustment applied by :func:`next_version`.
    """
    level = -1
    for commit in commits:
        if commit.breaking:
            return "major"
        if commit.type in _FEATURE_TYPES:
            level = max(level, _LEVELS.index("minor"))
        elif commit.type in _FIX_TYPES:
            level = max(level, _LEVELS.index("patch"))
    return _LEVELS[level] if level >= 0 else None


def next_version(base: str, commits: Iterable[Commit]) -> str:
    """Return the next ``MAJOR.MINOR.PATCH`` version after ``base``.

    ``base`` may carry a leading ``v``; the result never does.  Pre-release
    and build metadata are not supported and raise ``ValueError``.
    """
    match = _VERSION_RE.match(base.strip())
    if match is None:
        raise ValueError(f"invalid base version: {base!r}")
    major, minor, patch = (int(match.group(name)) for name in ("major", "minor", "patch"))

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


def _entry(commit: Commit) -> str:
    if commit.scope:
        return f"- **{commit.scope}:** {commit.subject}"
    return f"- {commit.subject}"


def _sort_key(commit: Commit) -> tuple[str, str, str]:
    return (commit.scope or "", commit.subject, commit.header)


def render_release_notes(version: str, commits: Iterable[Commit]) -> str:
    """Render Markdown release notes for ``version`` grouped by change kind.

    Every commit appears in exactly one section: breaking commits go to
    Breaking Changes (with their footer notes as nested bullets), the rest
    are grouped by type.  Empty sections are omitted.
    """
    breaking: list[Commit] = []
    features: list[Commit] = []
    fixes: list[Commit] = []
    other: list[Commit] = []
    for commit in commits:
        if commit.breaking:
            breaking.append(commit)
        elif commit.type in _FEATURE_TYPES:
            features.append(commit)
        elif commit.type in _FIX_TYPES:
            fixes.append(commit)
        else:
            other.append(commit)

    out = [f"## {version}"]
    sections = (
        ("Breaking Changes", breaking),
        ("Features", features),
        ("Bug Fixes", fixes),
        ("Other Changes", other),
    )
    for title, group in sections:
        if not group:
            continue
        out.extend(["", f"### {title}", ""])
        for commit in sorted(group, key=_sort_key):
            if group is other:
                # Keep the type visible: "docs: ...", "chore(ci): ...".
                out.append(f"- {commit.header}")
            else:
                out.append(_entry(commit))
            out.extend(f"  - {note}" for note in commit.breaking_notes if note)
    if len(out) == 1:
        out.extend(["", "_No changes._"])
    return "\n".join(out) + "\n"
