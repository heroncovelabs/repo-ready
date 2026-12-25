"""Conventional Commits parser and deterministic SemVer release builder.

``parse_commit`` splits a commit message following the `Conventional Commits
<https://www.conventionalcommits.org/>`_ specification into its type,
optional scope, breaking-change marker (``!`` in the header or a
``BREAKING CHANGE:`` / ``BREAKING-CHANGE:`` footer) and subject.  Messages
whose header does not follow the convention are still returned, flagged as
non-conventional, so no commit is silently dropped.

``bump_level`` and ``next_version`` derive the next semantic version:

- for ``>= 1.0.0``: breaking change -> major, ``feat`` -> minor,
  ``fix``/``perf`` -> patch;
- for ``0.x`` (pre-1.0, where the public API is not yet stable): breaking
  change -> minor, ``feat``/``fix``/``perf`` -> patch;
- any other commit (``docs``, ``chore``, non-conventional, ...) does not
  trigger a release, so the base version is returned unchanged.

``render_release_notes`` produces Markdown grouped into *Breaking Changes*,
*Features*, *Bug Fixes* and *Other Changes* (in that order).  Each commit
appears in exactly one section and entries are sorted by scope and subject,
so the output does not depend on the order of the input commits.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass

__all__ = [
    "ConventionalCommit",
    "Release",
    "build_release",
    "bump_level",
    "next_version",
    "parse_commit",
    "render_release_notes",
]

_HEADER_RE = re.compile(
    r"^(?P<type>[A-Za-z][A-Za-z0-9-]*)"
    r"(?:\((?P<scope>[^()\r\n]*[^()\s][^()\r\n]*)\))?"
    r"(?P<bang>!)?: +(?P<subject>\S.*?)\s*$"
)
_BREAKING_FOOTER_RE = re.compile(r"^BREAKING[ -]CHANGE: *(?P<text>.*)$")
_FOOTER_TOKEN_RE = re.compile(r"^(?:BREAKING[ -]CHANGE|[A-Za-z0-9-]+)(?:: | #)")
_VERSION_RE = re.compile(
    r"^v?(?P<major>0|[1-9]\d*)\.(?P<minor>0|[1-9]\d*)\.(?P<patch>0|[1-9]\d*)$"
)

_PATCH_TYPES = frozenset({"fix", "perf"})
_BUMP_RANK = {"patch": 1, "minor": 2, "major": 3}


@dataclass(frozen=True)
class ConventionalCommit:
    """A parsed commit message.

    ``type`` is lower-cased and empty for non-conventional messages, whose
    ``subject`` is then the first line of the message verbatim.
    ``breaking_description`` holds the ``BREAKING CHANGE`` footer text, if any.
    """

    type: str
    scope: str | None
    subject: str
    breaking: bool = False
    breaking_description: str | None = None
    conventional: bool = True


@dataclass(frozen=True)
class Release:
    """The outcome of :func:`build_release`."""

    version: str
    bump: str | None
    notes: str


def parse_commit(message: str) -> ConventionalCommit:
    """Parse a single commit message (header, optional body and footers)."""
    lines = message.strip().splitlines()
    header = lines[0].strip() if lines else ""
    match = _HEADER_RE.match(header)
    if match is None:
        return ConventionalCommit(
            type="", scope=None, subject=header, conventional=False
        )

    breaking_description = _breaking_footer(lines[1:])
    scope = match.group("scope")
    return ConventionalCommit(
        type=match.group("type").lower(),
        scope=scope.strip() if scope is not None else None,
        subject=match.group("subject"),
        breaking=bool(match.group("bang")) or breaking_description is not None,
        breaking_description=breaking_description,
    )


def _breaking_footer(lines: list[str]) -> str | None:
    """Return the text of a ``BREAKING CHANGE`` footer, joining continuations."""
    for index, line in enumerate(lines):
        match = _BREAKING_FOOTER_RE.match(line)
        if match is None:
            continue
        parts = [match.group("text").strip()]
        for continuation in lines[index + 1 :]:
            if not continuation.strip() or _FOOTER_TOKEN_RE.match(continuation):
                break
            parts.append(continuation.strip())
        return " ".join(part for part in parts if part)
    return None


def _parse_all(
    commits: Iterable[str | ConventionalCommit],
) -> list[ConventionalCommit]:
    return [
        commit if isinstance(commit, ConventionalCommit) else parse_commit(commit)
        for commit in commits
    ]


def _parse_version(version: str) -> tuple[int, int, int]:
    match = _VERSION_RE.match(version.strip())
    if match is None:
        raise ValueError(
            f"invalid base version: {version!r} (expected MAJOR.MINOR.PATCH)"
        )
    return int(match["major"]), int(match["minor"]), int(match["patch"])


def _commit_bump(commit: ConventionalCommit, pre_1_0: bool) -> str | None:
    if commit.breaking:
        return "minor" if pre_1_0 else "major"
    if commit.type == "feat":
        return "patch" if pre_1_0 else "minor"
    if commit.type in _PATCH_TYPES:
        return "patch"
    return None


def bump_level(
    base_version: str, commits: Iterable[str | ConventionalCommit]
) -> str | None:
    """Return ``"major"``, ``"minor"``, ``"patch"`` or ``None`` (no release)."""
    pre_1_0 = _parse_version(base_version)[0] == 0
    bumps = [_commit_bump(commit, pre_1_0) for commit in _parse_all(commits)]
    return max(
        (bump for bump in bumps if bump is not None),
        key=_BUMP_RANK.__getitem__,
        default=None,
    )


def next_version(
    base_version: str, commits: Iterable[str | ConventionalCommit]
) -> str:
    """Compute the next version (without a ``v`` prefix) after ``commits``."""
    major, minor, patch = _parse_version(base_version)
    bump = bump_level(base_version, commits)
    if bump == "major":
        return f"{major + 1}.0.0"
    if bump == "minor":
        return f"{major}.{minor + 1}.0"
    if bump == "patch":
        return f"{major}.{minor}.{patch + 1}"
    return f"{major}.{minor}.{patch}"


def _sort_key(commit: ConventionalCommit) -> tuple[str, str, str]:
    return (commit.scope or "", commit.subject, commit.type)


def _entry(commit: ConventionalCommit) -> str:
    scope = f"**{commit.scope}:** " if commit.scope else ""
    return f"- {scope}{commit.subject}"


def _breaking_entry(commit: ConventionalCommit) -> str:
    entry = _entry(commit)
    if commit.breaking_description and commit.breaking_description != commit.subject:
        entry += f" — {commit.breaking_description}"
    return entry


def _other_entry(commit: ConventionalCommit) -> str:
    if not commit.conventional:
        return f"- {commit.subject}"
    scope = f"({commit.scope})" if commit.scope else ""
    return f"- {commit.type}{scope}: {commit.subject}"


def render_release_notes(
    version: str,
    commits: Iterable[str | ConventionalCommit],
    date: str | None = None,
) -> str:
    """Render grouped Markdown release notes for ``version``."""
    parsed = sorted(_parse_all(commits), key=_sort_key)
    breaking = [c for c in parsed if c.breaking]
    features = [c for c in parsed if not c.breaking and c.type == "feat"]
    fixes = [c for c in parsed if not c.breaking and c.type == "fix"]
    others = [c for c in parsed if not c.breaking and c.type not in {"feat", "fix"}]

    heading = f"## {version}" + (f" ({date})" if date else "")
    sections = [
        ("Breaking Changes", [_breaking_entry(c) for c in breaking]),
        ("Features", [_entry(c) for c in features]),
        ("Bug Fixes", [_entry(c) for c in fixes]),
        ("Other Changes", [_other_entry(c) for c in others]),
    ]
    blocks = [heading]
    for title, entries in sections:
        if entries:
            blocks.append(f"### {title}\n\n" + "\n".join(entries))
    if len(blocks) == 1:
        blocks.append("No changes.")
    return "\n\n".join(blocks) + "\n"


def build_release(
    base_version: str,
    commits: Iterable[str | ConventionalCommit],
    date: str | None = None,
) -> Release:
    """Compute the next version and its release notes in one step."""
    parsed = _parse_all(commits)
    version = next_version(base_version, parsed)
    return Release(
        version=version,
        bump=bump_level(base_version, parsed),
        notes=render_release_notes(version, parsed, date),
    )
