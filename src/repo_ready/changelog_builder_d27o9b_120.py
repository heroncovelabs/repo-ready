"""Conventional Commits parser and deterministic SemVer release-notes builder.

``parse_commit`` splits a commit message following the `Conventional Commits
<https://www.conventionalcommits.org/>`_ specification into its type,
optional scope, breaking marker (``!`` or a ``BREAKING CHANGE:`` /
``BREAKING-CHANGE:`` footer) and subject.  Messages whose header does not
match the convention are kept as non-conventional commits rather than
rejected.

``next_version`` derives the next semantic version from a base version and a
list of commits:

- a breaking change bumps the major version;
- a ``feat`` commit bumps the minor version;
- a ``fix`` or ``perf`` commit bumps the patch version;
- anything else leaves the version unchanged.

Before 1.0.0 (``0.y.z``) the public API is not considered stable, so a
breaking change bumps the minor version instead of jumping to 1.0.0.

``render_release_notes`` produces Markdown grouped as breaking changes,
features, bug fixes and other changes.  Entries keep the order in which the
commits were given, so the same input always yields the same output.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

__all__ = [
    "ConventionalCommit",
    "build_release",
    "bump_level",
    "next_version",
    "parse_commit",
    "render_release_notes",
]

_HEADER_RE = re.compile(
    r"^(?P<type>[A-Za-z][A-Za-z0-9-]*)"
    r"(?:\((?P<scope>[^()\r\n]+)\))?"
    r"(?P<bang>!)?"
    r":[ \t]+(?P<subject>\S.*)$"
)
_BREAKING_FOOTER_RE = re.compile(r"^BREAKING[ -]CHANGE:[ \t]*(?P<text>.*)$")
_FOOTER_TOKEN_RE = re.compile(
    r"^(?:[A-Za-z][A-Za-z0-9-]*:[ \t]|[A-Za-z][A-Za-z0-9-]* #)"
)
_VERSION_RE = re.compile(
    r"^v?(?P<major>0|[1-9]\d*)\.(?P<minor>0|[1-9]\d*)\.(?P<patch>0|[1-9]\d*)$"
)

_MAJOR, _MINOR, _PATCH = "major", "minor", "patch"
_LEVEL_RANK = {_PATCH: 1, _MINOR: 2, _MAJOR: 3}
_PATCH_TYPES = frozenset({"fix", "perf"})

_SECTION_TITLES = (
    "Breaking Changes",
    "Features",
    "Bug Fixes",
    "Other Changes",
)


@dataclass(frozen=True)
class ConventionalCommit:
    """A parsed commit message.

    ``type`` is lower-cased and ``scope`` is ``None`` when absent.  For a
    non-conventional message ``conventional`` is ``False``, ``type`` is an
    empty string and ``subject`` holds the first line of the message.
    ``breaking_description`` carries the text of a ``BREAKING CHANGE``
    footer, if any.
    """

    type: str
    scope: str | None
    subject: str
    breaking: bool = False
    breaking_description: str | None = None
    conventional: bool = True


def parse_commit(message: str) -> ConventionalCommit:
    """Parse a single commit message into a :class:`ConventionalCommit`."""
    lines = message.strip().splitlines()
    header = lines[0].strip() if lines else ""
    match = _HEADER_RE.match(header)
    if match is None:
        return ConventionalCommit(
            type="", scope=None, subject=header, conventional=False
        )

    scope = match.group("scope")
    description = _breaking_footer(lines[1:])
    return ConventionalCommit(
        type=match.group("type").lower(),
        scope=scope.strip() if scope else None,
        subject=match.group("subject").strip(),
        breaking=bool(match.group("bang")) or description is not None,
        breaking_description=description or None,
    )


def _breaking_footer(lines: Sequence[str]) -> str | None:
    """Return the ``BREAKING CHANGE`` footer text, or ``None`` if absent.

    The footer value continues over following lines until a blank line or
    the next footer token.  An empty value yields ``""`` (still breaking).
    """
    for index, line in enumerate(lines):
        match = _BREAKING_FOOTER_RE.match(line.strip())
        if match is None:
            continue
        parts = [match.group("text").strip()]
        for continuation in lines[index + 1 :]:
            stripped = continuation.strip()
            if not stripped or _FOOTER_TOKEN_RE.match(stripped):
                break
            parts.append(stripped)
        return " ".join(part for part in parts if part)
    return None


def _as_commits(
    commits: Iterable[str | ConventionalCommit],
) -> list[ConventionalCommit]:
    return [
        commit if isinstance(commit, ConventionalCommit) else parse_commit(commit)
        for commit in commits
    ]


def bump_level(commits: Iterable[str | ConventionalCommit]) -> str | None:
    """Return ``"major"``, ``"minor"``, ``"patch"`` or ``None`` for *commits*.

    This is the raw level implied by the commits, before pre-1.0 rules.
    """
    level: str | None = None
    for commit in _as_commits(commits):
        if commit.breaking:
            candidate: str | None = _MAJOR
        elif commit.type == "feat":
            candidate = _MINOR
        elif commit.type in _PATCH_TYPES:
            candidate = _PATCH
        else:
            candidate = None
        if candidate and (level is None or _LEVEL_RANK[candidate] > _LEVEL_RANK[level]):
            level = candidate
    return level


def next_version(base_version: str, commits: Iterable[str | ConventionalCommit]) -> str:
    """Return the next ``MAJOR.MINOR.PATCH`` version after *base_version*.

    *base_version* may carry a leading ``v``; the result never does.  Raises
    :class:`ValueError` if *base_version* is not a plain semantic version.
    """
    match = _VERSION_RE.match(base_version.strip())
    if match is None:
        raise ValueError(f"invalid base version: {base_version!r}")
    major, minor, patch = (
        int(match.group(name)) for name in ("major", "minor", "patch")
    )

    level = bump_level(commits)
    if level == _MAJOR and major == 0:
        level = _MINOR
    if level == _MAJOR:
        return f"{major + 1}.0.0"
    if level == _MINOR:
        return f"{major}.{minor + 1}.0"
    if level == _PATCH:
        return f"{major}.{minor}.{patch + 1}"
    return f"{major}.{minor}.{patch}"


def _entry(commit: ConventionalCommit, *, show_type: bool) -> str:
    if not commit.conventional:
        return f"- {commit.subject}"
    label = commit.type if show_type else ""
    if commit.scope:
        label = f"{label}({commit.scope})" if label else commit.scope
    return f"- **{label}:** {commit.subject}" if label else f"- {commit.subject}"


def render_release_notes(
    version: str,
    commits: Iterable[str | ConventionalCommit],
    date: str | None = None,
) -> str:
    """Render grouped Markdown release notes for *version*.

    Sections appear in the fixed order breaking changes, features, bug fixes
    and other changes; empty sections are omitted.  A breaking commit is
    listed only under breaking changes, with its footer text as a nested
    bullet.  The result ends with a single newline.
    """
    breaking: list[str] = []
    features: list[str] = []
    fixes: list[str] = []
    others: list[str] = []
    for commit in _as_commits(commits):
        if commit.breaking:
            breaking.append(_entry(commit, show_type=False))
            if commit.breaking_description:
                breaking.append(f"  - {commit.breaking_description}")
        elif commit.type == "feat":
            features.append(_entry(commit, show_type=False))
        elif commit.type == "fix":
            fixes.append(_entry(commit, show_type=False))
        else:
            others.append(_entry(commit, show_type=True))

    heading = f"## {version} ({date})" if date else f"## {version}"
    blocks = [heading]
    for title, entries in zip(_SECTION_TITLES, (breaking, features, fixes, others)):
        if entries:
            blocks.append(f"### {title}\n\n" + "\n".join(entries))
    return "\n\n".join(blocks) + "\n"


def build_release(
    base_version: str,
    commits: Iterable[str | ConventionalCommit],
    date: str | None = None,
) -> tuple[str, str]:
    """Return ``(next_version, release_notes)`` for *commits* after *base_version*."""
    parsed = _as_commits(commits)
    version = next_version(base_version, parsed)
    return version, render_release_notes(version, parsed, date)
