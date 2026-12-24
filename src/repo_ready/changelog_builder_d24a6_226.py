"""Conventional Commits parsing and deterministic SemVer release notes.

``parse_commit`` splits a commit message following the `Conventional Commits
<https://www.conventionalcommits.org/>`_ convention into its type, optional
scope, subject and breaking-change markers (``!`` after the type/scope or a
``BREAKING CHANGE:``/``BREAKING-CHANGE:`` footer).  Messages that do not
follow the convention are still returned, flagged as non-conventional.

``next_version`` derives the next semantic version from a base version and a
list of commits:

- ``>= 1.0.0``: a breaking change bumps major, ``feat`` bumps minor and
  ``fix``/``perf`` bump patch;
- ``0.x.y`` (pre-1.0): a breaking change bumps minor while ``feat``, ``fix``
  and ``perf`` bump patch, so ``0.x`` releases never jump to ``1.0.0``
  implicitly.

Any other commit (``docs``, ``chore``, non-conventional, ...) does not
trigger a release on its own, in which case the base version is returned.

``render_release_notes`` renders grouped Markdown with sections in a fixed
order (breaking changes, features, fixes, other changes); entries inside a
section are sorted by scope and subject so the output does not depend on the
order of the input commits.  ``build_release`` combines both steps.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass

__all__ = [
    "ConventionalCommit",
    "Release",
    "build_release",
    "next_version",
    "parse_commit",
    "render_release_notes",
]

_HEADER_RE = re.compile(
    r"^(?P<type>[A-Za-z][A-Za-z0-9-]*)"
    r"(?:\((?P<scope>[^()\s][^()]*)\))?"
    r"(?P<bang>!)?: (?P<subject>\S.*)$"
)
_BREAKING_FOOTER_RE = re.compile(r"^BREAKING[ -]CHANGE: *(?P<note>.*)$")
_VERSION_RE = re.compile(
    r"^v?(?P<major>0|[1-9]\d*)\.(?P<minor>0|[1-9]\d*)\.(?P<patch>0|[1-9]\d*)$"
)
_PATCH_TYPES = frozenset({"fix", "perf"})
_BUMP_RANK = {"patch": 1, "minor": 2, "major": 3}
_SECTION_TITLES = (
    ("breaking", "Breaking Changes"),
    ("features", "Features"),
    ("fixes", "Bug Fixes"),
    ("other", "Other Changes"),
)


@dataclass(frozen=True)
class ConventionalCommit:
    """A parsed commit message.

    ``type`` is lower-cased and ``None`` for non-conventional messages, whose
    ``subject`` is the first line of the message.  ``breaking_note`` holds
    the ``BREAKING CHANGE`` footer text, if any.
    """

    type: str | None
    scope: str | None
    subject: str
    breaking: bool = False
    breaking_note: str | None = None

    @property
    def conventional(self) -> bool:
        return self.type is not None


@dataclass(frozen=True)
class Release:
    """The outcome of :func:`build_release`.

    ``bump`` is ``"major"``, ``"minor"``, ``"patch"`` or ``None`` when no
    commit warrants a release (``version`` then equals the base version).
    """

    version: str
    bump: str | None
    notes: str


def parse_commit(message: str) -> ConventionalCommit:
    """Parse a commit ``message`` according to Conventional Commits.

    Raises :class:`TypeError` if ``message`` is not a string.
    """
    if not isinstance(message, str):
        raise TypeError("message must be a str")

    lines = message.strip().splitlines()
    header = lines[0].strip() if lines else ""
    breaking_note = _breaking_footer(lines[1:])

    match = _HEADER_RE.match(header)
    if match is None:
        return ConventionalCommit(type=None, scope=None, subject=header)

    scope = match.group("scope")
    return ConventionalCommit(
        type=match.group("type").lower(),
        scope=scope.strip() if scope is not None else None,
        subject=match.group("subject").strip(),
        breaking=match.group("bang") is not None or breaking_note is not None,
        breaking_note=breaking_note,
    )


def next_version(
    base_version: str, commits: Iterable[str | ConventionalCommit]
) -> str:
    """Return the next semantic version after ``base_version``.

    ``base_version`` must be ``MAJOR.MINOR.PATCH`` (an optional leading ``v``
    is accepted and dropped).  Raises :class:`ValueError` otherwise.
    """
    return _plan(base_version, [_coerce(commit) for commit in commits])[0]


def render_release_notes(
    version: str,
    commits: Iterable[str | ConventionalCommit],
    date: str | None = None,
) -> str:
    """Render grouped Markdown release notes for ``version``.

    The heading is ``## <version>`` (``## <version> - <date>`` when ``date``
    is given).  Empty sections are omitted; with no commits at all the body
    reads ``No changes.``.
    """
    sections: dict[str, list[str]] = {key: [] for key, _ in _SECTION_TITLES}
    for commit in map(_coerce, commits):
        sections[_section_for(commit)].append(_entry(commit))

    heading = f"## {version}" if date is None else f"## {version} - {date}"
    parts = [heading]
    for key, title in _SECTION_TITLES:
        entries = sections[key]
        if entries:
            parts.append(f"### {title}")
            parts.append("\n".join(f"- {entry}" for entry in sorted(entries)))
    if len(parts) == 1:
        parts.append("No changes.")
    return "\n\n".join(parts) + "\n"


def build_release(
    base_version: str,
    commits: Iterable[str | ConventionalCommit],
    date: str | None = None,
) -> Release:
    """Compute the next version and its release notes in one step."""
    parsed = [_coerce(commit) for commit in commits]
    version, bump = _plan(base_version, parsed)
    return Release(
        version=version,
        bump=bump,
        notes=render_release_notes(version, parsed, date),
    )


def _coerce(commit: str | ConventionalCommit) -> ConventionalCommit:
    if isinstance(commit, ConventionalCommit):
        return commit
    return parse_commit(commit)


def _breaking_footer(lines: list[str]) -> str | None:
    for line in lines:
        match = _BREAKING_FOOTER_RE.match(line.strip())
        if match is not None:
            return match.group("note").strip()
    return None


def _plan(
    base_version: str, commits: list[ConventionalCommit]
) -> tuple[str, str | None]:
    """Return ``(next_version, bump)`` for ``commits`` on ``base_version``."""
    match = _VERSION_RE.match(str(base_version).strip())
    if match is None:
        raise ValueError(f"invalid base version: {base_version!r}")
    major, minor, patch = (int(part) for part in match.group("major", "minor", "patch"))

    bump = max(
        (level for level in map(_bump_for, commits) if level is not None),
        key=_BUMP_RANK.__getitem__,
        default=None,
    )
    if major == 0 and bump is not None:
        bump = "minor" if bump == "major" else "patch"

    if bump == "major":
        major, minor, patch = major + 1, 0, 0
    elif bump == "minor":
        minor, patch = minor + 1, 0
    elif bump == "patch":
        patch += 1
    return f"{major}.{minor}.{patch}", bump


def _bump_for(commit: ConventionalCommit) -> str | None:
    """Return the bump a commit warrants on a ``>= 1.0.0`` version."""
    if commit.breaking:
        return "major"
    if commit.type == "feat":
        return "minor"
    if commit.type in _PATCH_TYPES:
        return "patch"
    return None


def _section_for(commit: ConventionalCommit) -> str:
    if commit.breaking:
        return "breaking"
    if commit.type == "feat":
        return "features"
    if commit.type == "fix":
        return "fixes"
    return "other"


def _entry(commit: ConventionalCommit) -> str:
    text = commit.subject
    if commit.breaking_note and commit.breaking_note != commit.subject:
        text = f"{text} ({commit.breaking_note})"
    if commit.scope:
        text = f"**{commit.scope}:** {text}"
    return text
