"""Build SemVer next versions and Markdown release notes from Conventional Commits.

Pure standard library.  :func:`parse_commit` turns one commit message into a
:class:`ConventionalCommit`.  A header of the form ``type(scope)!: subject``
is conventional; the scope and ``!`` are optional.  A ``BREAKING CHANGE:`` (or
``BREAKING-CHANGE:``) footer line also marks the commit as breaking and its
text becomes the breaking-change note.  Any other message is kept as a
non-conventional commit whose subject is its first line.

:func:`next_version` bumps a ``MAJOR.MINOR.PATCH`` base version (an optional
leading ``v`` is accepted) from a commit list:

- ``>= 1.0.0``: a breaking change bumps major, a ``feat`` bumps minor and a
  ``fix`` bumps patch.
- ``0.x``: the minor component is the compatibility boundary, so a breaking
  change bumps minor and a ``feat`` or ``fix`` bumps patch.

Other commits do not trigger a release, so the base version is returned
unchanged.  :func:`render_release_notes` groups commits under Breaking
Changes, Features, Bug Fixes and Other Changes, in that order; empty groups
are omitted and empty messages are skipped.  Each commit appears in exactly
one group and entries are sorted by scope (unscoped first) then subject, so
the output does not depend on the order of the input.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass

__all__ = [
    "MAJOR",
    "MINOR",
    "PATCH",
    "ConventionalCommit",
    "bump_level",
    "next_version",
    "parse_commit",
    "render_release_notes",
]

MAJOR = "major"
MINOR = "minor"
PATCH = "patch"

_HEADER_RE = re.compile(
    r"^(?P<type>[A-Za-z]+)"
    r"(?:\((?P<scope>[^()\s][^()]*)\))?"
    r"(?P<bang>!)?"
    r": (?P<subject>\S.*)$"
)
_BREAKING_FOOTER_RE = re.compile(r"^BREAKING[ -]CHANGE: (?P<note>\S.*)$")
_VERSION_RE = re.compile(r"^v?(?P<major>\d+)\.(?P<minor>\d+)\.(?P<patch>\d+)$")

_GROUPS: tuple[str, ...] = ("Breaking Changes", "Features", "Bug Fixes", "Other Changes")


@dataclass(frozen=True)
class ConventionalCommit:
    """One parsed commit message.

    ``type`` is lower-cased and empty for non-conventional commits.
    ``breaking_notes`` holds the text of every ``BREAKING CHANGE`` footer.
    """

    type: str
    scope: str | None
    subject: str
    breaking: bool
    breaking_notes: tuple[str, ...] = ()
    conventional: bool = True


def parse_commit(message: str) -> ConventionalCommit:
    """Parse one commit message into a :class:`ConventionalCommit`."""
    lines = message.strip().splitlines()
    header = lines[0].strip() if lines else ""
    match = _HEADER_RE.match(header)
    if match is None:
        return ConventionalCommit(
            type="", scope=None, subject=header, breaking=False, conventional=False
        )
    notes = tuple(
        footer.group("note").strip()
        for footer in (_BREAKING_FOOTER_RE.match(line.strip()) for line in lines[1:])
        if footer is not None
    )
    scope = match.group("scope")
    return ConventionalCommit(
        type=match.group("type").lower(),
        scope=scope.strip() if scope else None,
        subject=match.group("subject").strip(),
        breaking=bool(match.group("bang")) or bool(notes),
        breaking_notes=notes,
    )


def _coerce(commits: Iterable[str | ConventionalCommit]) -> list[ConventionalCommit]:
    return [c if isinstance(c, ConventionalCommit) else parse_commit(c) for c in commits]


def bump_level(commits: Iterable[str | ConventionalCommit]) -> str | None:
    """Return the highest SemVer bump the commits call for, or ``None``."""
    parsed = _coerce(commits)
    if any(c.breaking for c in parsed):
        return MAJOR
    if any(c.type == "feat" for c in parsed):
        return MINOR
    if any(c.type == "fix" for c in parsed):
        return PATCH
    return None


def next_version(base_version: str, commits: Iterable[str | ConventionalCommit]) -> str:
    """Return the next ``MAJOR.MINOR.PATCH`` version after ``base_version``.

    Raises :class:`ValueError` if ``base_version`` is not a plain SemVer core.
    """
    match = _VERSION_RE.match(base_version.strip())
    if match is None:
        raise ValueError(f"invalid base version: {base_version!r}")
    major, minor, patch = (int(match.group(part)) for part in ("major", "minor", "patch"))
    level = bump_level(commits)
    if major == 0 and level is not None:
        level = MINOR if level == MAJOR else PATCH
    if level == MAJOR:
        return f"{major + 1}.0.0"
    if level == MINOR:
        return f"{major}.{minor + 1}.0"
    if level == PATCH:
        return f"{major}.{minor}.{patch + 1}"
    return f"{major}.{minor}.{patch}"


def _group(commit: ConventionalCommit) -> str:
    if commit.breaking:
        return "Breaking Changes"
    if commit.type == "feat":
        return "Features"
    if commit.type == "fix":
        return "Bug Fixes"
    return "Other Changes"


def _entry(commit: ConventionalCommit, group: str) -> str:
    text = commit.subject
    if group == "Breaking Changes" and commit.breaking_notes:
        text = "; ".join(commit.breaking_notes)
    elif group == "Other Changes" and commit.conventional:
        text = f"{commit.type}: {text}"
    prefix = f"**{commit.scope}:** " if commit.scope else ""
    return f"- {prefix}{text}"


def render_release_notes(version: str, commits: Iterable[str | ConventionalCommit]) -> str:
    """Render grouped Markdown release notes for ``version``."""
    grouped: dict[str, list[ConventionalCommit]] = {group: [] for group in _GROUPS}
    for commit in _coerce(commits):
        if commit.subject:
            grouped[_group(commit)].append(commit)
    lines = [f"## {version}"]
    for group in _GROUPS:
        ordered = sorted(
            grouped[group], key=lambda c: (c.scope or "", c.subject, c.type, c.breaking_notes)
        )
        entries = [_entry(c, group) for c in ordered]
        if entries:
            lines += ["", f"### {group}", ""] + entries
    if len(lines) == 1:
        lines += ["", "_No changes._"]
    return "\n".join(lines) + "\n"
