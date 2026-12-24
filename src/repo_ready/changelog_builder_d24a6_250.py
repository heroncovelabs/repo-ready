"""Parse Conventional Commits and build the next SemVer release.

Pure standard library.  :func:`parse_commit` turns one commit message into a
:class:`Commit`; :func:`next_version` derives the next version from a base
version and a list of messages; :func:`render_release_notes` renders grouped
Markdown release notes; :func:`build_release` does all three at once.

Bump rules, applied to the most significant change in the list:

- a breaking change (``!`` after the type/scope, or a ``BREAKING CHANGE:`` /
  ``BREAKING-CHANGE:`` footer) bumps major;
- a ``feat`` commit bumps minor;
- a ``fix`` commit bumps patch;
- anything else, including non-conventional messages, does not bump.

Before 1.0.0 (major version ``0``) every bump moves down one level: breaking
changes bump minor and features bump patch, so ``0.x`` never reaches ``1.0.0``
on its own.

Release notes list sections in the order of :data:`SECTIONS`, omit empty
sections, and sort entries by scope (unscoped first) then text, so identical
inputs always yield identical Markdown regardless of commit order.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass

__all__ = [
    "BREAKING",
    "FEATURES",
    "FIXES",
    "OTHER",
    "SECTIONS",
    "Commit",
    "Release",
    "build_release",
    "determine_bump",
    "next_version",
    "parse_commit",
    "render_release_notes",
]

#: Release-note sections, in render order.
BREAKING = "Breaking Changes"
FEATURES = "Features"
FIXES = "Bug Fixes"
OTHER = "Other Changes"
SECTIONS: tuple[str, ...] = (BREAKING, FEATURES, FIXES, OTHER)

_BUMP_LEVELS: tuple[str, ...] = ("major", "minor", "patch")

_HEADER_RE = re.compile(
    r"^(?P<type>[A-Za-z][A-Za-z0-9-]*)"
    r"(?:\((?P<scope>[^()\s][^()]*)\))?"
    r"(?P<bang>!)?: (?P<subject>\S.*)$"
)
_BREAKING_FOOTER_RE = re.compile(r"^BREAKING[ -]CHANGE: ?(?P<note>.*)$")
_FOOTER_RE = re.compile(r"^(?:[A-Za-z][A-Za-z0-9-]*: |[A-Za-z][A-Za-z0-9-]* #|BREAKING[ -]CHANGE:)")
_VERSION_RE = re.compile(r"^v?(?P<major>0|[1-9]\d*)\.(?P<minor>0|[1-9]\d*)\.(?P<patch>0|[1-9]\d*)$")


@dataclass(frozen=True)
class Commit:
    """One parsed commit message.

    Non-conventional messages have ``conventional=False``, ``type=None`` and
    their first line as ``subject``.  ``breaking_note`` holds the text of a
    ``BREAKING CHANGE`` footer, or ``None`` when there is no such footer.
    """

    subject: str
    type: str | None = None
    scope: str | None = None
    breaking: bool = False
    breaking_note: str | None = None
    conventional: bool = False


@dataclass(frozen=True)
class Release:
    """The outcome of :func:`build_release`.

    ``bump`` is the level actually applied after the 0.x rules, or ``None``.
    """

    previous_version: str
    next_version: str
    bump: str | None
    notes: str


def parse_commit(message: str) -> Commit:
    """Parse one commit ``message`` into a :class:`Commit`."""
    lines = message.strip().splitlines()
    header = lines[0].strip() if lines else ""
    match = _HEADER_RE.match(header)
    if match is None:
        return Commit(subject=header)
    scope = match.group("scope")
    note = _breaking_note(lines[1:])
    return Commit(
        subject=match.group("subject").strip(),
        type=match.group("type").lower(),
        scope=scope.strip() if scope else None,
        breaking=bool(match.group("bang")) or note is not None,
        breaking_note=note,
        conventional=True,
    )


def _breaking_note(body: list[str]) -> str | None:
    """Return the ``BREAKING CHANGE`` footer text in ``body``, if any.

    The footer value runs until a blank line or the next footer token.
    """
    for index, line in enumerate(body):
        match = _BREAKING_FOOTER_RE.match(line)
        if match is None:
            continue
        parts = [match.group("note").strip()]
        for continuation in body[index + 1 :]:
            if not continuation.strip() or _FOOTER_RE.match(continuation):
                break
            parts.append(continuation.strip())
        return " ".join(part for part in parts if part)
    return None


def _bump_for(commit: Commit) -> str | None:
    if commit.breaking:
        return "major"
    if commit.type == "feat":
        return "minor"
    if commit.type == "fix":
        return "patch"
    return None


def determine_bump(commits: Iterable[Commit]) -> str | None:
    """Return the most significant bump (``"major"``/``"minor"``/``"patch"``) or ``None``."""
    bumps = {_bump_for(commit) for commit in commits}
    return next((level for level in _BUMP_LEVELS if level in bumps), None)


def _parse_version(version: str) -> tuple[int, int, int]:
    match = _VERSION_RE.match(version.strip())
    if match is None:
        raise ValueError(f"not a MAJOR.MINOR.PATCH version: {version!r}")
    return int(match.group("major")), int(match.group("minor")), int(match.group("patch"))


def _apply_bump(version: str, bump: str | None) -> tuple[str, str | None]:
    """Return the bumped ``version`` and the bump actually applied after 0.x rules."""
    major, minor, patch = _parse_version(version)
    if bump is not None and major == 0:
        bump = _BUMP_LEVELS[min(_BUMP_LEVELS.index(bump) + 1, len(_BUMP_LEVELS) - 1)]
    if bump == "major":
        return f"{major + 1}.0.0", bump
    if bump == "minor":
        return f"{major}.{minor + 1}.0", bump
    if bump == "patch":
        return f"{major}.{minor}.{patch + 1}", bump
    return f"{major}.{minor}.{patch}", bump


def next_version(base_version: str, messages: Iterable[str]) -> str:
    """Return the version after ``base_version`` given commit ``messages``.

    ``base_version`` is ``MAJOR.MINOR.PATCH`` with an optional ``v`` prefix;
    anything else raises :class:`ValueError`.  The result has no prefix.
    """
    version, _ = _apply_bump(base_version, determine_bump(parse_commit(m) for m in messages))
    return version


def _section_for(commit: Commit) -> str:
    if commit.breaking:
        return BREAKING
    if commit.type == "feat":
        return FEATURES
    if commit.type == "fix":
        return FIXES
    return OTHER


def _entry(commit: Commit) -> tuple[str, str]:
    """Return the ``(scope, text)`` of a release-note entry for ``commit``."""
    text = commit.breaking_note if commit.breaking and commit.breaking_note else commit.subject
    return commit.scope or "", text


def render_release_notes(version: str, messages: Iterable[str]) -> str:
    """Render grouped Markdown release notes for ``version`` from commit ``messages``.

    Empty messages are skipped.  A breaking commit is listed only under
    :data:`BREAKING`, using its footer note when present.
    """
    grouped: dict[str, list[tuple[str, str]]] = {section: [] for section in SECTIONS}
    for message in messages:
        commit = parse_commit(message)
        if commit.subject:
            grouped[_section_for(commit)].append(_entry(commit))

    lines = [f"## {version}", ""]
    if not any(grouped.values()):
        lines += ["No changes.", ""]
    for section in SECTIONS:
        entries = sorted(grouped[section], key=lambda entry: (entry[0] != "", entry))
        if not entries:
            continue
        lines += [f"### {section}", ""]
        lines += [f"- **{scope}:** {text}" if scope else f"- {text}" for scope, text in entries]
        lines.append("")
    return "\n".join(lines)


def build_release(base_version: str, messages: Iterable[str]) -> Release:
    """Compute the next version from ``base_version`` and render its release notes."""
    messages = list(messages)
    version, bump = _apply_bump(base_version, determine_bump(parse_commit(m) for m in messages))
    return Release(
        previous_version=base_version,
        next_version=version,
        bump=bump,
        notes=render_release_notes(version, messages),
    )
