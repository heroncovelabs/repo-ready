"""Conventional Commits parsing, SemVer bumping and release-note rendering.

``parse_commit`` splits a commit message following the `Conventional
Commits <https://www.conventionalcommits.org/>`_ specification into its
type, optional scope, subject and breaking-change information (a ``!``
after the type/scope or a ``BREAKING CHANGE:`` / ``BREAKING-CHANGE:``
footer).  Messages that do not follow the convention are still returned,
with ``type`` set to ``None`` and the first line as the subject.

``next_version`` computes the next ``MAJOR.MINOR.PATCH`` version from a
base version and a list of commits:

- any breaking change bumps MAJOR (MINOR while the base is ``0.x``);
- otherwise any ``feat`` bumps MINOR (PATCH while the base is ``0.x``);
- otherwise any ``fix`` or ``perf`` bumps PATCH;
- otherwise the base version is returned unchanged.

``render_release_notes`` renders grouped Markdown release notes.  Sections
always appear in the order Breaking Changes, Features, Bug Fixes, Other
Changes; empty sections are omitted and entries within a section are
sorted, so the output does not depend on the order of the input commits.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable

__all__ = [
    "ConventionalCommit",
    "bump_level",
    "next_version",
    "parse_commit",
    "render_release_notes",
]

_HEADER_RE = re.compile(
    r"^(?P<type>[A-Za-z][A-Za-z0-9-]*)"
    r"(?:\((?P<scope>[^()\r\n]*)\))?"
    r"(?P<bang>!)?"
    r": (?P<subject>.*\S.*)$"
)
_BREAKING_FOOTER_RE = re.compile(r"^BREAKING[ -]CHANGE: ?(?P<value>.*)$")
_FOOTER_RE = re.compile(r"^(?:BREAKING[ -]CHANGE|[A-Za-z0-9-]+)(?:: | #)")
_VERSION_RE = re.compile(r"^(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)$")

_PATCH_TYPES = frozenset({"fix", "perf"})

_SECTIONS = (
    ("breaking", "Breaking Changes"),
    ("feat", "Features"),
    ("fix", "Bug Fixes"),
    ("other", "Other Changes"),
)


@dataclass(frozen=True)
class ConventionalCommit:
    """A parsed commit message.

    ``type`` is the lower-cased commit type, or ``None`` when the message
    is not a Conventional Commit.  ``breaking_notes`` holds the text of
    every ``BREAKING CHANGE`` footer; it is empty for a ``!``-only breaking
    commit.
    """

    type: str | None
    scope: str | None
    subject: str
    breaking: bool = False
    breaking_notes: tuple[str, ...] = ()

    @property
    def is_conventional(self) -> bool:
        return self.type is not None


def parse_commit(message: str) -> ConventionalCommit:
    """Parse a single commit message into a :class:`ConventionalCommit`."""
    lines = message.replace("\r\n", "\n").replace("\r", "\n").strip().split("\n")
    header = lines[0].strip()
    match = _HEADER_RE.match(header)
    if match is None:
        return ConventionalCommit(type=None, scope=None, subject=header)

    scope = (match.group("scope") or "").strip() or None
    notes = _breaking_notes(lines[1:])
    return ConventionalCommit(
        type=match.group("type").lower(),
        scope=scope,
        subject=match.group("subject").strip(),
        breaking=bool(match.group("bang")) or bool(notes),
        breaking_notes=notes,
    )


def _breaking_notes(lines: list[str]) -> tuple[str, ...]:
    """Collect ``BREAKING CHANGE`` footer values, joining continuation lines."""
    notes: list[str] = []
    current: list[str] | None = None
    for line in lines:
        stripped = line.strip()
        breaking = _BREAKING_FOOTER_RE.match(stripped)
        if breaking is not None:
            if current is not None:
                notes.append(" ".join(current))
            value = breaking.group("value").strip()
            current = [value] if value else []
        elif current is not None and (not stripped or _FOOTER_RE.match(stripped)):
            notes.append(" ".join(current))
            current = None
        elif current is not None:
            current.append(stripped)
    if current is not None:
        notes.append(" ".join(current))
    return tuple(note for note in notes if note)


def _coerce(commits: Iterable[str | ConventionalCommit]) -> list[ConventionalCommit]:
    return [c if isinstance(c, ConventionalCommit) else parse_commit(c) for c in commits]


def bump_level(commits: Iterable[str | ConventionalCommit]) -> str | None:
    """Return ``"major"``, ``"minor"``, ``"patch"`` or ``None`` for *commits*.

    This is the unadjusted SemVer level; ``next_version`` applies the
    pre-1.0 rules on top of it.
    """
    parsed = _coerce(commits)
    if any(c.breaking for c in parsed):
        return "major"
    if any(c.type == "feat" for c in parsed):
        return "minor"
    if any(c.type in _PATCH_TYPES for c in parsed):
        return "patch"
    return None


def next_version(base: str, commits: Iterable[str | ConventionalCommit]) -> str:
    """Return the version following *base* given *commits*.

    *base* must be a plain ``MAJOR.MINOR.PATCH`` version, optionally
    prefixed with ``v`` (the prefix is not carried over).  While the major
    version is ``0`` every bump is shifted down one level, so breaking
    changes bump MINOR and features bump PATCH.
    """
    match = _VERSION_RE.match(base.strip().removeprefix("v"))
    if match is None:
        raise ValueError(f"invalid base version: {base!r}")
    major, minor, patch = (int(part) for part in match.groups())

    level = bump_level(commits)
    if major == 0 and level in ("major", "minor"):
        level = "minor" if level == "major" else "patch"

    if level == "major":
        return f"{major + 1}.0.0"
    if level == "minor":
        return f"{major}.{minor + 1}.0"
    if level == "patch":
        return f"{major}.{minor}.{patch + 1}"
    return f"{major}.{minor}.{patch}"


def render_release_notes(
    version: str,
    commits: Iterable[str | ConventionalCommit],
    date: str | None = None,
) -> str:
    """Render Markdown release notes for *version* from *commits*.

    Breaking commits are listed only under Breaking Changes, using their
    footer notes when present.  Non-conventional commits and types other
    than ``feat``, ``fix`` and ``perf`` go under Other Changes.
    """
    groups: dict[str, list[str]] = {key: [] for key, _ in _SECTIONS}
    for commit in _coerce(commits):
        if commit.breaking:
            for text in commit.breaking_notes or (commit.subject,):
                groups["breaking"].append(_entry(commit.scope, text))
        elif commit.type == "feat":
            groups["feat"].append(_entry(commit.scope, commit.subject))
        elif commit.type in _PATCH_TYPES:
            groups["fix"].append(_entry(commit.scope, commit.subject))
        elif commit.type is None:
            groups["other"].append(f"- {commit.subject}")
        else:
            groups["other"].append(_entry(commit.scope, commit.subject, commit.type))

    heading = f"## {version}" if date is None else f"## {version} - {date}"
    parts = [heading]
    for key, title in _SECTIONS:
        if groups[key]:
            parts.append(f"### {title}\n\n" + "\n".join(sorted(groups[key])))
    if len(parts) == 1:
        parts.append("No changes.")
    return "\n\n".join(parts) + "\n"


def _entry(scope: str | None, text: str, type_: str | None = None) -> str:
    prefix = f"{type_}: " if type_ else ""
    label = f"**{scope}:** " if scope else ""
    return f"- {prefix}{label}{text}"
