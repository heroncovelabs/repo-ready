"""Parse Conventional Commits and build SemVer release notes from them.

Pure standard library.  Three entry points:

- :func:`parse_commit` turns one commit message into a
  :class:`ConventionalCommit`, or returns ``None`` when the header does not
  follow ``type(scope)!: subject``.
- :func:`next_version` computes the next ``MAJOR.MINOR.PATCH`` version from a
  base version and a list of commit messages.
- :func:`render_release_notes` renders grouped Markdown release notes.

Version bump rules (the strongest bump wins):

- a breaking change (``!`` in the header or a ``BREAKING CHANGE:`` /
  ``BREAKING-CHANGE:`` footer) bumps MAJOR;
- a ``feat`` commit bumps MINOR;
- a ``fix`` or ``perf`` commit bumps PATCH;
- any other type, and non-conventional messages, do not bump.

Before 1.0.0 the public API is not considered stable, so a breaking change
bumps MINOR instead of MAJOR; the other rules are unchanged.  When nothing
warrants a bump the base version is returned unchanged.

Release notes list sections in :data:`SECTIONS` order, skipping empty ones.
Entries within a section are sorted by scope (unscoped first), then subject,
so the output does not depend on the order commits are given in.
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
    "ConventionalCommit",
    "next_version",
    "parse_commit",
    "render_release_notes",
]

#: Release note sections, in render order.
BREAKING = "Breaking Changes"
FEATURES = "Features"
FIXES = "Fixes"
OTHER = "Other Changes"
SECTIONS: tuple[str, ...] = (BREAKING, FEATURES, FIXES, OTHER)

_HEADER = re.compile(
    r"^(?P<type>[A-Za-z][A-Za-z0-9-]*)"
    r"(?:\((?P<scope>[^()\s][^()]*)\))?"
    r"(?P<bang>!)?: (?P<subject>\S.*)$"
)
_BREAKING_FOOTER = re.compile(r"^BREAKING[ -]CHANGE: (?P<text>.*)$")
_FOOTER_TOKEN = re.compile(r"^(?:BREAKING[ -]CHANGE|[A-Za-z0-9-]+)(?:: | #)")
_VERSION = re.compile(r"^(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)$")

_PATCH_TYPES = frozenset({"fix", "perf"})


@dataclass(frozen=True)
class ConventionalCommit:
    """One parsed commit header plus its breaking-change status."""

    type: str
    scope: str | None
    subject: str
    breaking: bool
    breaking_description: str | None = None


def parse_commit(message: str) -> ConventionalCommit | None:
    """Parse ``message``; return ``None`` if it is not a Conventional Commit.

    The type is lower-cased and the scope and subject are stripped.  A
    ``BREAKING CHANGE:`` footer may span several lines; its continuation
    lines run until a blank line or the next footer token.
    """
    if not isinstance(message, str):
        raise TypeError("commit message must be a string")
    lines = message.strip().splitlines()
    if not lines:
        return None
    match = _HEADER.match(lines[0].strip())
    if match is None:
        return None

    description = _breaking_footer(lines[1:])
    scope = match.group("scope")
    return ConventionalCommit(
        type=match.group("type").lower(),
        scope=scope.strip() if scope else None,
        subject=match.group("subject").strip(),
        breaking=bool(match.group("bang")) or description is not None,
        breaking_description=description,
    )


def _breaking_footer(lines: list[str]) -> str | None:
    """Return the text of the first breaking-change footer in ``lines``."""
    for index, line in enumerate(lines):
        match = _BREAKING_FOOTER.match(line)
        if match is None:
            continue
        parts = [match.group("text").strip()]
        for continuation in lines[index + 1 :]:
            if not continuation.strip() or _FOOTER_TOKEN.match(continuation):
                break
            parts.append(continuation.strip())
        return " ".join(part for part in parts if part)
    return None


def next_version(base: str, messages: Iterable[str]) -> str:
    """Return the version that follows ``base`` given commit ``messages``.

    ``base`` must be a plain ``MAJOR.MINOR.PATCH`` version; anything else
    raises :class:`ValueError`.
    """
    match = _VERSION.match(base) if isinstance(base, str) else None
    if match is None:
        raise ValueError(f"invalid base version: {base!r}")
    major, minor, patch = (int(part) for part in match.groups())

    commits = [c for c in map(parse_commit, messages) if c is not None]
    if any(c.breaking for c in commits):
        if major == 0:
            return f"0.{minor + 1}.0"
        return f"{major + 1}.0.0"
    if any(c.type == "feat" for c in commits):
        return f"{major}.{minor + 1}.0"
    if any(c.type in _PATCH_TYPES for c in commits):
        return f"{major}.{minor}.{patch + 1}"
    return base


def render_release_notes(version: str, messages: Iterable[str]) -> str:
    """Render Markdown release notes for ``version`` from commit ``messages``.

    Breaking commits are listed only under :data:`BREAKING`, with their
    footer description when present.  Non-conventional messages appear
    under :data:`OTHER` by their first line; blank messages are skipped.
    """
    groups: dict[str, list[tuple[str, str, str]]] = {section: [] for section in SECTIONS}
    for message in messages:
        commit = parse_commit(message)
        if commit is None:
            header = message.strip().splitlines()[0].strip() if message.strip() else ""
            if header:
                groups[OTHER].append(("", header, f"- {header}"))
            continue
        section, entry = _entry(commit)
        groups[section].append((commit.scope or "", commit.subject, entry))

    lines = [f"## {version}"]
    for section in SECTIONS:
        if not groups[section]:
            continue
        lines += ["", f"### {section}", ""]
        lines += [entry for _, _, entry in sorted(groups[section])]
    if len(lines) == 1:
        lines += ["", "_No changes._"]
    return "\n".join(lines) + "\n"


def _entry(commit: ConventionalCommit) -> tuple[str, str]:
    """Return the section and Markdown bullet for a parsed commit."""
    scope = f"**{commit.scope}:** " if commit.scope else ""
    if commit.breaking:
        text = f"- {scope}{commit.subject}"
        if commit.breaking_description:
            text += f" — {commit.breaking_description}"
        return BREAKING, text
    if commit.type == "feat":
        return FEATURES, f"- {scope}{commit.subject}"
    if commit.type == "fix":
        return FIXES, f"- {scope}{commit.subject}"
    return OTHER, f"- {commit.type}: {scope}{commit.subject}"
