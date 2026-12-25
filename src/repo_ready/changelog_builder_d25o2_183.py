"""Build SemVer release notes and the next version from Conventional Commits.

Pure standard library.  :func:`parse_commit` turns one commit message into a
:class:`ParsedCommit`.  A header of the form ``type(scope)!: subject`` is
conventional; the scope and ``!`` are optional.  A ``BREAKING CHANGE:`` (or
``BREAKING-CHANGE:``) footer in the body also marks the commit as breaking and
supplies the breaking-change description.  Any other header is kept as a
non-conventional commit whose subject is the first line of the message.

:func:`next_version` bumps a ``MAJOR.MINOR.PATCH`` base version (an optional
leading ``v`` is accepted and dropped):

- from ``1.0.0`` on, a breaking change bumps major, a ``feat`` bumps minor and
  a ``fix`` bumps patch;
- below ``1.0.0`` the public API is unstable, so every level shifts down one:
  a breaking change bumps minor and a ``feat`` or ``fix`` bumps patch.

Other commit types and non-conventional commits do not trigger a release, so
the base version is returned unchanged when nothing qualifies.

:func:`render_release_notes` groups commits into Markdown sections in
:data:`SECTIONS` order, omitting empty ones.  A breaking commit is listed only
under breaking changes.  Entries within a section are sorted by scope, then
subject, so the output does not depend on the order of the input commits.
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
    "ParsedCommit",
    "bump_level",
    "next_version",
    "parse_commit",
    "render_release_notes",
]

#: Section titles, in render order.
BREAKING = "Breaking Changes"
FEATURES = "Features"
FIXES = "Bug Fixes"
OTHER = "Other Changes"
SECTIONS: tuple[str, ...] = (BREAKING, FEATURES, FIXES, OTHER)

_HEADER = re.compile(
    r"^(?P<type>[A-Za-z][A-Za-z0-9-]*)"
    r"(?:\((?P<scope>[^()\r\n]+)\))?"
    r"(?P<bang>!)?: (?P<subject>\S.*)$"
)
_BREAKING_FOOTER = re.compile(r"^BREAKING[ -]CHANGE: ?(?P<text>.*)$")
_FOOTER_TOKEN = re.compile(r"^(?:BREAKING[ -]CHANGE|[A-Za-z][A-Za-z0-9-]*)(?:: | #)")
_VERSION = re.compile(r"^v?(?P<major>0|[1-9]\d*)\.(?P<minor>0|[1-9]\d*)\.(?P<patch>0|[1-9]\d*)$")


@dataclass(frozen=True)
class ParsedCommit:
    """One commit message, split into its Conventional Commit parts.

    ``type`` is lower-cased and ``scope`` is ``None`` when absent.  For a
    non-conventional commit ``conventional`` is ``False``, ``type`` is empty and
    ``subject`` is the first line of the message.  ``breaking_notes`` holds the
    text of every ``BREAKING CHANGE`` footer, in message order.
    """

    type: str
    scope: str | None
    subject: str
    breaking: bool
    breaking_notes: tuple[str, ...]
    conventional: bool


def parse_commit(message: str) -> ParsedCommit:
    """Parse one commit ``message``; raise for a non-string or blank message."""
    if not isinstance(message, str):
        raise TypeError(f"commit message must be a string, got {type(message).__name__}")
    lines = message.strip().splitlines()
    if not lines:
        raise ValueError("commit message must not be blank")
    header = lines[0].strip()
    match = _HEADER.match(header)
    if match is None:
        return ParsedCommit("", None, header, False, (), False)
    notes = _breaking_notes(lines[1:])
    scope = match.group("scope")
    return ParsedCommit(
        type=match.group("type").lower(),
        scope=scope.strip() if scope else None,
        subject=match.group("subject").strip(),
        breaking=bool(match.group("bang")) or bool(notes),
        breaking_notes=notes,
        conventional=True,
    )


def _breaking_notes(body: list[str]) -> tuple[str, ...]:
    """Collect ``BREAKING CHANGE`` footer texts, including continuation lines."""
    notes: list[list[str]] = []
    current: list[str] | None = None
    for line in body:
        footer = _BREAKING_FOOTER.match(line)
        if footer is not None:
            current = [footer.group("text").strip()]
            notes.append(current)
        elif _FOOTER_TOKEN.match(line):
            current = None
        elif current is not None:
            current.append(line.strip())
    return tuple(" ".join(part for part in note if part) for note in notes)


def bump_level(messages: Iterable[str]) -> str | None:
    """Return ``"major"``, ``"minor"``, ``"patch"`` or ``None`` for ``messages``.

    The level is the post-1.0 bump; :func:`next_version` applies the 0.x shift.
    """
    level = None
    for commit in map(parse_commit, messages):
        if commit.breaking:
            return "major"
        if commit.type == "feat":
            level = "minor"
        elif commit.type == "fix" and level is None:
            level = "patch"
    return level


def next_version(base: str, messages: Iterable[str]) -> str:
    """Return the version that follows ``base`` once ``messages`` are released."""
    match = _VERSION.match(base.strip()) if isinstance(base, str) else None
    if match is None:
        raise ValueError(f"base version must be MAJOR.MINOR.PATCH, got {base!r}")
    major, minor, patch = (int(match.group(part)) for part in ("major", "minor", "patch"))
    level = bump_level(messages)
    if major == 0 and level is not None:
        level = "minor" if level == "major" else "patch"
    if level == "major":
        return f"{major + 1}.0.0"
    if level == "minor":
        return f"{major}.{minor + 1}.0"
    if level == "patch":
        return f"{major}.{minor}.{patch + 1}"
    return f"{major}.{minor}.{patch}"


def render_release_notes(version: str, messages: Iterable[str]) -> str:
    """Render Markdown release notes for ``version`` from ``messages``."""
    sections: dict[str, list[ParsedCommit]] = {title: [] for title in SECTIONS}
    for commit in map(parse_commit, messages):
        sections[_section_of(commit)].append(commit)
    out = [f"## {version}"]
    for title in SECTIONS:
        commits = sorted(sections[title], key=lambda c: (c.scope or "", c.subject, c.type))
        if commits:
            out += ["", f"### {title}", ""]
            out += [f"- {_entry(title, commit)}" for commit in commits]
    if len(out) == 1:
        out += ["", "_No changes._"]
    return "\n".join(out) + "\n"


def _section_of(commit: ParsedCommit) -> str:
    if commit.breaking:
        return BREAKING
    if commit.type == "feat":
        return FEATURES
    if commit.type == "fix":
        return FIXES
    return OTHER


def _entry(section: str, commit: ParsedCommit) -> str:
    text = commit.subject
    if section == BREAKING and commit.breaking_notes:
        text = f"{text} — {' '.join(commit.breaking_notes)}"
    elif section == OTHER and commit.conventional:
        text = f"{commit.type}: {text}"
    if commit.scope:
        text = f"**{commit.scope}:** {text}"
    return text
