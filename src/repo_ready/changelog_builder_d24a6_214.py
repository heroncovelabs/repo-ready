"""Parse Conventional Commits and build SemVer release notes.

Pure standard library.  :func:`parse_commit` turns one commit message into a
:class:`Commit`; :func:`next_version` and :func:`render_release_notes` work on
a sequence of raw commit messages.

Parsing follows Conventional Commits 1.0.0:

- the header is ``type(scope)!: subject`` where the scope and ``!`` are
  optional; the type is normalised to lower case;
- a ``BREAKING CHANGE: note`` (or ``BREAKING-CHANGE: note``) footer line in
  the body marks the commit as breaking and records the note;
- a message whose header does not match is kept as a non-conventional commit
  whose subject is the whole header line.

Version bumps: a breaking change bumps major, ``feat`` bumps minor and
``fix`` bumps patch; anything else leaves the version unchanged.  Before
1.0.0 the public API is unstable, so a breaking change bumps minor instead of
major (``0.4.2`` -> ``0.5.0``).

Release notes group commits into :data:`SECTIONS` in that order, omit empty
sections and sort entries within a section by scope then subject, so the same
commits always render the same Markdown regardless of input order.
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
    "bump_level",
    "next_version",
    "parse_commit",
    "render_release_notes",
]

#: Release-note section titles, in render order.
BREAKING = "Breaking Changes"
FEATURES = "Features"
FIXES = "Bug Fixes"
OTHER = "Other Changes"
SECTIONS: tuple[str, ...] = (BREAKING, FEATURES, FIXES, OTHER)

_HEADER = re.compile(
    r"^(?P<type>[A-Za-z][A-Za-z0-9-]*)"
    r"(?:\((?P<scope>[^()\s][^()]*)\))?"
    r"(?P<bang>!)?: (?P<subject>\S.*)$"
)
_BREAKING_FOOTER = re.compile(r"^BREAKING[ -]CHANGE: *(?P<note>.*)$")
_VERSION = re.compile(r"^(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)$")


@dataclass(frozen=True)
class Commit:
    """One parsed commit message.

    ``type`` and ``scope`` are ``None`` for a non-conventional commit, whose
    ``subject`` is its raw header line.  ``breaking_note`` holds the text of
    a ``BREAKING CHANGE`` footer, if any.
    """

    header: str
    subject: str
    type: str | None = None
    scope: str | None = None
    breaking: bool = False
    breaking_note: str | None = None

    @property
    def conventional(self) -> bool:
        """Whether the header follows the Conventional Commits format."""
        return self.type is not None


def parse_commit(message: str) -> Commit:
    """Parse one commit ``message``.

    Raises :class:`TypeError` for a non-string and :class:`ValueError` for a
    message whose header line is blank.
    """
    if not isinstance(message, str):
        raise TypeError(f"commit message must be a string, got {type(message).__name__}")
    lines = message.strip().splitlines()
    header = lines[0].strip() if lines else ""
    if not header:
        raise ValueError("commit message has an empty header")

    match = _HEADER.match(header)
    if match is None:
        return Commit(header=header, subject=header)

    has_footer, note = False, None
    for line in lines[1:]:
        footer = _BREAKING_FOOTER.match(line.strip())
        if footer is not None:
            has_footer, note = True, footer.group("note").strip() or None
            break
    scope = match.group("scope")
    return Commit(
        header=header,
        subject=match.group("subject").strip(),
        type=match.group("type").lower(),
        scope=scope.strip() if scope else None,
        breaking=bool(match.group("bang")) or has_footer,
        breaking_note=note,
    )


def bump_level(commits: Iterable[Commit]) -> str | None:
    """Return ``"major"``, ``"minor"``, ``"patch"`` or ``None`` for ``commits``."""
    level = None
    for commit in commits:
        if commit.breaking:
            return "major"
        if commit.type == "feat":
            level = "minor"
        elif commit.type == "fix" and level is None:
            level = "patch"
    return level


def next_version(base: str, messages: Iterable[str]) -> str:
    """Return the version following ``base`` after the commit ``messages``.

    ``base`` must be a plain ``MAJOR.MINOR.PATCH`` version, otherwise
    :class:`ValueError` is raised.
    """
    match = _VERSION.match(base) if isinstance(base, str) else None
    if match is None:
        raise ValueError(f"invalid base version: {base!r}")
    major, minor, patch = (int(part) for part in match.groups())

    level = bump_level(parse_commit(message) for message in messages)
    if level == "major" and major == 0:
        level = "minor"
    if level == "major":
        return f"{major + 1}.0.0"
    if level == "minor":
        return f"{major}.{minor + 1}.0"
    if level == "patch":
        return f"{major}.{minor}.{patch + 1}"
    return base


def _section(commit: Commit) -> str:
    if commit.breaking:
        return BREAKING
    if commit.type == "feat":
        return FEATURES
    if commit.type == "fix":
        return FIXES
    return OTHER


def _entry(commit: Commit, section: str) -> str:
    if section == OTHER:
        return f"- {commit.header}"
    text = f"**{commit.scope}:** {commit.subject}" if commit.scope else commit.subject
    if commit.breaking_note:
        text += f" ({commit.breaking_note})"
    return f"- {text}"


def render_release_notes(version: str, messages: Iterable[str]) -> str:
    """Render grouped Markdown release notes for ``version``.

    Each commit appears once: breaking commits only under
    :data:`BREAKING`, whatever their type.
    """
    grouped: dict[str, list[Commit]] = {section: [] for section in SECTIONS}
    for message in messages:
        commit = parse_commit(message)
        grouped[_section(commit)].append(commit)

    lines = [f"## {version}"]
    for section in SECTIONS:
        commits = sorted(
            grouped[section],
            key=lambda c: (c.scope is not None, c.scope or "", c.subject, c.header),
        )
        if not commits:
            continue
        lines += ["", f"### {section}", ""]
        lines += [_entry(commit, section) for commit in commits]
    if len(lines) == 1:
        lines += ["", "_No changes._"]
    return "\n".join(lines) + "\n"
