"""Parse Conventional Commits and build SemVer release notes.

Pure standard library.  :func:`parse_commit` turns a raw commit message into a
:class:`ConventionalCommit`; messages whose header does not follow the
``type(scope)!: subject`` grammar are kept with ``conventional=False`` so they
still appear in the release notes.

:func:`next_version` derives the next ``MAJOR.MINOR.PATCH`` version from a base
version and a list of commits:

- a breaking change (``!`` after the type/scope, or a ``BREAKING CHANGE:`` /
  ``BREAKING-CHANGE:`` footer) bumps the major version;
- a ``feat`` commit bumps the minor version;
- a ``fix`` commit bumps the patch version;
- anything else leaves the version unchanged.

Before 1.0.0 the public API is not considered stable, so a breaking change
bumps the minor version instead of the major one (``0.3.1`` -> ``0.4.0``).

:func:`render_release_notes` renders grouped Markdown with sections in
:data:`SECTIONS` order.  Entries within a section are sorted by type, then
scope, then subject (non-conventional commits first), so the output depends
only on the set of commits, never on their order.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

__all__ = [
    "MAJOR",
    "MINOR",
    "PATCH",
    "SECTIONS",
    "ConventionalCommit",
    "Release",
    "build_release",
    "bump_for",
    "next_version",
    "parse_commit",
    "render_release_notes",
]

#: Bump levels, from least to most significant.
PATCH = "patch"
MINOR = "minor"
MAJOR = "major"
_BUMP_RANK = {None: 0, PATCH: 1, MINOR: 2, MAJOR: 3}

#: Release-note sections, in render order.
BREAKING_SECTION = "Breaking Changes"
FEATURES_SECTION = "Features"
FIXES_SECTION = "Fixes"
OTHER_SECTION = "Other Changes"
SECTIONS: tuple[str, ...] = (
    BREAKING_SECTION,
    FEATURES_SECTION,
    FIXES_SECTION,
    OTHER_SECTION,
)

_HEADER_RE = re.compile(
    r"^(?P<type>[A-Za-z][A-Za-z0-9-]*)"
    r"(?:\((?P<scope>[^()\s][^()]*)\))?"
    r"(?P<bang>!)?: (?P<subject>\S.*)$"
)
_FOOTER_RE = re.compile(r"^(?P<token>BREAKING[ -]CHANGE|[A-Za-z][A-Za-z0-9-]*)(?:: | #)(?P<value>.*)$")
_BREAKING_TOKENS = frozenset({"BREAKING CHANGE", "BREAKING-CHANGE"})
_VERSION_RE = re.compile(r"^(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)$")


@dataclass(frozen=True)
class ConventionalCommit:
    """A parsed commit message.

    ``type`` and ``scope`` are ``None`` for non-conventional commits, whose
    ``subject`` is the first line of the message.  ``breaking_note`` holds the
    ``BREAKING CHANGE`` footer text, or ``None`` when there is no such footer.
    """

    type: str | None
    scope: str | None
    subject: str
    breaking: bool = False
    breaking_note: str | None = None
    conventional: bool = True


@dataclass(frozen=True)
class Release:
    """The outcome of :func:`build_release`.

    ``bump`` is the level the commits call for, before the pre-1.0 rule is
    applied, so ``0.3.1`` with a breaking change has ``bump == MAJOR`` and
    ``version == "0.4.0"``.
    """

    version: str
    bump: str | None
    notes: str


def parse_commit(message: str) -> ConventionalCommit:
    """Parse a raw commit message into a :class:`ConventionalCommit`."""
    lines = message.strip().splitlines()
    header = lines[0].strip() if lines else ""
    match = _HEADER_RE.match(header)
    if match is None:
        return ConventionalCommit(type=None, scope=None, subject=header, conventional=False)

    scope = match.group("scope")
    breaking_note = _breaking_footer(lines[1:])
    return ConventionalCommit(
        type=match.group("type").lower(),
        scope=scope.strip() if scope else None,
        subject=match.group("subject").strip(),
        breaking=match.group("bang") is not None or breaking_note is not None,
        breaking_note=breaking_note,
    )


def _breaking_footer(lines: Sequence[str]) -> str | None:
    """Return the text of the first breaking-change footer, if any.

    A footer value continues over following lines until a blank line or the
    next footer token.
    """
    note: list[str] | None = None
    for line in lines:
        footer = _FOOTER_RE.match(line)
        if note is not None:
            if not line.strip() or footer is not None:
                break
            note.append(line.strip())
        elif footer is not None and footer.group("token") in _BREAKING_TOKENS:
            note = [footer.group("value").strip()]
    if note is None:
        return None
    return " ".join(part for part in note if part)


def bump_for(commit: ConventionalCommit) -> str | None:
    """Return the SemVer bump a single commit calls for, or ``None``."""
    if not commit.conventional:
        return None
    if commit.breaking:
        return MAJOR
    if commit.type == "feat":
        return MINOR
    if commit.type == "fix":
        return PATCH
    return None


def next_version(base: str, commits: Iterable[str | ConventionalCommit]) -> str:
    """Return the version following ``base`` given ``commits``.

    ``base`` must be a plain ``MAJOR.MINOR.PATCH`` version; anything else
    raises :class:`ValueError`.  Returns ``base`` when no commit calls for a
    bump.
    """
    return _next_version(base, _bump_of(_parse_all(commits)))


def _next_version(base: str, bump: str | None) -> str:
    match = _VERSION_RE.match(base)
    if match is None:
        raise ValueError(f"invalid base version: {base!r}")
    major, minor, patch = (int(part) for part in match.groups())

    if bump == MAJOR and major == 0:
        bump = MINOR
    if bump == MAJOR:
        return f"{major + 1}.0.0"
    if bump == MINOR:
        return f"{major}.{minor + 1}.0"
    if bump == PATCH:
        return f"{major}.{minor}.{patch + 1}"
    return base


def _bump_of(commits: Iterable[ConventionalCommit]) -> str | None:
    return max((bump_for(commit) for commit in commits), key=_BUMP_RANK.__getitem__, default=None)


def _parse_all(commits: Iterable[str | ConventionalCommit]) -> list[ConventionalCommit]:
    return [c if isinstance(c, ConventionalCommit) else parse_commit(c) for c in commits]


def _section_of(commit: ConventionalCommit) -> str:
    if commit.conventional and commit.breaking:
        return BREAKING_SECTION
    if commit.type == "feat":
        return FEATURES_SECTION
    if commit.type == "fix":
        return FIXES_SECTION
    return OTHER_SECTION


def _entry(commit: ConventionalCommit, section: str) -> str:
    if not commit.conventional:
        return f"- {commit.subject}"
    if section == OTHER_SECTION:
        label = f"{commit.type}({commit.scope})" if commit.scope else commit.type
    else:
        label = commit.scope
    text = f"**{label}:** {commit.subject}" if label else commit.subject
    if section == BREAKING_SECTION and commit.breaking_note:
        text += f"\n  {commit.breaking_note}"
    return f"- {text}"


def _sort_key(commit: ConventionalCommit) -> tuple[str, str, str]:
    return (commit.type or "", commit.scope or "", commit.subject)


def render_release_notes(version: str, commits: Iterable[str | ConventionalCommit]) -> str:
    """Render Markdown release notes for ``version``, grouped by section."""
    grouped: dict[str, list[ConventionalCommit]] = {section: [] for section in SECTIONS}
    for commit in _parse_all(commits):
        grouped[_section_of(commit)].append(commit)

    parts = [f"## {version}"]
    for section in SECTIONS:
        entries = sorted(grouped[section], key=_sort_key)
        if entries:
            body = "\n".join(_entry(commit, section) for commit in entries)
            parts.append(f"### {section}\n\n{body}")
    if len(parts) == 1:
        parts.append("_No changes._")
    return "\n\n".join(parts) + "\n"


def build_release(base: str, commits: Iterable[str | ConventionalCommit]) -> Release:
    """Compute the next version and its release notes in one pass."""
    parsed = _parse_all(commits)
    bump = _bump_of(parsed)
    version = _next_version(base, bump)
    return Release(version=version, bump=bump, notes=render_release_notes(version, parsed))
