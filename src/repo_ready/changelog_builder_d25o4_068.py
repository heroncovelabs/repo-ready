"""Parse Conventional Commits and build SemVer release notes.

Pure standard library.  :func:`parse_commit` turns a commit message into a
:class:`ConventionalCommit`; messages whose header does not follow
``type(scope)!: subject`` are kept as non-conventional commits instead of
raising.  :func:`next_version` derives the next ``MAJOR.MINOR.PATCH`` version
from a base version and a commit list, and :func:`render_release_notes`
renders grouped Markdown release notes.

Bump rules: a breaking change bumps major, ``feat`` bumps minor, ``fix`` and
``perf`` bump patch, and anything else leaves the version unchanged.  Before
1.0.0 every bump shifts down one level (breaking bumps minor, ``feat`` bumps
patch), because in ``0.y.z`` the minor component signals incompatibility.

Release notes list sections in :data:`SECTIONS` order and sort entries by
scope then subject, so the same commits always render the same Markdown
regardless of input order.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass

__all__ = [
    "SECTIONS",
    "ConventionalCommit",
    "next_version",
    "parse_commit",
    "render_release_notes",
]

#: Release-note section titles, in render order.
SECTIONS: tuple[str, ...] = ("Breaking Changes", "Features", "Bug Fixes", "Other Changes")

_HEADER = re.compile(
    r"^(?P<type>[A-Za-z][A-Za-z0-9-]*)"
    r"(?:\((?P<scope>[^()\r\n]+)\))?"
    r"(?P<bang>!)?"
    r": (?P<subject>\S.*)$"
)
_BREAKING_FOOTER = re.compile(r"^BREAKING[ -]CHANGE: *(?P<note>.*)$")
_VERSION = re.compile(
    r"^(?P<prefix>v?)(?P<major>0|[1-9]\d*)\.(?P<minor>0|[1-9]\d*)\.(?P<patch>0|[1-9]\d*)$"
)

# Bump levels, most significant first.
_MAJOR, _MINOR, _PATCH = 0, 1, 2
_PATCH_TYPES = frozenset({"fix", "perf"})


@dataclass(frozen=True)
class ConventionalCommit:
    """One parsed commit.

    ``type`` is lower-cased and ``None`` for non-conventional commits, whose
    ``subject`` is the first line of the message.  ``breaking_note`` holds the
    first ``BREAKING CHANGE`` footer's text, if any.
    """

    type: str | None
    scope: str | None
    subject: str
    breaking: bool = False
    breaking_note: str | None = None

    @property
    def conventional(self) -> bool:
        return self.type is not None


def parse_commit(message: str) -> ConventionalCommit:
    """Parse ``message`` as a Conventional Commit.

    Raises :class:`ValueError` when the message is blank.
    """
    lines = message.strip().splitlines()
    if not lines:
        raise ValueError("commit message is empty")
    header = lines[0].strip()
    match = _HEADER.match(header)
    if match is None:
        return ConventionalCommit(type=None, scope=None, subject=header)

    footers = [_BREAKING_FOOTER.match(line.strip()) for line in lines[1:]]
    notes = [footer.group("note").strip() for footer in footers if footer is not None]
    scope = match.group("scope")
    return ConventionalCommit(
        type=match.group("type").lower(),
        scope=scope.strip() if scope else None,
        subject=match.group("subject").strip(),
        breaking=bool(match.group("bang")) or bool(notes),
        breaking_note=(notes[0] or None) if notes else None,
    )


def _coerce(commit: ConventionalCommit | str) -> ConventionalCommit:
    return commit if isinstance(commit, ConventionalCommit) else parse_commit(commit)


def _bump_level(commit: ConventionalCommit) -> int | None:
    if commit.breaking:
        return _MAJOR
    if commit.type == "feat":
        return _MINOR
    if commit.type in _PATCH_TYPES:
        return _PATCH
    return None


def next_version(base: str, commits: Iterable[ConventionalCommit | str]) -> str:
    """Return the version following ``base`` after releasing ``commits``.

    ``base`` must be ``MAJOR.MINOR.PATCH`` with an optional ``v`` prefix,
    which is preserved.  Commits may be messages or parsed commits.  Returns
    ``base`` unchanged when no commit warrants a release.
    """
    match = _VERSION.match(base.strip())
    if match is None:
        raise ValueError(f"invalid base version: {base!r}")
    major, minor, patch = (int(match.group(name)) for name in ("major", "minor", "patch"))

    levels = [_bump_level(_coerce(commit)) for commit in commits]
    relevant = [level for level in levels if level is not None]
    if not relevant:
        return base.strip()
    level = min(relevant)
    if major == 0:
        level = min(level + 1, _PATCH)

    if level == _MAJOR:
        major, minor, patch = major + 1, 0, 0
    elif level == _MINOR:
        minor, patch = minor + 1, 0
    else:
        patch += 1
    return f"{match.group('prefix')}{major}.{minor}.{patch}"


def _section(commit: ConventionalCommit) -> str:
    if commit.breaking:
        return "Breaking Changes"
    if commit.type == "feat":
        return "Features"
    if commit.type == "fix":
        return "Bug Fixes"
    return "Other Changes"


def _entry(commit: ConventionalCommit, section: str) -> str:
    text = commit.subject
    if section == "Other Changes" and commit.conventional:
        text = f"{commit.type}: {text}"
    if commit.scope:
        text = f"**{commit.scope}:** {text}"
    if section == "Breaking Changes" and commit.breaking_note:
        text = f"{text}\n  - {commit.breaking_note}"
    return f"- {text}"


def render_release_notes(
    version: str,
    commits: Iterable[ConventionalCommit | str],
    date: str | None = None,
) -> str:
    """Render Markdown release notes for ``version`` from ``commits``.

    Each commit lands in exactly one section; breaking commits are listed only
    under "Breaking Changes".  Empty sections are omitted.
    """
    grouped: dict[str, list[ConventionalCommit]] = {title: [] for title in SECTIONS}
    for commit in map(_coerce, commits):
        grouped[_section(commit)].append(commit)

    title = f"## {version} ({date})" if date else f"## {version}"
    parts = [title]
    for section in SECTIONS:
        entries = sorted(grouped[section], key=lambda c: (c.scope or "", c.type or "", c.subject))
        if entries:
            parts.append(f"### {section}\n\n" + "\n".join(_entry(c, section) for c in entries))
    if len(parts) == 1:
        parts.append("_No changes._")
    return "\n\n".join(parts) + "\n"
