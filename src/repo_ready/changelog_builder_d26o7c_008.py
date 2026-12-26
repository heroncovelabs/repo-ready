"""Parse Conventional Commits and build SemVer bumps and release notes.

Pure standard library.  :func:`parse_commit` turns one commit message into a
:class:`ParsedCommit`; messages whose header is not ``type(scope)!: subject``
are kept as non-conventional commits rather than rejected.

:func:`next_version` derives the next ``MAJOR.MINOR.PATCH`` version from a base
version and a list of commit messages:

- a breaking change bumps major, ``feat`` bumps minor, ``fix``/``perf`` bump
  patch, and anything else leaves the version unchanged;
- before 1.0.0 (``0.x``) a breaking change bumps minor instead of major.

:func:`render_release_notes` renders Markdown sections in :data:`SECTIONS`
order.  Every commit appears in exactly one section, entries within a section
are sorted by scope then text, and empty sections are omitted, so the same set
of commits always yields the same notes regardless of input order.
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

#: Release-note section titles, in render order.
BREAKING = "Breaking Changes"
FEATURES = "Features"
FIXES = "Bug Fixes"
OTHER = "Other Changes"
SECTIONS: tuple[str, ...] = (BREAKING, FEATURES, FIXES, OTHER)

_HEADER = re.compile(
    r"^(?P<type>[A-Za-z][\w-]*)"
    r"(?:\((?P<scope>[^()\s][^()]*)\))?"
    r"(?P<bang>!)?: (?P<subject>\S.*)$"
)
_BREAKING_FOOTER = re.compile(r"^BREAKING[ -]CHANGE: ?(?P<note>.*)$")
_FOOTER_TOKEN = re.compile(r"^(?:BREAKING[ -]CHANGE|[\w-]+)(?:: | #)")
_VERSION = re.compile(r"^v?(?P<major>0|[1-9]\d*)\.(?P<minor>0|[1-9]\d*)\.(?P<patch>0|[1-9]\d*)$")

_PATCH_TYPES = frozenset({"fix", "perf"})
_LEVELS = ("patch", "minor", "major")


@dataclass(frozen=True)
class ParsedCommit:
    """One commit message, split into its Conventional Commit parts.

    ``type`` is ``None`` for non-conventional messages; their ``subject`` is
    the first line of the message as written.
    """

    type: str | None
    scope: str | None
    subject: str
    breaking: bool = False
    breaking_note: str | None = None

    @property
    def conventional(self) -> bool:
        return self.type is not None


def parse_commit(message: str) -> ParsedCommit:
    """Parse ``message`` as a Conventional Commit.

    The type is lower-cased; scope and subject are stripped.  A ``!`` before
    the colon or a ``BREAKING CHANGE:``/``BREAKING-CHANGE:`` footer marks the
    commit as breaking; the footer text (with continuation lines) becomes
    ``breaking_note``.
    """
    lines = message.strip().splitlines()
    header = lines[0].strip() if lines else ""
    match = _HEADER.match(header)
    if match is None:
        return ParsedCommit(type=None, scope=None, subject=header)

    note = _breaking_note(lines[1:])
    scope = match.group("scope")
    return ParsedCommit(
        type=match.group("type").lower(),
        scope=scope.strip() if scope else None,
        subject=match.group("subject").strip(),
        breaking=bool(match.group("bang")) or note is not None,
        breaking_note=note or None,
    )


def _breaking_note(body: list[str]) -> str | None:
    """Return the ``BREAKING CHANGE`` footer text, or ``None`` if absent."""
    for index, line in enumerate(body):
        found = _BREAKING_FOOTER.match(line.strip())
        if found is None:
            continue
        parts = [found.group("note").strip()]
        for extra in body[index + 1 :]:
            extra = extra.strip()
            if not extra or _FOOTER_TOKEN.match(extra):
                break
            parts.append(extra)
        return " ".join(part for part in parts if part)
    return None


def _parse_version(version: str) -> tuple[int, int, int]:
    match = _VERSION.match(version.strip())
    if match is None:
        raise ValueError(f"not a MAJOR.MINOR.PATCH version: {version!r}")
    return int(match.group("major")), int(match.group("minor")), int(match.group("patch"))


def bump_level(commits: Iterable[ParsedCommit]) -> str | None:
    """Return the highest bump (``"major"``, ``"minor"``, ``"patch"``) or ``None``."""
    best = -1
    for commit in commits:
        if commit.breaking:
            level = 2
        elif commit.type == "feat":
            level = 1
        elif commit.type in _PATCH_TYPES:
            level = 0
        else:
            continue
        best = max(best, level)
    return _LEVELS[best] if best >= 0 else None


def next_version(base_version: str, messages: Iterable[str]) -> str:
    """Return the version following ``base_version`` given commit ``messages``.

    A leading ``v`` on ``base_version`` is accepted and dropped.  Raises
    :class:`ValueError` if ``base_version`` is not ``MAJOR.MINOR.PATCH``.
    """
    major, minor, patch = _parse_version(base_version)
    level = bump_level(parse_commit(message) for message in messages)
    if level == "major" and major == 0:
        level = "minor"
    if level == "major":
        return f"{major + 1}.0.0"
    if level == "minor":
        return f"{major}.{minor + 1}.0"
    if level == "patch":
        return f"{major}.{minor}.{patch + 1}"
    return f"{major}.{minor}.{patch}"


def _section(commit: ParsedCommit) -> str:
    if commit.breaking:
        return BREAKING
    if commit.type == "feat":
        return FEATURES
    if commit.type == "fix":
        return FIXES
    return OTHER


def _entry(commit: ParsedCommit, section: str) -> str:
    if not commit.conventional:
        return commit.subject
    text = commit.breaking_note if section == BREAKING and commit.breaking_note else commit.subject
    if section == OTHER:
        text = f"{commit.type}: {text}"
    return f"**{commit.scope}:** {text}" if commit.scope else text


def render_release_notes(version: str, messages: Iterable[str]) -> str:
    """Render Markdown release notes for ``version`` from commit ``messages``."""
    grouped: dict[str, list[tuple[str, str]]] = {section: [] for section in SECTIONS}
    for message in messages:
        commit = parse_commit(message)
        if not commit.subject:
            continue
        section = _section(commit)
        grouped[section].append((commit.scope or "", _entry(commit, section)))

    lines = [f"## {version}"]
    for section in SECTIONS:
        entries = sorted(grouped[section])
        if not entries:
            continue
        lines += ["", f"### {section}", ""]
        lines += [f"- {text}" for _, text in entries]
    if len(lines) == 1:
        lines += ["", "No changes."]
    return "\n".join(lines) + "\n"
