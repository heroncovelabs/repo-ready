"""Conventional Commits parsing and deterministic SemVer changelog building.

- :func:`parse_commit` parses one commit message into a :class:`ConventionalCommit`
  (type, optional scope, ``!`` breaking marker, ``BREAKING CHANGE`` footers and
  subject). Messages that do not follow the convention are kept with
  ``type=None`` and ``conventional=False``.
- :func:`next_version` computes the next SemVer version from a base
  ``MAJOR.MINOR.PATCH`` version and a commit list, including the pre-1.0 rules:
  while the major version is ``0`` a breaking change bumps the *minor* version
  and a feature bumps the *patch* version.
- :func:`render_release_notes` renders grouped Markdown release notes in the
  order: breaking changes, features, fixes, other changes.

Version rules (highest applicable bump wins):

==================  ============================  ===========================
Commit              Version >= 1.0.0              Version 0.x.y
==================  ============================  ===========================
breaking            major                         minor
``feat``            minor                         patch
``fix`` / ``perf``  patch                         patch
anything else       no bump                       no bump
==================  ============================  ===========================

Non-conventional commits never bump the version, but a non-conventional
message carrying a ``BREAKING CHANGE`` footer is still treated as breaking.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field

__all__ = [
    "ConventionalCommit",
    "parse_commit",
    "parse_commits",
    "next_version",
    "render_release_notes",
]

# ``type(scope)!: description`` per https://www.conventionalcommits.org/.
_HEADER_RE = re.compile(
    r"^(?P<type>[A-Za-z][A-Za-z0-9_-]*)"
    r"(?:\((?P<scope>[^()\r\n]*)\))?"
    r"(?P<bang>!)?"
    r":[ \t]+(?P<description>\S.*)$"
)
# Footer token ``BREAKING CHANGE:`` or ``BREAKING-CHANGE:`` at the start of a line.
_BREAKING_FOOTER_RE = re.compile(r"^BREAKING[ -]CHANGE:[ \t]*(?P<note>.*)$")
_BASE_VERSION_RE = re.compile(
    r"^v?(?P<major>0|[1-9]\d*)\.(?P<minor>0|[1-9]\d*)\.(?P<patch>0|[1-9]\d*)$"
)
_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")

FEATURE_TYPES = frozenset({"feat"})
FIX_TYPES = frozenset({"fix", "perf"})

_BUMP_NONE = 0
_BUMP_PATCH = 1
_BUMP_MINOR = 2
_BUMP_MAJOR = 3


@dataclass(frozen=True)
class ConventionalCommit:
    """One parsed commit message.

    ``type`` and ``scope`` are lower-cased ``type`` as written (not normalised
    further) and ``scope`` is ``None`` when absent. ``description`` is the
    subject text after ``": "``; for non-conventional messages it is the first
    line of the message. ``breaking_notes`` holds the text of every
    ``BREAKING CHANGE`` footer. ``breaking`` is true when the header carries
    ``!`` or at least one breaking footer is present.
    """

    raw: str
    type: str | None
    scope: str | None
    description: str
    body: str
    breaking: bool
    breaking_notes: tuple[str, ...] = field(default_factory=tuple)

    @property
    def conventional(self) -> bool:
        """``True`` when the subject follows the Conventional Commits header format."""
        return self.type is not None


def parse_commit(message: str) -> ConventionalCommit:
    """Parse one commit ``message`` (subject, optional body and footers)."""
    text = message.replace("\r\n", "\n").replace("\r", "\n").strip("\n")
    lines = text.split("\n") if text else [""]
    subject = lines[0].strip()
    rest = lines[1:]
    body = "\n".join(rest).strip("\n")

    notes: list[str] = []
    for line in rest:
        footer = _BREAKING_FOOTER_RE.match(line)
        if footer:
            notes.append(footer.group("note").strip())

    header = _HEADER_RE.match(subject)
    if header:
        commit_type = header.group("type").lower()
        scope = header.group("scope")
        if scope is not None:
            scope = scope.strip() or None
        return ConventionalCommit(
            raw=message,
            type=commit_type,
            scope=scope,
            description=header.group("description").strip(),
            body=body,
            breaking=bool(header.group("bang")) or bool(notes),
            breaking_notes=tuple(notes),
        )

    return ConventionalCommit(
        raw=message,
        type=None,
        scope=None,
        description=subject,
        body=body,
        breaking=bool(notes),
        breaking_notes=tuple(notes),
    )


def parse_commits(messages: Iterable[str]) -> list[ConventionalCommit]:
    """Parse every message in ``messages``, preserving input order."""
    return [parse_commit(message) for message in messages]


def _parse_base(base_version: str) -> tuple[int, int, int]:
    match = _BASE_VERSION_RE.match(base_version.strip())
    if not match:
        raise ValueError(f"base version must be MAJOR.MINOR.PATCH, got {base_version!r}")
    return int(match.group("major")), int(match.group("minor")), int(match.group("patch"))


def _bump_level(commit: ConventionalCommit) -> int:
    if commit.breaking:
        return _BUMP_MAJOR
    if commit.type in FEATURE_TYPES:
        return _BUMP_MINOR
    if commit.type in FIX_TYPES:
        return _BUMP_PATCH
    return _BUMP_NONE


def next_version(base_version: str, commits: Sequence[ConventionalCommit]) -> str:
    """Return the next version for ``base_version`` given ``commits``.

    ``commits`` may be :class:`ConventionalCommit` values or raw messages
    (strings are parsed with :func:`parse_commit`). When no commit calls for a
    release the base version is returned unchanged. A leading ``v`` on the base
    is accepted and dropped from the result.
    """
    major, minor, patch = _parse_base(base_version)
    parsed = [
        c if isinstance(c, ConventionalCommit) else parse_commit(c) for c in commits
    ]
    level = max((_bump_level(c) for c in parsed), default=_BUMP_NONE)

    if level == _BUMP_NONE:
        return f"{major}.{minor}.{patch}"

    if major == 0:
        # Pre-1.0: breaking changes bump the minor version, features the patch.
        if level == _BUMP_MAJOR:
            return f"0.{minor + 1}.0"
        return f"0.{minor}.{patch + 1}"

    if level == _BUMP_MAJOR:
        return f"{major + 1}.0.0"
    if level == _BUMP_MINOR:
        return f"{major}.{minor + 1}.0"
    return f"{major}.{minor}.{patch + 1}"


_SECTION_TITLES = (
    "Breaking Changes",
    "Features",
    "Bug Fixes",
    "Other Changes",
)


def _entry(commit: ConventionalCommit) -> str:
    text = commit.description
    if commit.scope:
        text = f"**{commit.scope}:** {text}"
    return f"- {text}"


def _section_of(commit: ConventionalCommit) -> str:
    if commit.breaking:
        return _SECTION_TITLES[0]
    if commit.type in FEATURE_TYPES:
        return _SECTION_TITLES[1]
    if commit.type in FIX_TYPES:
        return _SECTION_TITLES[2]
    return _SECTION_TITLES[3]


def render_release_notes(
    version: str,
    commits: Sequence[ConventionalCommit | str],
    date: str | None = None,
) -> str:
    """Render Markdown release notes for ``version``.

    The heading is ``## [version]`` or ``## [version] - date`` when ``date``
    (``YYYY-MM-DD``) is given. Sections appear in the order Breaking Changes,
    Features, Bug Fixes, Other Changes; empty sections are omitted and entries
    keep their input order within a section. A breaking commit appears only in
    the Breaking Changes section. Output ends with a single newline.
    """
    heading = f"## [{version.strip()}]"
    if date is not None:
        if not _DATE_RE.match(date):
            raise ValueError(f"date must be YYYY-MM-DD, got {date!r}")
        heading = f"{heading} - {date}"

    parsed = [
        c if isinstance(c, ConventionalCommit) else parse_commit(c) for c in commits
    ]
    groups: dict[str, list[str]] = {title: [] for title in _SECTION_TITLES}
    for commit in parsed:
        groups[_section_of(commit)].append(_entry(commit))

    lines = [heading, ""]
    for title in _SECTION_TITLES:
        if not groups[title]:
            continue
        lines.append(f"### {title}")
        lines.append("")
        lines.extend(groups[title])
        lines.append("")
    return "\n".join(lines).rstrip("\n") + "\n"
