"""Parse Conventional Commits and build SemVer release notes from them.

Pure standard library.  Three building blocks:

- :func:`parse_commit` turns one commit message into a :class:`Commit`.  The
  header must look like ``type(scope)!: subject`` (scope and ``!`` optional);
  a ``BREAKING CHANGE:`` or ``BREAKING-CHANGE:`` footer also marks the commit
  as breaking.  Messages that do not follow the format are kept as
  non-conventional commits instead of raising.
- :func:`next_version` computes the next ``MAJOR.MINOR.PATCH`` version from a
  base version and parsed commits.  From 1.0.0 on, breaking changes bump
  major, features bump minor and fixes bump patch.  Before 1.0.0 everything
  shifts down one level: breaking changes bump minor, while features and
  fixes bump patch.  Other commits leave the version unchanged.
- :func:`render_release_notes` renders grouped Markdown sections in a fixed
  order (:data:`SECTION_TITLES`); entries within a section are sorted by
  scope, then subject, so the output does not depend on commit order.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass

__all__ = [
    "BREAKING",
    "FEATURES",
    "FIXES",
    "OTHER",
    "SECTION_TITLES",
    "Commit",
    "next_version",
    "parse_commit",
    "render_release_notes",
]

#: Release note sections, in render order.
BREAKING = "breaking"
FEATURES = "features"
FIXES = "fixes"
OTHER = "other"
SECTION_TITLES: dict[str, str] = {
    BREAKING: "Breaking Changes",
    FEATURES: "Features",
    FIXES: "Bug Fixes",
    OTHER: "Other Changes",
}

_HEADER = re.compile(
    r"^(?P<type>[A-Za-z][\w-]*)(?:\((?P<scope>[^()\s][^()]*)\))?(?P<bang>!)?: (?P<subject>\S.*)$"
)
_BREAKING_FOOTER = re.compile(r"^BREAKING[ -]CHANGE: ?(?P<note>.*)$")
_FOOTER_TOKEN = re.compile(r"^(?:[\w-]+|BREAKING CHANGE)(?:: | #)")
_VERSION = re.compile(r"^(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)$")


@dataclass(frozen=True)
class Commit:
    """One parsed commit message.

    ``type`` is lower-cased and empty for non-conventional commits, whose
    ``subject`` is their first line.  ``breaking_note`` holds the
    ``BREAKING CHANGE`` footer text, or is empty when there is none.
    """

    type: str
    scope: str | None
    subject: str
    breaking: bool
    breaking_note: str
    conventional: bool

    @property
    def section(self) -> str:
        """The release note section this commit belongs to."""
        if self.breaking:
            return BREAKING
        if self.type == "feat":
            return FEATURES
        if self.type == "fix":
            return FIXES
        return OTHER


def _breaking_note(body_lines: Sequence[str]) -> str | None:
    """Return the ``BREAKING CHANGE`` footer text, or ``None`` if absent."""
    for index, line in enumerate(body_lines):
        match = _BREAKING_FOOTER.match(line)
        if match is None:
            continue
        parts = [match.group("note").strip()]
        for continuation in body_lines[index + 1 :]:
            if not continuation.strip() or _FOOTER_TOKEN.match(continuation):
                break
            parts.append(continuation.strip())
        return " ".join(part for part in parts if part)
    return None


def parse_commit(message: str) -> Commit:
    """Parse one commit message into a :class:`Commit`."""
    if not isinstance(message, str):
        raise TypeError("commit message must be a string")
    lines = message.strip().splitlines()
    header = lines[0].strip() if lines else ""
    match = _HEADER.match(header)
    if match is None:
        return Commit(
            type="",
            scope=None,
            subject=header,
            breaking=False,
            breaking_note="",
            conventional=False,
        )
    note = _breaking_note(lines[1:])
    scope = match.group("scope")
    return Commit(
        type=match.group("type").lower(),
        scope=scope.strip() if scope else None,
        subject=match.group("subject").strip(),
        breaking=bool(match.group("bang")) or note is not None,
        breaking_note=note or "",
        conventional=True,
    )


def next_version(base: str, commits: Sequence[Commit]) -> str:
    """Return the version that follows ``base`` given ``commits``.

    ``base`` must be a plain ``MAJOR.MINOR.PATCH`` string; anything else
    raises :class:`ValueError`.
    """
    match = _VERSION.match(base) if isinstance(base, str) else None
    if match is None:
        raise ValueError(f"invalid base version: {base!r}")
    major, minor, patch = (int(part) for part in match.groups())
    sections = {commit.section for commit in commits}
    if major == 0:
        if BREAKING in sections:
            return f"0.{minor + 1}.0"
        if sections & {FEATURES, FIXES}:
            return f"0.{minor}.{patch + 1}"
        return base
    if BREAKING in sections:
        return f"{major + 1}.0.0"
    if FEATURES in sections:
        return f"{major}.{minor + 1}.0"
    if FIXES in sections:
        return f"{major}.{minor}.{patch + 1}"
    return base


def _entry(commit: Commit) -> str:
    text = commit.breaking_note if commit.section == BREAKING and commit.breaking_note else commit.subject
    if commit.scope:
        return f"- **{commit.scope}:** {text}"
    return f"- {text}"


def render_release_notes(version: str, commits: Sequence[Commit]) -> str:
    """Render Markdown release notes for ``version`` from ``commits``.

    Empty sections are omitted; a release without commits renders only its
    heading.
    """
    lines = [f"## {version}"]
    for section, title in SECTION_TITLES.items():
        members = sorted(
            (commit for commit in commits if commit.section == section),
            key=lambda commit: (commit.scope or "", commit.subject, commit.breaking_note),
        )
        if not members:
            continue
        lines.extend(["", f"### {title}", ""])
        lines.extend(_entry(commit) for commit in members)
    return "\n".join(lines) + "\n"
