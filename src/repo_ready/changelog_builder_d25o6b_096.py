"""Parse Conventional Commits and build SemVer release notes.

Pure standard library.  Three entry points:

- :func:`parse_commit` turns one commit message into a :class:`Commit`.  A
  message whose first line is not ``type(scope)!: subject`` is kept as a
  non-conventional commit (``conventional`` is ``False``) so that it can
  still be listed under "Other Changes".
- :func:`next_version` computes the next ``MAJOR.MINOR.PATCH`` version from a
  base version and commit messages.  A breaking change bumps major, a
  ``feat`` bumps minor and a ``fix`` bumps patch; anything else leaves the
  version unchanged.  Before 1.0.0 the public API is unstable, so a breaking
  change bumps minor instead of major (``0.3.1`` -> ``0.4.0``).
- :func:`render_release_notes` renders grouped Markdown.  Sections appear in
  :data:`SECTIONS` order, empty sections are omitted and entries are sorted
  by scope then subject, so the output does not depend on commit order.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass

__all__ = [
    "SECTIONS",
    "Commit",
    "next_version",
    "parse_commit",
    "render_release_notes",
]

#: Release-note section titles, in render order.
BREAKING_SECTION = "Breaking Changes"
FEATURES_SECTION = "Features"
FIXES_SECTION = "Bug Fixes"
OTHER_SECTION = "Other Changes"
SECTIONS: tuple[str, ...] = (BREAKING_SECTION, FEATURES_SECTION, FIXES_SECTION, OTHER_SECTION)

_HEADER = re.compile(
    r"^(?P<type>[A-Za-z]+)(?:\((?P<scope>[^()\s][^()]*)\))?(?P<bang>!)?: (?P<subject>\S.*)$"
)
_BREAKING_FOOTER = re.compile(r"^BREAKING[ -]CHANGE: (?P<note>\S.*)$")
_FOOTER = re.compile(r"^(?:[\w-]+|BREAKING CHANGE)(?:: | #)")
_VERSION = re.compile(r"^v?(?P<major>0|[1-9]\d*)\.(?P<minor>0|[1-9]\d*)\.(?P<patch>0|[1-9]\d*)$")


@dataclass(frozen=True)
class Commit:
    """One parsed commit message.

    ``type`` is lower-cased and empty for non-conventional commits.
    ``breaking_note`` holds the ``BREAKING CHANGE`` footer text, if any.
    """

    type: str
    scope: str | None
    subject: str
    breaking: bool
    breaking_note: str | None
    conventional: bool


def parse_commit(message: str) -> Commit:
    """Parse ``message``; raise :class:`ValueError` if it is blank."""
    lines = message.strip().splitlines()
    if not lines:
        raise ValueError("commit message is empty")
    header = lines[0].strip()
    match = _HEADER.match(header)
    if match is None:
        return Commit(
            type="",
            scope=None,
            subject=header,
            breaking=False,
            breaking_note=None,
            conventional=False,
        )
    note = _breaking_note(lines[1:])
    scope = match.group("scope")
    return Commit(
        type=match.group("type").lower(),
        scope=scope.strip() if scope else None,
        subject=match.group("subject").strip(),
        breaking=bool(match.group("bang")) or note is not None,
        breaking_note=note,
        conventional=True,
    )


def _breaking_note(body: list[str]) -> str | None:
    """Return the ``BREAKING CHANGE`` footer text, joining continuation lines."""
    for index, line in enumerate(body):
        match = _BREAKING_FOOTER.match(line.strip())
        if match is None:
            continue
        parts = [match.group("note").strip()]
        for continuation in body[index + 1 :]:
            text = continuation.strip()
            if not text or _FOOTER.match(text):
                break
            parts.append(text)
        return " ".join(parts)
    return None


def next_version(base: str, messages: Iterable[str]) -> str:
    """Return the version following ``base`` for ``messages``.

    ``base`` is ``MAJOR.MINOR.PATCH`` with an optional ``v`` prefix; the result
    never carries the prefix.  Raise :class:`ValueError` for any other format.
    """
    match = _VERSION.match(base.strip())
    if match is None:
        raise ValueError(f"not a MAJOR.MINOR.PATCH version: {base!r}")
    major, minor, patch = (int(match.group(part)) for part in ("major", "minor", "patch"))

    commits = [parse_commit(message) for message in messages]
    if any(commit.breaking for commit in commits):
        if major == 0:
            return f"0.{minor + 1}.0"
        return f"{major + 1}.0.0"
    if any(commit.conventional and commit.type == "feat" for commit in commits):
        return f"{major}.{minor + 1}.0"
    if any(commit.conventional and commit.type == "fix" for commit in commits):
        return f"{major}.{minor}.{patch + 1}"
    return f"{major}.{minor}.{patch}"


def _section(commit: Commit) -> str:
    if commit.breaking:
        return BREAKING_SECTION
    if commit.conventional and commit.type == "feat":
        return FEATURES_SECTION
    if commit.conventional and commit.type == "fix":
        return FIXES_SECTION
    return OTHER_SECTION


def _sort_key(commit: Commit) -> tuple[str, str, str, str]:
    return (commit.scope or "", commit.subject, commit.type, commit.breaking_note or "")


def _entry(commit: Commit) -> str:
    line = f"- **{commit.scope}:** {commit.subject}" if commit.scope else f"- {commit.subject}"
    if commit.breaking_note:
        line += f"\n  - {commit.breaking_note}"
    return line


def render_release_notes(version: str, messages: Iterable[str], date: str | None = None) -> str:
    """Render Markdown release notes for ``version`` from commit ``messages``.

    Each commit is listed in exactly one section; breaking commits go under
    "Breaking Changes" whatever their type.
    """
    grouped: dict[str, list[Commit]] = {section: [] for section in SECTIONS}
    for message in messages:
        commit = parse_commit(message)
        grouped[_section(commit)].append(commit)

    title = f"## {version} ({date})" if date else f"## {version}"
    blocks = [title]
    for section in SECTIONS:
        commits = sorted(grouped[section], key=_sort_key)
        if commits:
            blocks.append(f"### {section}\n\n" + "\n".join(_entry(commit) for commit in commits))
    if len(blocks) == 1:
        blocks.append("_No changes._")
    return "\n\n".join(blocks) + "\n"
