"""Parse Conventional Commits and build SemVer release notes.

Pure standard library.  Three entry points:

- :func:`parse_commit` turns one commit message into a :class:`Commit`.  The
  header must look like ``type(scope)!: subject``; the scope and ``!`` are
  optional.  A ``BREAKING CHANGE:`` (or ``BREAKING-CHANGE:``) footer in the
  body also marks the commit as breaking and supplies its description.
  Messages whose header does not match are kept as non-conventional commits.
- :func:`next_version` bumps a ``MAJOR.MINOR.PATCH`` base version from a list
  of commit messages.  From ``1.0.0`` on, breaking changes bump major,
  ``feat`` bumps minor and ``fix``/``perf`` bump patch.  Below ``1.0.0`` the
  public API is not yet stable, so breaking changes and features bump minor
  and fixes bump patch; nothing ever moves ``0.x`` to ``1.0.0``.  Without a
  releasable commit the base version is returned unchanged.
- :func:`render_release_notes` renders grouped Markdown.  Sections appear in
  :data:`SECTIONS` order and empty sections are omitted.  Entries inside a
  section are sorted by scope, then text, so the same commits always render
  the same notes regardless of input order.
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

_PATCH_TYPES = frozenset({"fix", "perf"})

_HEADER_RE = re.compile(
    r"^(?P<type>[A-Za-z][A-Za-z0-9-]*)"
    r"(?:\((?P<scope>[^()\s][^()]*)\))?"
    r"(?P<bang>!)?"
    r": (?P<subject>\S.*)$"
)
_BREAKING_FOOTER_RE = re.compile(r"^BREAKING[ -]CHANGE: ?(?P<note>.*)$")
_FOOTER_RE = re.compile(r"^(?:[A-Za-z][A-Za-z0-9-]*|BREAKING CHANGE)(?:: | #)")
_VERSION_RE = re.compile(r"^(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)$")


@dataclass(frozen=True)
class Commit:
    """One parsed commit message.

    ``type`` is lower-cased and ``scope`` is ``None`` when absent.  For a
    non-conventional commit ``conventional`` is ``False``, ``type`` is empty
    and ``subject`` holds the whole first line.  ``breaking_note`` is the
    ``BREAKING CHANGE`` footer text, or ``None`` without such a footer.
    """

    type: str
    scope: str | None
    subject: str
    breaking: bool
    breaking_note: str | None
    conventional: bool


def parse_commit(message: str) -> Commit:
    """Parse a commit ``message``; raise ``ValueError`` if it is blank."""
    if not isinstance(message, str):
        raise TypeError("commit message must be a string")
    lines = message.strip().splitlines()
    if not lines:
        raise ValueError("commit message is empty")
    header = lines[0].strip()
    match = _HEADER_RE.match(header)
    if match is None:
        return Commit(
            type="",
            scope=None,
            subject=header,
            breaking=False,
            breaking_note=None,
            conventional=False,
        )
    scope = match.group("scope")
    note = _breaking_note(lines[1:])
    return Commit(
        type=match.group("type").lower(),
        scope=scope.strip() if scope else None,
        subject=match.group("subject").strip(),
        breaking=bool(match.group("bang")) or note is not None,
        breaking_note=note,
        conventional=True,
    )


def _breaking_note(body: list[str]) -> str | None:
    """Return the ``BREAKING CHANGE`` footer text in ``body``, if any.

    The note runs until a blank line or the next footer token.
    """
    for index, line in enumerate(body):
        match = _BREAKING_FOOTER_RE.match(line)
        if match is None:
            continue
        parts = [match.group("note").strip()]
        for follow in body[index + 1 :]:
            if not follow.strip() or _FOOTER_RE.match(follow):
                break
            parts.append(follow.strip())
        return " ".join(part for part in parts if part)
    return None


def _parse_version(version: str) -> tuple[int, int, int]:
    match = _VERSION_RE.match(version) if isinstance(version, str) else None
    if match is None:
        raise ValueError(f"not a MAJOR.MINOR.PATCH version: {version!r}")
    major, minor, patch = (int(part) for part in match.groups())
    return major, minor, patch


def next_version(base: str, messages: Iterable[str]) -> str:
    """Return the version following ``base`` after the commit ``messages``."""
    major, minor, patch = _parse_version(base)
    commits = [parse_commit(message) for message in messages]
    conventional = [commit for commit in commits if commit.conventional]
    if any(commit.breaking for commit in conventional):
        if major == 0:
            return f"0.{minor + 1}.0"
        return f"{major + 1}.0.0"
    if any(commit.type == "feat" for commit in conventional):
        return f"{major}.{minor + 1}.0"
    if any(commit.type in _PATCH_TYPES for commit in conventional):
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


def _entry_text(commit: Commit) -> str:
    if commit.breaking and commit.breaking_note:
        return f"{commit.subject} ({commit.breaking_note})"
    return commit.subject


def render_release_notes(version: str, messages: Iterable[str]) -> str:
    """Render Markdown release notes for ``version`` from commit ``messages``.

    Each commit appears once: breaking commits only under
    :data:`BREAKING`, non-conventional commits under :data:`OTHER`.
    """
    grouped: dict[str, list[tuple[str, str]]] = {title: [] for title in SECTIONS}
    for message in messages:
        commit = parse_commit(message)
        grouped[_section(commit)].append((commit.scope or "", _entry_text(commit)))

    lines = [f"## {version}"]
    for title in SECTIONS:
        entries = sorted(grouped[title])
        if not entries:
            continue
        lines += ["", f"### {title}", ""]
        for scope, text in entries:
            prefix = f"**{scope}:** " if scope else ""
            lines.append(f"- {prefix}{text}")
    if len(lines) == 1:
        lines += ["", "No changes."]
    return "\n".join(lines) + "\n"
