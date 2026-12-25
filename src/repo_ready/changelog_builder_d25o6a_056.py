"""Conventional Commits parser and deterministic SemVer release-notes builder.

``parse_commit`` splits a commit message following the `Conventional Commits
<https://www.conventionalcommits.org/>`_ specification into its type,
optional scope, breaking-change marker (``!`` or a ``BREAKING CHANGE:`` /
``BREAKING-CHANGE:`` footer) and subject.  Messages that do not follow the
convention are still returned, flagged with ``conventional=False``.

``next_version`` derives the next ``MAJOR.MINOR.PATCH`` version from a base
version and a list of commits:

- a breaking change bumps the major version (the minor version while the
  base is ``0.x``, where the public API is not yet stable);
- a ``feat`` commit bumps the minor version;
- a ``fix`` or ``perf`` commit bumps the patch version;
- anything else leaves the version unchanged.

``render_release_notes`` produces grouped Markdown with sections in a fixed
order (breaking changes, features, fixes, other changes) and entries sorted
by scope and subject, so the output does not depend on commit order.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass

__all__ = [
    "ConventionalCommit",
    "next_version",
    "parse_commit",
    "render_release_notes",
]

_HEADER_RE = re.compile(
    r"^(?P<type>[A-Za-z][A-Za-z0-9-]*)"
    r"(?:\((?P<scope>[^()\r\n]*)\))?"
    r"(?P<breaking>!)?"
    r":[ \t]+(?P<subject>\S.*?)[ \t]*$"
)
_BREAKING_FOOTER_RE = re.compile(
    r"^BREAKING[ -]CHANGE:[ \t]*(?P<description>.*?)[ \t]*$"
)
_VERSION_RE = re.compile(r"^(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)$")

_MINOR_TYPES = frozenset({"feat"})
_PATCH_TYPES = frozenset({"fix", "perf"})

_NO_BUMP, _PATCH, _MINOR, _MAJOR = range(4)


@dataclass(frozen=True)
class ConventionalCommit:
    """A parsed commit message.

    ``type`` and ``scope`` are ``None`` for non-conventional messages, whose
    ``subject`` is the first line of the message.  ``breaking_description``
    holds the text of a ``BREAKING CHANGE`` footer when one is present.
    """

    subject: str
    type: str | None = None
    scope: str | None = None
    breaking: bool = False
    breaking_description: str | None = None
    conventional: bool = False


def parse_commit(message: str) -> ConventionalCommit:
    """Parse a commit ``message`` into a :class:`ConventionalCommit`."""
    lines = message.strip().splitlines()
    if not lines:
        raise ValueError("commit message is empty")

    header = lines[0].strip()
    match = _HEADER_RE.match(header)
    if match is None:
        return ConventionalCommit(subject=header)

    footer = next(
        (m for m in map(_BREAKING_FOOTER_RE.match, lines[1:]) if m is not None), None
    )
    scope = (match.group("scope") or "").strip() or None
    return ConventionalCommit(
        subject=match.group("subject"),
        type=match.group("type").lower(),
        scope=scope,
        breaking=match.group("breaking") is not None or footer is not None,
        breaking_description=(footer.group("description") or None) if footer else None,
        conventional=True,
    )


def _bump_level(commit: ConventionalCommit) -> int:
    if commit.breaking:
        return _MAJOR
    if commit.type in _MINOR_TYPES:
        return _MINOR
    if commit.type in _PATCH_TYPES:
        return _PATCH
    return _NO_BUMP


def next_version(base: str, messages: Iterable[str]) -> str:
    """Return the version following ``base`` given the commit ``messages``.

    ``base`` must be a plain ``MAJOR.MINOR.PATCH`` version.  While the major
    version is ``0``, breaking changes bump the minor version instead of the
    major version.  If no commit warrants a release, ``base`` is returned.
    """
    match = _VERSION_RE.match(base.strip())
    if match is None:
        raise ValueError(f"invalid base version: {base!r}")
    major, minor, patch = (int(part) for part in match.groups())

    level = max((_bump_level(parse_commit(m)) for m in messages), default=_NO_BUMP)
    if level == _MAJOR and major == 0:
        level = _MINOR

    if level == _MAJOR:
        return f"{major + 1}.0.0"
    if level == _MINOR:
        return f"{major}.{minor + 1}.0"
    if level == _PATCH:
        return f"{major}.{minor}.{patch + 1}"
    return f"{major}.{minor}.{patch}"


def _entry(commit: ConventionalCommit, text: str) -> str:
    if commit.scope:
        return f"- **{commit.scope}:** {text}"
    return f"- {text}"


def _sort_key(commit: ConventionalCommit) -> tuple[str, str, str, str]:
    return (
        commit.scope or "",
        commit.subject,
        commit.type or "",
        commit.breaking_description or "",
    )


def render_release_notes(
    version: str, messages: Iterable[str], date: str | None = None
) -> str:
    """Render grouped Markdown release notes for ``version``.

    Breaking commits are listed only under "Breaking Changes", using their
    footer description when present.  Non-conventional commits and
    conventional types other than ``feat``/``fix`` go under "Other Changes".
    Empty sections are omitted.
    """
    commits = sorted((parse_commit(m) for m in messages), key=_sort_key)

    breaking = [
        _entry(c, c.breaking_description or c.subject) for c in commits if c.breaking
    ]
    features = [_entry(c, c.subject) for c in commits if not c.breaking and c.type == "feat"]
    fixes = [_entry(c, c.subject) for c in commits if not c.breaking and c.type == "fix"]
    other = [
        _entry(c, c.subject)
        for c in commits
        if not c.breaking and c.type not in ("feat", "fix")
    ]

    title = f"## {version} - {date}" if date else f"## {version}"
    parts = [title]
    for heading, entries in (
        ("Breaking Changes", breaking),
        ("Features", features),
        ("Bug Fixes", fixes),
        ("Other Changes", other),
    ):
        if entries:
            parts.append(f"### {heading}\n\n" + "\n".join(entries))
    return "\n\n".join(parts) + "\n"
