"""Conventional Commits parser with deterministic SemVer and release notes.

- ``parse_commit`` splits a commit message into type, optional scope, the
  breaking ``!`` marker, ``BREAKING CHANGE`` footer and subject.  Messages
  that do not follow the convention are returned with ``type=None`` so they
  can still be listed under "Other Changes".
- ``next_version`` computes the next ``MAJOR.MINOR.PATCH`` from a base
  version and a commit list.  While the major version is ``0`` the public API
  is unstable, so each level is shifted down one step: breaking changes bump
  the minor version, features and fixes bump the patch version, and the major
  version is never changed.
- ``render_release_notes`` renders grouped Markdown with sections ordered as
  breaking changes, features, fixes and other changes.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable, Optional, Union

__all__ = [
    "ParsedCommit",
    "parse_commit",
    "parse_version",
    "next_version",
    "render_release_notes",
]

_HEADER_RE = re.compile(
    r"^(?P<type>[A-Za-z]+)"
    r"(?:\((?P<scope>[^()\r\n]*)\))?"
    r"(?P<bang>!)?"
    r":[ \t]+(?P<subject>\S.*?)[ \t]*$"
)
_FOOTER_RE = re.compile(r"^(?P<token>BREAKING[ -]CHANGE|[A-Za-z][A-Za-z-]*):(?:[ \t]*)(?P<value>.*)$")
_VERSION_RE = re.compile(r"^v?(?P<major>0|[1-9]\d*)\.(?P<minor>0|[1-9]\d*)\.(?P<patch>0|[1-9]\d*)$")

_FEATURE_TYPES = frozenset({"feat"})
_FIX_TYPES = frozenset({"fix"})


@dataclass(frozen=True)
class ParsedCommit:
    """A parsed commit message.

    ``type`` is ``None`` for non-conventional messages; ``subject`` then holds
    the first line of the message.
    """

    type: Optional[str]
    scope: Optional[str]
    subject: str
    breaking: bool = False
    breaking_description: Optional[str] = None
    body: str = ""
    raw: str = ""

    @property
    def conventional(self) -> bool:
        return self.type is not None


def parse_commit(message: str) -> ParsedCommit:
    """Parse a commit message into a :class:`ParsedCommit`.

    Raises :class:`ValueError` for ``None``, empty or whitespace-only messages.
    """
    if message is None or not str(message).strip():
        raise ValueError("commit message must not be empty")
    text = str(message).replace("\r\n", "\n").strip("\n")
    lines = text.split("\n")
    header = lines[0].strip()
    rest = "\n".join(lines[1:]).strip("\n")

    match = _HEADER_RE.match(header)
    if match is None:
        return ParsedCommit(type=None, scope=None, subject=header, body=rest, raw=message)

    breaking = match.group("bang") is not None
    breaking_description: Optional[str] = None
    for line in rest.split("\n"):
        footer = _FOOTER_RE.match(line)
        if footer and footer.group("token").replace(" ", "-") == "BREAKING-CHANGE":
            breaking = True
            breaking_description = footer.group("value").strip()
            break
    if breaking and breaking_description is None and match.group("bang") is not None:
        breaking_description = match.group("subject")

    scope = match.group("scope")
    scope = scope.strip() if scope is not None and scope.strip() else None
    return ParsedCommit(
        type=match.group("type").lower(),
        scope=scope,
        subject=match.group("subject"),
        breaking=breaking,
        breaking_description=breaking_description,
        body=rest,
        raw=message,
    )


def parse_version(version: str) -> tuple:
    """Return ``(major, minor, patch)`` for a strict ``[v]MAJOR.MINOR.PATCH``."""
    match = _VERSION_RE.match(str(version).strip()) if version is not None else None
    if match is None:
        raise ValueError(f"invalid semantic version: {version!r}")
    return (int(match.group("major")), int(match.group("minor")), int(match.group("patch")))


def _as_commit(commit: Union[str, ParsedCommit]) -> ParsedCommit:
    if isinstance(commit, ParsedCommit):
        return commit
    return parse_commit(commit)


def next_version(base: str, commits: Iterable[Union[str, ParsedCommit]]) -> str:
    """Return the next version for ``base`` given ``commits``.

    Returns ``base`` (without a ``v`` prefix) when no commit warrants a release.
    """
    major, minor, patch = parse_version(base)
    parsed = [_as_commit(c) for c in commits]

    if any(c.breaking for c in parsed):
        if major == 0:
            return f"0.{minor + 1}.0"
        return f"{major + 1}.0.0"
    if any(c.type in _FEATURE_TYPES for c in parsed) and major > 0:
        return f"{major}.{minor + 1}.0"
    if any(c.type in _FEATURE_TYPES or c.type in _FIX_TYPES for c in parsed):
        return f"{major}.{minor}.{patch + 1}"
    return f"{major}.{minor}.{patch}"


def _entry(commit: ParsedCommit, description: Optional[str] = None) -> str:
    text = description if description is not None else commit.subject
    if commit.scope:
        return f"- **{commit.scope}:** {text}"
    return f"- {text}"


def render_release_notes(
    commits: Iterable[Union[str, ParsedCommit]], version: Optional[str] = None
) -> str:
    """Render grouped Markdown release notes for ``commits``.

    Sections (omitted when empty) are: ``### BREAKING CHANGES``,
    ``### Features``, ``### Bug Fixes`` and ``### Other Changes``.  Entries keep
    the input order, so the output is deterministic for a given input.
    """
    parsed = [_as_commit(c) for c in commits]
    breaking = [_entry(c, c.breaking_description or c.subject) for c in parsed if c.breaking]
    features = [_entry(c) for c in parsed if not c.breaking and c.type in _FEATURE_TYPES]
    fixes = [_entry(c) for c in parsed if not c.breaking and c.type in _FIX_TYPES]
    others = [
        _entry(c) if c.conventional else f"- {c.subject}"
        for c in parsed
        if not c.breaking and c.type not in _FEATURE_TYPES | _FIX_TYPES
    ]

    title = f"## [{version}]" if version else "## Unreleased"
    lines = [title]
    for heading, entries in (
        ("BREAKING CHANGES", breaking),
        ("Features", features),
        ("Bug Fixes", fixes),
        ("Other Changes", others),
    ):
        if entries:
            lines.extend(["", f"### {heading}", ""])
            lines.extend(entries)
    return "\n".join(lines) + "\n"
