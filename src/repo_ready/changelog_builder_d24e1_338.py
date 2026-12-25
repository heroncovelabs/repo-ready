"""Conventional Commits parsing with deterministic SemVer and release notes.

- :func:`parse_commit` parses one commit message into a
  :class:`ConventionalCommit` (type, optional scope, ``!`` breaking marker,
  ``BREAKING CHANGE`` footer, subject).  Messages that are not Conventional
  Commits yield ``None``.
- :func:`next_version` computes the next SemVer version from a base version
  and a list of commit messages.  While the major version is ``0`` (pre-1.0)
  a breaking change bumps the minor version and features/fixes bump the patch
  version, because the public API is not yet considered stable.
- :func:`render_release_notes` renders grouped Markdown release notes in the
  order: breaking changes, features, fixes, other changes.  Output is a pure
  function of its input, so the same commits always render the same text.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable, Optional, Tuple

__all__ = [
    "ConventionalCommit",
    "parse_commit",
    "parse_base_version",
    "next_version",
    "render_release_notes",
]

_HEADER_RE = re.compile(
    r"^(?P<type>[A-Za-z]+)"
    r"(?:\((?P<scope>[^()\r\n]*)\))?"
    r"(?P<bang>!)?"
    r": (?P<subject>\S.*)$"
)
_FOOTER_RE = re.compile(
    r"^(?P<token>BREAKING[ -]CHANGE|[A-Za-z][A-Za-z0-9_-]*)(?::[ \t]+| #)(?P<value>.*)$"
)
_BREAKING_FOOTER_RE = re.compile(r"^BREAKING[ -]CHANGE:[ \t]+(?P<value>.*)$")
_BASE_VERSION_RE = re.compile(r"^v?(?P<major>0|[1-9]\d*)\.(?P<minor>0|[1-9]\d*)\.(?P<patch>0|[1-9]\d*)$")

_BUMP_RANK = {"none": 0, "patch": 1, "minor": 2, "major": 3}


@dataclass(frozen=True)
class ConventionalCommit:
    """A parsed Conventional Commit message."""

    type: str
    scope: Optional[str]
    subject: str
    breaking: bool
    breaking_description: Optional[str]
    body: str
    footers: Tuple[Tuple[str, str], ...]


def parse_commit(message: str) -> Optional[ConventionalCommit]:
    """Parse a commit message; return ``None`` if it is not Conventional.

    The type is lower-cased.  A scope that is empty (``feat(): x``) is treated
    as no scope.  A commit is breaking when its header carries ``!`` before the
    colon or when a ``BREAKING CHANGE:`` / ``BREAKING-CHANGE:`` footer is
    present.
    """
    if not isinstance(message, str):
        raise TypeError("commit message must be a str")

    lines = message.strip("\r\n").splitlines()
    if not lines:
        return None
    match = _HEADER_RE.match(lines[0].rstrip())
    if match is None:
        return None

    rest = lines[1:]
    while rest and not rest[0].strip():
        rest = rest[1:]
    while rest and not rest[-1].strip():
        rest = rest[:-1]

    # Footers form the last paragraph, provided a body paragraph precedes it.
    body_lines = rest
    footer_tuple: Tuple[Tuple[str, str], ...] = ()
    start = len(rest)
    while start > 0 and rest[start - 1].strip():
        start -= 1
    separated = len(lines) > 1 and not lines[1].strip()
    if start > 0 or (separated and rest):
        footers: list = []
        for line in rest[start:]:
            footer = _FOOTER_RE.match(line)
            if footer is not None:
                footers.append([footer.group("token"), footer.group("value")])
            elif footers:
                footers[-1][1] = f"{footers[-1][1]}\n{line}"
            else:
                footers = []
                break
        if footers:
            body_lines = rest[:start]
            footer_tuple = tuple((token, value) for token, value in footers)

    while body_lines and not body_lines[-1].strip():
        body_lines = body_lines[:-1]

    breaking_description = None
    for line in rest:
        breaking = _BREAKING_FOOTER_RE.match(line)
        if breaking is not None:
            breaking_description = breaking.group("value")
            break

    scope = match.group("scope")
    if scope is not None and not scope.strip():
        scope = None
    elif scope is not None:
        scope = scope.strip()

    return ConventionalCommit(
        type=match.group("type").lower(),
        scope=scope,
        subject=match.group("subject").strip(),
        breaking=bool(match.group("bang")) or breaking_description is not None,
        breaking_description=breaking_description,
        body="\n".join(body_lines).strip("\n"),
        footers=footer_tuple,
    )


def parse_base_version(version: str) -> Tuple[int, int, int]:
    """Parse ``MAJOR.MINOR.PATCH`` (optionally ``v``-prefixed)."""
    if not isinstance(version, str):
        raise TypeError("version must be a str")
    match = _BASE_VERSION_RE.match(version.strip())
    if match is None:
        raise ValueError(f"invalid semantic version: {version!r}")
    return (int(match.group("major")), int(match.group("minor")), int(match.group("patch")))


def _bump_level(commit: ConventionalCommit) -> str:
    if commit.breaking:
        return "major"
    if commit.type == "feat":
        return "minor"
    if commit.type == "fix":
        return "patch"
    return "none"


def next_version(base_version: str, messages: Iterable[str]) -> str:
    """Return the next version after *base_version* given commit *messages*.

    Breaking changes bump major, features bump minor and fixes bump patch.
    Non-conventional commits never bump.  With no releasable commits the base
    version is returned unchanged.  While the major version is ``0`` the bumps
    are shifted down one level: breaking -> minor, feature/fix -> patch.
    """
    major, minor, patch = parse_base_version(base_version)

    level = "none"
    for message in messages:
        commit = parse_commit(message)
        if commit is None:
            continue
        candidate = _bump_level(commit)
        if _BUMP_RANK[candidate] > _BUMP_RANK[level]:
            level = candidate

    if major == 0:
        if level == "major":
            level = "minor"
        elif level in ("minor", "patch"):
            level = "patch"

    if level == "major":
        return f"{major + 1}.0.0"
    if level == "minor":
        return f"{major}.{minor + 1}.0"
    if level == "patch":
        return f"{major}.{minor}.{patch + 1}"
    return f"{major}.{minor}.{patch}"


def _entry(scope: Optional[str], text: str) -> str:
    if scope:
        return f"- **{scope}:** {text}"
    return f"- {text}"


def render_release_notes(messages: Iterable[str], version: Optional[str] = None) -> str:
    """Render grouped Markdown release notes for *messages*.

    Sections appear in the order Breaking changes, Features, Fixes, Other
    changes; empty sections are omitted.  Entries keep input order.  Non
    conventional commits are listed verbatim (first line) under Other changes.
    """
    breaking: list = []
    features: list = []
    fixes: list = []
    other: list = []

    for message in messages:
        commit = parse_commit(message)
        if commit is None:
            first_line = message.strip().splitlines()[0] if message.strip() else ""
            if first_line:
                other.append(_entry(None, first_line))
            continue
        if commit.breaking:
            breaking.append(_entry(commit.scope, commit.subject))
        elif commit.type == "feat":
            features.append(_entry(commit.scope, commit.subject))
        elif commit.type == "fix":
            fixes.append(_entry(commit.scope, commit.subject))
        else:
            text = f"{commit.type}: {commit.subject}"
            other.append(_entry(commit.scope, text))

    sections = [
        ("Breaking changes", breaking),
        ("Features", features),
        ("Fixes", fixes),
        ("Other changes", other),
    ]

    blocks = []
    if version:
        blocks.append(f"## {version}")
    for title, entries in sections:
        if entries:
            blocks.append("\n".join([f"### {title}", *entries]))
    if not blocks:
        return ""
    return "\n\n".join(blocks) + "\n"
