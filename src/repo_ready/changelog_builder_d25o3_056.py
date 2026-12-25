"""Conventional Commits parsing, SemVer next-version and release-note rendering.

- :func:`parse_commit` splits one commit message into its type, optional
  scope, breaking marker (``!`` after the type/scope or a ``BREAKING CHANGE:``
  / ``BREAKING-CHANGE:`` footer), subject and body.  Messages that do not
  follow the convention are returned with ``conventional=False`` instead of
  being rejected.
- :func:`next_version` computes the next SemVer version from a base
  ``MAJOR.MINOR.PATCH`` version and a list of commit messages.  Non-conventional
  commits never bump the version.  Pre-1.0 (``0.x``) versions follow the
  Cargo-style shift: a breaking change bumps the minor component and a feature
  or fix bumps the patch component.
- :func:`render_release_notes` renders deterministic Markdown release notes with
  the groups ``Breaking changes``, ``Features``, ``Fixes`` and ``Other changes``
  (empty groups are omitted); entries keep the order of the input commits.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable

__all__ = [
    "ConventionalCommit",
    "parse_commit",
    "next_version",
    "render_release_notes",
]

_HEADER_RE = re.compile(
    r"^(?P<type>[A-Za-z][A-Za-z0-9-]*)"
    r"(?:\((?P<scope>[^()\r\n]*)\))?"
    r"(?P<bang>!)?: (?P<subject>\S.*)$"
)
_FOOTER_RE = re.compile(r"^BREAKING[ -]CHANGE: ?(?P<text>.*)$")
_SEMVER_RE = re.compile(r"^(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)$")


@dataclass(frozen=True)
class ConventionalCommit:
    """A parsed commit message.

    ``type`` is lower-cased; ``scope`` is ``None`` when absent.  For a
    non-conventional message ``type`` and ``scope`` are ``None``,
    ``breaking`` is ``False`` and ``subject`` holds the whole first line.
    ``breaking_notes`` holds the text of each ``BREAKING CHANGE`` footer.
    """

    type: str | None
    scope: str | None
    subject: str
    breaking: bool
    breaking_notes: tuple[str, ...]
    body: str
    conventional: bool


def parse_commit(message: str) -> ConventionalCommit:
    """Parse one commit ``message``.

    Raises :class:`TypeError` if ``message`` is not a string and
    :class:`ValueError` if it is empty or whitespace only.
    """
    if not isinstance(message, str):
        raise TypeError("commit message must be a str")
    text = message.replace("\r\n", "\n").strip()
    if not text:
        raise ValueError("commit message must not be empty")

    header, _, rest = text.partition("\n")
    header = header.strip()
    body_lines = [line.rstrip() for line in rest.split("\n")]
    while body_lines and not body_lines[0].strip():
        body_lines.pop(0)
    body = "\n".join(body_lines).strip()

    notes: list[str] = []
    for line in body_lines:
        footer = _FOOTER_RE.match(line.strip())
        if footer is not None:
            notes.append(footer.group("text").strip())

    match = _HEADER_RE.match(header)
    if match is None or (match.group("scope") is not None and not match.group("scope").strip()):
        return ConventionalCommit(
            type=None,
            scope=None,
            subject=header,
            breaking=False,
            breaking_notes=(),
            body=body,
            conventional=False,
        )
    scope = match.group("scope")
    if scope is not None:
        scope = scope.strip()
    return ConventionalCommit(
        type=match.group("type").lower(),
        scope=scope,
        subject=match.group("subject").strip(),
        breaking=bool(match.group("bang")) or bool(notes),
        breaking_notes=tuple(notes),
        body=body,
        conventional=True,
    )


def _parse_semver(version: str) -> tuple[int, int, int]:
    if not isinstance(version, str):
        raise TypeError("version must be a str")
    match = _SEMVER_RE.match(version)
    if match is None:
        raise ValueError(
            f"version {version!r} is not a MAJOR.MINOR.PATCH semantic version"
        )
    major, minor, patch = (int(part) for part in match.groups())
    return major, minor, patch


def _parse_all(commits: Iterable[str]) -> list[ConventionalCommit]:
    if isinstance(commits, str):
        raise TypeError("commits must be an iterable of messages, not a str")
    return [parse_commit(message) for message in commits]


def next_version(base: str, commits: Iterable[str]) -> str:
    """Return the next SemVer version after ``base`` for the commit ``commits``.

    ``base`` must be ``MAJOR.MINOR.PATCH``.  Rules, for conventional commits:

    - ``major >= 1``: breaking -> next major (minor and patch reset);
      ``feat`` -> next minor (patch resets); ``fix`` -> next patch.
    - ``major == 0``: breaking -> next minor (patch resets); ``feat`` or
      ``fix`` -> next patch.

    The highest applicable bump wins.  If no commit requires a bump, ``base``
    is returned unchanged.  Non-conventional commits never bump.

    Raises :class:`TypeError` for non-string inputs and :class:`ValueError`
    for a malformed ``base`` or an empty/whitespace commit message.
    """
    major, minor, patch = _parse_semver(base)
    parsed = _parse_all(commits)
    conventional = [commit for commit in parsed if commit.conventional]
    breaking = any(commit.breaking for commit in conventional)
    feature = any(commit.type == "feat" for commit in conventional)
    fix = any(commit.type == "fix" for commit in conventional)

    if major == 0:
        if breaking:
            return f"0.{minor + 1}.0"
        if feature or fix:
            return f"0.{minor}.{patch + 1}"
        return base

    if breaking:
        return f"{major + 1}.0.0"
    if feature:
        return f"{major}.{minor + 1}.0"
    if fix:
        return f"{major}.{minor}.{patch + 1}"
    return base


def _entry(commit: ConventionalCommit) -> str:
    if commit.conventional and commit.scope:
        return f"- **{commit.scope}:** {commit.subject}"
    return f"- {commit.subject}"


def render_release_notes(version: str, commits: Iterable[str]) -> str:
    """Render Markdown release notes for ``version`` from commit messages.

    The output starts with ``## [version]`` followed by the non-empty groups
    ``### Breaking changes``, ``### Features``, ``### Fixes`` and
    ``### Other changes``.  A breaking commit is listed only under breaking
    changes.  If no group has entries the body is ``_No changes._``.

    Raises :class:`TypeError` / :class:`ValueError` as :func:`next_version`
    does for invalid ``version`` or commit input.
    """
    _parse_semver(version)
    parsed = _parse_all(commits)

    breaking = [c for c in parsed if c.breaking]
    features = [c for c in parsed if not c.breaking and c.type == "feat"]
    fixes = [c for c in parsed if not c.breaking and c.type == "fix"]
    others = [
        c
        for c in parsed
        if not c.breaking and not (c.conventional and c.type in ("feat", "fix"))
    ]

    groups = [
        ("Breaking changes", breaking),
        ("Features", features),
        ("Fixes", fixes),
        ("Other changes", others),
    ]
    sections = [f"## [{version}]"]
    for title, items in groups:
        if items:
            bullets = "\n".join(_entry(item) for item in items)
            sections.append(f"### {title}\n\n{bullets}")
    if len(sections) == 1:
        sections.append("_No changes._")
    return "\n\n".join(sections) + "\n"
