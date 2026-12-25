"""Conventional Commits parser and deterministic SemVer release builder.

``parse_commit`` splits a commit message following the `Conventional Commits
<https://www.conventionalcommits.org/>`_ specification into its type,
optional scope, subject and breaking-change markers (``!`` after the
type/scope or a ``BREAKING CHANGE:`` / ``BREAKING-CHANGE:`` footer).
Messages whose header does not match the convention are kept as
non-conventional commits so they can still be listed in release notes.

``next_version`` derives the next ``MAJOR.MINOR.PATCH`` version from a base
version and a list of commits:

- a breaking change bumps the major version;
- a ``feat`` commit bumps the minor version;
- a ``fix`` commit bumps the patch version;
- other commits do not trigger a release, so the base version is returned.

While the major version is ``0`` (pre-1.0 development) a breaking change
bumps the minor version instead of the major one, so ``0.x`` releases never
jump to ``1.0.0`` implicitly.

``render_release_notes`` produces Markdown grouped as breaking changes,
features, bug fixes and other changes.  Entries within a group are sorted
(unscoped first, then by scope and subject) so the output depends only on
the set of commits, not on their order.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass

__all__ = [
    "ConventionalCommit",
    "build_release",
    "next_version",
    "parse_commit",
    "render_release_notes",
]

_HEADER_RE = re.compile(
    r"^(?P<type>[A-Za-z][A-Za-z0-9-]*)"
    r"(?:\((?P<scope>[^()\s][^()]*)\))?"
    r"(?P<bang>!)?: (?P<subject>\S.*)$"
)
_BREAKING_FOOTER_RE = re.compile(r"^BREAKING[ -]CHANGE: ?(?P<description>.*)$")
_FOOTER_TOKEN_RE = re.compile(
    r"^(?:[A-Za-z][A-Za-z0-9-]*: |[A-Za-z][A-Za-z0-9-]* #|BREAKING[ -]CHANGE: )"
)
_VERSION_RE = re.compile(
    r"^(?P<prefix>v?)(?P<major>0|[1-9]\d*)\.(?P<minor>0|[1-9]\d*)"
    r"\.(?P<patch>0|[1-9]\d*)$"
)

_MAJOR, _MINOR, _PATCH = 3, 2, 1

_SECTIONS = (
    ("breaking", "### ⚠ BREAKING CHANGES"),
    ("feat", "### Features"),
    ("fix", "### Bug Fixes"),
    ("other", "### Other Changes"),
)


@dataclass(frozen=True)
class ConventionalCommit:
    """A parsed commit message.

    ``type`` and ``scope`` are ``None`` for non-conventional messages, whose
    ``subject`` is the first line of the message.  ``breaking_description``
    holds the text of a ``BREAKING CHANGE`` footer when one is present.
    """

    type: str | None
    scope: str | None
    subject: str
    breaking: bool = False
    breaking_description: str | None = None

    @property
    def conventional(self) -> bool:
        return self.type is not None


def parse_commit(message: str) -> ConventionalCommit:
    """Parse a single commit message.

    Raises :class:`ValueError` for an empty message.
    """
    lines = message.strip().splitlines()
    if not lines:
        raise ValueError("commit message is empty")
    header = lines[0].strip()
    match = _HEADER_RE.match(header)
    if match is None:
        return ConventionalCommit(type=None, scope=None, subject=header)

    scope = match.group("scope")
    breaking_description = _breaking_footer(lines[1:])
    return ConventionalCommit(
        type=match.group("type").lower(),
        scope=scope.strip() if scope else None,
        subject=match.group("subject").strip(),
        breaking=bool(match.group("bang")) or breaking_description is not None,
        breaking_description=breaking_description,
    )


def _breaking_footer(lines: list[str]) -> str | None:
    """Return the ``BREAKING CHANGE`` footer text, including continuation lines."""
    for index, line in enumerate(lines):
        match = _BREAKING_FOOTER_RE.match(line)
        if match is None:
            continue
        parts = [match.group("description").strip()]
        for continuation in lines[index + 1 :]:
            if not continuation.strip() or _FOOTER_TOKEN_RE.match(continuation):
                break
            parts.append(continuation.strip())
        return " ".join(part for part in parts if part)
    return None


def _coerce(commits: Iterable[str | ConventionalCommit]) -> list[ConventionalCommit]:
    return [c if isinstance(c, ConventionalCommit) else parse_commit(c) for c in commits]


def _bump_level(commit: ConventionalCommit) -> int:
    if not commit.conventional:
        return 0
    if commit.breaking:
        return _MAJOR
    if commit.type == "feat":
        return _MINOR
    if commit.type == "fix":
        return _PATCH
    return 0


def next_version(base: str, commits: Iterable[str | ConventionalCommit]) -> str:
    """Return the version following ``base`` given ``commits``.

    ``base`` is ``MAJOR.MINOR.PATCH`` with an optional ``v`` prefix, which is
    preserved.  Raises :class:`ValueError` for any other format.
    """
    match = _VERSION_RE.match(base.strip())
    if match is None:
        raise ValueError(f"invalid base version: {base!r}")
    prefix = match.group("prefix")
    major, minor, patch = (int(match.group(name)) for name in ("major", "minor", "patch"))

    level = max((_bump_level(c) for c in _coerce(commits)), default=0)
    if level == _MAJOR and major == 0:
        level = _MINOR

    if level == _MAJOR:
        major, minor, patch = major + 1, 0, 0
    elif level == _MINOR:
        minor, patch = minor + 1, 0
    elif level == _PATCH:
        patch += 1
    return f"{prefix}{major}.{minor}.{patch}"


def _section(commit: ConventionalCommit) -> str:
    if commit.conventional and commit.breaking:
        return "breaking"
    if commit.type in ("feat", "fix"):
        return commit.type
    return "other"


def _entry(commit: ConventionalCommit, section: str) -> str:
    if section == "other":
        if not commit.conventional:
            return f"- {commit.subject}"
        scope = f"({commit.scope})" if commit.scope else ""
        return f"- {commit.type}{scope}: {commit.subject}"
    text = commit.subject
    if section == "breaking" and commit.breaking_description:
        text = commit.breaking_description
    scope = f"**{commit.scope}:** " if commit.scope else ""
    return f"- {scope}{text}"


def render_release_notes(version: str, commits: Iterable[str | ConventionalCommit]) -> str:
    """Render Markdown release notes for ``version``.

    Each commit is listed once, in the first matching group: breaking
    changes, features, bug fixes, then everything else.  Empty groups are
    omitted.
    """
    grouped: dict[str, list[str]] = {key: [] for key, _ in _SECTIONS}
    ordered = sorted(
        _coerce(commits),
        key=lambda c: (c.scope is not None, c.scope or "", c.type or "", c.subject),
    )
    for commit in ordered:
        section = _section(commit)
        grouped[section].append(_entry(commit, section))

    blocks = [f"## {version}"]
    for key, heading in _SECTIONS:
        if grouped[key]:
            blocks.append("\n".join([heading, "", *grouped[key]]))
    if len(blocks) == 1:
        blocks.append("No notable changes.")
    return "\n\n".join(blocks) + "\n"


def build_release(base: str, commits: Iterable[str | ConventionalCommit]) -> tuple[str, str]:
    """Return ``(next_version, release_notes)`` for ``commits`` on top of ``base``."""
    parsed = _coerce(commits)
    version = next_version(base, parsed)
    return version, render_release_notes(version, parsed)
