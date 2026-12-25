"""Conventional Commits parser with deterministic SemVer and release notes.

``parse_commit`` splits a commit message into its `Conventional Commits
<https://www.conventionalcommits.org/>`_ parts: ``type``, optional
``(scope)``, the ``!`` breaking marker, the subject, and any
``BREAKING CHANGE:`` / ``BREAKING-CHANGE:`` footer.  Messages whose header
does not follow the convention are kept as non-conventional commits so they
can still be listed under "Other Changes".

``bump_level`` and ``next_version`` derive the next semantic version from a
base version and a list of commits:

- a breaking change bumps ``major`` (``minor`` while the major is ``0``);
- a ``feat`` bumps ``minor``;
- a ``fix`` or ``perf`` bumps ``patch``;
- anything else is not releasable and leaves the version unchanged.

``render_release_notes`` produces Markdown grouped, in this order, into
Breaking Changes, Features, Bug Fixes and Other Changes.  Entries are sorted
within each section so the output does not depend on commit order.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass

__all__ = [
    "ConventionalCommit",
    "bump_level",
    "next_version",
    "parse_commit",
    "render_release_notes",
]

_HEADER_RE = re.compile(
    r"^(?P<type>[A-Za-z][A-Za-z0-9-]*)"
    r"(?:\((?P<scope>[^()\r\n]*[^()\s][^()\r\n]*)\))?"
    r"(?P<bang>!)?: (?P<subject>\S.*)$"
)
_BREAKING_FOOTER_RE = re.compile(r"^BREAKING[ -]CHANGE: ?(?P<text>.*)$")
_FOOTER_TOKEN_RE = re.compile(r"^(?:BREAKING[ -]CHANGE|[A-Za-z][\w-]*)(?:: | #)")
_VERSION_RE = re.compile(
    r"^v?(?P<major>0|[1-9]\d*)\.(?P<minor>0|[1-9]\d*)\.(?P<patch>0|[1-9]\d*)$"
)

_LEVELS = ("patch", "minor", "major")
_PATCH_TYPES = frozenset({"fix", "perf"})


@dataclass(frozen=True)
class ConventionalCommit:
    """A parsed commit message.

    ``type`` is ``None`` (and ``conventional`` is ``False``) when the header
    does not follow the Conventional Commits format; ``subject`` then holds
    the whole first line.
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
    """Parse a single commit message."""
    lines = message.strip().splitlines()
    header = lines[0].strip() if lines else ""
    match = _HEADER_RE.match(header)
    if match is None:
        return ConventionalCommit(type=None, scope=None, subject=header)

    description = _breaking_footer(lines[1:])
    scope = match.group("scope")
    return ConventionalCommit(
        type=match.group("type").lower(),
        scope=scope.strip() if scope is not None else None,
        subject=match.group("subject").strip(),
        breaking=match.group("bang") is not None or description is not None,
        breaking_description=description or None,
    )


def _breaking_footer(lines: list[str]) -> str | None:
    """Return the ``BREAKING CHANGE`` footer text, or ``None`` if absent.

    Continuation lines are joined until a blank line or another footer.
    """
    for index, line in enumerate(lines):
        match = _BREAKING_FOOTER_RE.match(line.strip())
        if match is None:
            continue
        parts = [match.group("text").strip()]
        for following in lines[index + 1 :]:
            following = following.strip()
            if not following or _FOOTER_TOKEN_RE.match(following):
                break
            parts.append(following)
        return " ".join(part for part in parts if part)
    return None


def _coerce(commits: Iterable[str | ConventionalCommit]) -> list[ConventionalCommit]:
    return [
        c if isinstance(c, ConventionalCommit) else parse_commit(c) for c in commits
    ]


def _commit_level(commit: ConventionalCommit) -> str | None:
    if commit.breaking:
        return "major"
    if commit.type == "feat":
        return "minor"
    if commit.type in _PATCH_TYPES:
        return "patch"
    return None


def bump_level(commits: Iterable[str | ConventionalCommit]) -> str | None:
    """Return the highest bump (``major``/``minor``/``patch``) or ``None``."""
    levels = {_commit_level(c) for c in _coerce(commits)} - {None}
    return max(levels, key=_LEVELS.index) if levels else None


def next_version(base: str, commits: Iterable[str | ConventionalCommit]) -> str:
    """Return the next ``MAJOR.MINOR.PATCH`` version after ``base``.

    ``base`` may carry a leading ``v``; the result never does.  While the
    major version is ``0`` a breaking change bumps the minor version.
    """
    match = _VERSION_RE.match(base.strip())
    if match is None:
        raise ValueError(f"invalid base version: {base!r}")
    major, minor, patch = (int(match.group(k)) for k in ("major", "minor", "patch"))

    level = bump_level(commits)
    if level == "major" and major == 0:
        level = "minor"
    if level == "major":
        major, minor, patch = major + 1, 0, 0
    elif level == "minor":
        minor, patch = minor + 1, 0
    elif level == "patch":
        patch += 1
    return f"{major}.{minor}.{patch}"


def _entry(commit: ConventionalCommit, text: str, *, with_type: bool = False) -> str:
    label = commit.scope
    if with_type and commit.type is not None:
        label = f"{commit.type}({commit.scope})" if commit.scope else commit.type
    return f"- **{label}:** {text}" if label else f"- {text}"


def render_release_notes(
    version: str,
    commits: Iterable[str | ConventionalCommit],
    date: str | None = None,
) -> str:
    """Render grouped Markdown release notes for ``version``."""
    parsed = [c for c in _coerce(commits) if c.subject]

    def scoped_key(c: ConventionalCommit) -> tuple[str, str]:
        return (c.scope or "", c.subject)

    breaking = sorted(
        (c for c in parsed if c.breaking),
        key=lambda c: (c.scope or "", c.breaking_description or c.subject),
    )
    features = sorted((c for c in parsed if c.type == "feat"), key=scoped_key)
    fixes = sorted((c for c in parsed if c.type == "fix"), key=scoped_key)
    others = sorted(
        (c for c in parsed if c.type not in ("feat", "fix")),
        key=lambda c: (c.type is None, c.type or "", c.scope or "", c.subject),
    )

    sections = [
        (
            "Breaking Changes",
            [_entry(c, c.breaking_description or c.subject) for c in breaking],
        ),
        ("Features", [_entry(c, c.subject) for c in features]),
        ("Bug Fixes", [_entry(c, c.subject) for c in fixes]),
        ("Other Changes", [_entry(c, c.subject, with_type=True) for c in others]),
    ]

    heading = f"## {version} ({date})" if date else f"## {version}"
    out = [heading]
    for title, entries in sections:
        if entries:
            out += ["", f"### {title}", "", *entries]
    if len(out) == 1:
        out += ["", "No notable changes."]
    return "\n".join(out) + "\n"
