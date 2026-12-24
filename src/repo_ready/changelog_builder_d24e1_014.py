"""Conventional Commits parsing, SemVer next-version and release notes.

``parse_commit`` turns a commit message into a :class:`ConventionalCommit`
following the `Conventional Commits 1.0.0
<https://www.conventionalcommits.org/>`_ header grammar
(``type(scope)!: subject``) and recognising ``BREAKING CHANGE:`` /
``BREAKING-CHANGE:`` footers.  Messages that do not match the grammar are
kept as non-conventional commits so they still appear in release notes.

``next_version`` computes the next ``MAJOR.MINOR.PATCH`` version:

- from ``1.0.0`` on, a breaking change bumps MAJOR, ``feat`` bumps MINOR and
  ``fix`` bumps PATCH;
- before ``1.0.0`` (``0.y.z``) the public API is not stable, so a breaking
  change bumps MINOR instead of MAJOR; ``feat`` and ``fix`` behave as above;
- any other commit (``docs``, ``chore``, non-conventional, ...) does not
  bump the version.

``render_release_notes`` produces Markdown grouped into breaking changes,
features, bug fixes and other changes, in that order.  Entries within a
group are sorted, so the output depends only on the set of commits and not
on their order.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass

__all__ = [
    "ConventionalCommit",
    "Release",
    "build_release",
    "next_version",
    "parse_commit",
    "render_release_notes",
]

_HEADER_RE = re.compile(
    r"^(?P<type>[A-Za-z][A-Za-z0-9-]*)"
    r"(?:\((?P<scope>[^()\r\n]*)\))?"
    r"(?P<bang>!)?: (?P<subject>\S.*)$"
)
_FOOTER_TOKEN_RE = re.compile(r"^(?P<token>[A-Za-z0-9-]+|BREAKING CHANGE)(?:: | #)")
_BREAKING_TOKENS = ("BREAKING CHANGE", "BREAKING-CHANGE")
_VERSION_RE = re.compile(r"^v?(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)$")


@dataclass(frozen=True)
class ConventionalCommit:
    """A parsed commit message.

    ``type`` is ``None`` (and ``conventional`` is ``False``) for messages that
    do not follow the Conventional Commits header grammar; their ``subject``
    is the first line of the message.  ``breaking_description`` holds the
    ``BREAKING CHANGE`` footer text, if any.
    """

    type: str | None
    scope: str | None
    subject: str
    breaking: bool = False
    breaking_description: str | None = None

    @property
    def conventional(self) -> bool:
        return self.type is not None


@dataclass(frozen=True)
class Release:
    """The next version together with its rendered release notes."""

    version: str
    notes: str


def parse_commit(message: str) -> ConventionalCommit:
    """Parse a single commit ``message``.

    Raises :class:`TypeError` if ``message`` is not a string and
    :class:`ValueError` if it is blank.
    """
    if not isinstance(message, str):
        raise TypeError("message must be a str")
    lines = message.strip().splitlines()
    if not lines:
        raise ValueError("commit message is empty")

    header = lines[0].strip()
    match = _HEADER_RE.match(header)
    if match is None:
        return ConventionalCommit(type=None, scope=None, subject=header)

    breaking_description = _breaking_footer(lines[1:])
    scope = (match.group("scope") or "").strip() or None
    return ConventionalCommit(
        type=match.group("type").lower(),
        scope=scope,
        subject=match.group("subject").strip(),
        breaking=match.group("bang") is not None or breaking_description is not None,
        breaking_description=breaking_description,
    )


def next_version(
    base_version: str, commits: Iterable[str | ConventionalCommit]
) -> str:
    """Return the version following ``base_version`` given ``commits``.

    ``base_version`` must be ``MAJOR.MINOR.PATCH`` with an optional leading
    ``v``; the result never carries the prefix.  Raises :class:`ValueError`
    for any other version format.
    """
    match = _VERSION_RE.match(base_version.strip())
    if match is None:
        raise ValueError(f"invalid base version: {base_version!r}")
    major, minor, patch = (int(part) for part in match.groups())

    parsed = _coerce(commits)
    if any(commit.breaking for commit in parsed):
        bump = "major" if major > 0 else "minor"
    elif any(commit.type == "feat" for commit in parsed):
        bump = "minor"
    elif any(commit.type == "fix" for commit in parsed):
        bump = "patch"
    else:
        return f"{major}.{minor}.{patch}"

    if bump == "major":
        return f"{major + 1}.0.0"
    if bump == "minor":
        return f"{major}.{minor + 1}.0"
    return f"{major}.{minor}.{patch + 1}"


def render_release_notes(
    version: str, commits: Iterable[str | ConventionalCommit]
) -> str:
    """Render Markdown release notes for ``version`` from ``commits``.

    Breaking commits are listed under "Breaking Changes" (using the footer
    text when present) and also under their own type's group.
    """
    parsed = _coerce(commits)
    breaking = sorted(
        _entry(commit, commit.breaking_description or commit.subject)
        for commit in parsed
        if commit.breaking
    )
    features = sorted(
        _entry(commit, commit.subject) for commit in parsed if commit.type == "feat"
    )
    fixes = sorted(
        _entry(commit, commit.subject) for commit in parsed if commit.type == "fix"
    )
    others = sorted(
        _other_entry(commit) for commit in parsed if commit.type not in ("feat", "fix")
    )

    sections = [
        ("Breaking Changes", breaking),
        ("Features", features),
        ("Bug Fixes", fixes),
        ("Other Changes", others),
    ]
    parts = [f"## {version}"]
    for title, entries in sections:
        if entries:
            parts.append(f"### {title}\n\n" + "\n".join(entries))
    if len(parts) == 1:
        parts.append("No notable changes.")
    return "\n\n".join(parts) + "\n"


def build_release(
    base_version: str, commits: Iterable[str | ConventionalCommit]
) -> Release:
    """Compute the next version from ``base_version`` and render its notes."""
    parsed = _coerce(commits)
    version = next_version(base_version, parsed)
    return Release(version=version, notes=render_release_notes(version, parsed))


def _coerce(commits: Iterable[str | ConventionalCommit]) -> list[ConventionalCommit]:
    return [
        commit if isinstance(commit, ConventionalCommit) else parse_commit(commit)
        for commit in commits
    ]


def _breaking_footer(lines: list[str]) -> str | None:
    """Return the text of the first ``BREAKING CHANGE`` footer in ``lines``.

    A footer value continues on following lines until the next footer token.
    """
    collected: list[str] | None = None
    for line in lines:
        token = _FOOTER_TOKEN_RE.match(line)
        if collected is not None:
            if token is not None:
                break
            collected.append(line.strip())
        elif token is not None and token.group("token") in _BREAKING_TOKENS:
            collected = [line[token.end() :].strip()]
    if collected is None:
        return None
    return " ".join(part for part in collected if part) or None


def _entry(commit: ConventionalCommit, text: str) -> str:
    if commit.scope:
        return f"- **{commit.scope}:** {text}"
    return f"- {text}"


def _other_entry(commit: ConventionalCommit) -> str:
    if commit.type is None:
        return f"- {commit.subject}"
    if commit.scope:
        return f"- {commit.type}({commit.scope}): {commit.subject}"
    return f"- {commit.type}: {commit.subject}"
