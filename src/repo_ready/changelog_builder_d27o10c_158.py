"""Conventional Commits parser and deterministic SemVer release-notes builder.

``parse_commit`` splits a commit message following the `Conventional Commits
<https://www.conventionalcommits.org/>`_ convention into its type, optional
scope, breaking marker (``!`` after the type/scope or a ``BREAKING CHANGE:`` /
``BREAKING-CHANGE:`` footer) and subject.  Messages whose header does not
follow the convention are kept as non-conventional commits so they still show
up in the release notes.

``next_version`` derives the next ``MAJOR.MINOR.PATCH`` version from a base
version and a list of commits:

- from ``1.0.0`` onwards a breaking change bumps major, a ``feat`` bumps minor
  and a ``fix`` bumps patch;
- before ``1.0.0`` (``0.x``) the public API is not considered stable, so a
  breaking change bumps minor instead of major; ``feat`` still bumps minor and
  ``fix`` still bumps patch;
- commits that are neither breaking, ``feat`` nor ``fix`` do not bump the
  version.

``render_release_notes`` produces Markdown grouped into Breaking Changes,
Features, Fixes and Other Changes (in that order).  Entries within a group are
sorted, so the output only depends on the set of commits, not on their order.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable, Sequence

__all__ = [
    "ConventionalCommit",
    "bump_kind",
    "build_release_notes",
    "next_version",
    "parse_commit",
    "render_release_notes",
]

_HEADER_RE = re.compile(
    r"^(?P<type>[A-Za-z][A-Za-z0-9-]*)"
    r"(?:\((?P<scope>[^()]*)\))?"
    r"(?P<bang>!)?: (?P<subject>.*\S)\s*$"
)
_BREAKING_FOOTER_RE = re.compile(r"^BREAKING[ -]CHANGE: ?(?P<text>.*)$")
_FOOTER_TOKEN_RE = re.compile(r"^(?:[A-Za-z][A-Za-z0-9-]*|BREAKING CHANGE)(?:: | #)")
_VERSION_RE = re.compile(r"^v?(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)$")

_SECTIONS = (
    ("breaking", "Breaking Changes"),
    ("feat", "Features"),
    ("fix", "Fixes"),
    ("other", "Other Changes"),
)


@dataclass(frozen=True)
class ConventionalCommit:
    """A parsed commit message.

    ``type`` is lower-cased and ``None`` for non-conventional commits, whose
    ``subject`` is the first line of the message.  ``breaking_description``
    holds the text of a ``BREAKING CHANGE`` footer, if any.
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
    """Parse one commit message; raise ``ValueError`` if it is empty."""
    lines = message.strip().splitlines()
    if not lines:
        raise ValueError("commit message is empty")
    header = lines[0].strip()
    match = _HEADER_RE.match(header)
    if match is None:
        return ConventionalCommit(type=None, scope=None, subject=header)

    scope = (match.group("scope") or "").strip() or None
    description = _breaking_footer(lines[1:])
    return ConventionalCommit(
        type=match.group("type").lower(),
        scope=scope,
        subject=match.group("subject"),
        breaking=match.group("bang") is not None or description is not None,
        breaking_description=description or None,
    )


def _breaking_footer(body: Sequence[str]) -> str | None:
    """Return the ``BREAKING CHANGE`` footer text, or ``None`` if absent.

    The footer value continues over following lines until a blank line or the
    next footer token.  An empty string means the footer has no text.
    """
    for index, line in enumerate(body):
        match = _BREAKING_FOOTER_RE.match(line)
        if match is None:
            continue
        parts = [match.group("text").strip()]
        for continuation in body[index + 1 :]:
            if not continuation.strip() or _FOOTER_TOKEN_RE.match(continuation):
                break
            parts.append(continuation.strip())
        return " ".join(part for part in parts if part)
    return None


def _as_commits(commits: Iterable[str | ConventionalCommit]) -> list[ConventionalCommit]:
    return [c if isinstance(c, ConventionalCommit) else parse_commit(c) for c in commits]


def _parse_version(version: str) -> tuple[int, int, int]:
    match = _VERSION_RE.match(version.strip())
    if match is None:
        raise ValueError(f"not a MAJOR.MINOR.PATCH version: {version!r}")
    major, minor, patch = (int(part) for part in match.groups())
    return major, minor, patch


def bump_kind(
    base_version: str, commits: Iterable[str | ConventionalCommit]
) -> str | None:
    """Return ``"major"``, ``"minor"``, ``"patch"`` or ``None`` (no bump)."""
    major, _, _ = _parse_version(base_version)
    parsed = _as_commits(commits)
    if any(c.breaking for c in parsed):
        return "major" if major > 0 else "minor"
    if any(c.type == "feat" for c in parsed):
        return "minor"
    if any(c.type == "fix" for c in parsed):
        return "patch"
    return None


def next_version(base_version: str, commits: Iterable[str | ConventionalCommit]) -> str:
    """Return the next version after ``base_version`` for ``commits``."""
    major, minor, patch = _parse_version(base_version)
    kind = bump_kind(base_version, commits)
    if kind == "major":
        major, minor, patch = major + 1, 0, 0
    elif kind == "minor":
        minor, patch = minor + 1, 0
    elif kind == "patch":
        patch += 1
    return f"{major}.{minor}.{patch}"


def _section(commit: ConventionalCommit) -> str:
    if commit.breaking:
        return "breaking"
    if commit.type in ("feat", "fix"):
        return commit.type
    return "other"


def _entry(commit: ConventionalCommit, section: str) -> str:
    if commit.type is None:
        return f"- {commit.subject}"
    label = commit.type if section in ("breaking", "other") else ""
    if commit.scope:
        label = f"{label}({commit.scope})" if label else commit.scope
    text = commit.subject
    if commit.breaking_description:
        text = f"{text} — {commit.breaking_description}"
    return f"- **{label}:** {text}" if label else f"- {text}"


def render_release_notes(
    version: str, commits: Iterable[str | ConventionalCommit]
) -> str:
    """Render grouped Markdown release notes for ``version``."""
    grouped: dict[str, list[str]] = {key: [] for key, _ in _SECTIONS}
    for commit in _as_commits(commits):
        section = _section(commit)
        grouped[section].append(_entry(commit, section))

    lines = [f"## {version}"]
    for key, title in _SECTIONS:
        if grouped[key]:
            lines += ["", f"### {title}", ""]
            lines += sorted(grouped[key])
    if len(lines) == 1:
        lines += ["", "_No changes._"]
    return "\n".join(lines) + "\n"


def build_release_notes(
    base_version: str, commits: Iterable[str | ConventionalCommit]
) -> tuple[str, str]:
    """Return ``(next_version, markdown)`` for ``commits`` on ``base_version``."""
    parsed = _as_commits(commits)
    version = next_version(base_version, parsed)
    return version, render_release_notes(version, parsed)
