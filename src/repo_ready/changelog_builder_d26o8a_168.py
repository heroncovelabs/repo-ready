"""Conventional Commits parser and deterministic SemVer release-notes builder.

``parse_commit`` understands the `Conventional Commits 1.0.0
<https://www.conventionalcommits.org/>`_ header ``type(scope)!: subject``
plus ``BREAKING CHANGE:`` / ``BREAKING-CHANGE:`` footers.  Messages that do
not follow the convention parse to ``None``; they never bump the version and
are listed under "Other Changes" in the release notes.

``next_version`` applies the usual bump rules to a ``MAJOR.MINOR.PATCH`` base:

- a breaking change bumps MAJOR (MINOR while the base is ``0.x``, because
  pre-1.0 releases signal breaking changes with the minor component);
- a ``feat`` bumps MINOR;
- a ``fix`` or ``perf`` bumps PATCH;
- anything else leaves the version unchanged.

``render_release_notes`` groups commits into Breaking Changes, Features, Bug
Fixes and Other Changes (in that order).  Entries inside a section are sorted
by scope and subject, so the output does not depend on commit order.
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
    r"(?P<bang>!)?: +(?P<subject>\S.*?)\s*$"
)
_BREAKING_FOOTER_RE = re.compile(r"^BREAKING[ -]CHANGE: *(?P<text>.*)$")
_FOOTER_TOKEN_RE = re.compile(r"^(?:[A-Za-z][A-Za-z0-9-]*|BREAKING CHANGE)(?:: | #)")
_VERSION_RE = re.compile(
    r"^v?(?P<major>0|[1-9]\d*)\.(?P<minor>0|[1-9]\d*)\.(?P<patch>0|[1-9]\d*)$"
)

_PATCH_TYPES = frozenset({"fix", "perf"})
_BUMP_RANK = {None: 0, "patch": 1, "minor": 2, "major": 3}


@dataclass(frozen=True)
class ConventionalCommit:
    """A parsed Conventional Commit message."""

    type: str
    scope: str | None
    subject: str
    breaking: bool
    breaking_description: str | None = None


def parse_commit(message: str) -> ConventionalCommit | None:
    """Parse ``message``; return ``None`` if it is not a Conventional Commit."""
    lines = message.strip().splitlines()
    if not lines:
        return None
    match = _HEADER_RE.match(lines[0])
    if match is None:
        return None
    description = _breaking_footer(lines[1:])
    scope = match.group("scope")
    return ConventionalCommit(
        type=match.group("type").lower(),
        scope=scope.strip() if scope is not None else None,
        subject=match.group("subject"),
        breaking=match.group("bang") is not None or description is not None,
        breaking_description=description,
    )


def _breaking_footer(body_lines: list[str]) -> str | None:
    """Return the text of the first ``BREAKING CHANGE`` footer, if any.

    The footer value continues over following lines until a blank line or
    the next footer token.
    """
    for index, line in enumerate(body_lines):
        match = _BREAKING_FOOTER_RE.match(line)
        if match is None:
            continue
        parts = [match.group("text").strip()]
        for continuation in body_lines[index + 1 :]:
            if not continuation.strip() or _FOOTER_TOKEN_RE.match(continuation):
                break
            parts.append(continuation.strip())
        return " ".join(part for part in parts if part) or None
    return None


def bump_level(messages: Iterable[str]) -> str | None:
    """Return the strongest bump (``"major"``, ``"minor"``, ``"patch"``) or ``None``."""
    level: str | None = None
    for message in messages:
        commit = parse_commit(message)
        if commit is None:
            continue
        if commit.breaking:
            candidate: str | None = "major"
        elif commit.type == "feat":
            candidate = "minor"
        elif commit.type in _PATCH_TYPES:
            candidate = "patch"
        else:
            candidate = None
        if _BUMP_RANK[candidate] > _BUMP_RANK[level]:
            level = candidate
    return level


def next_version(base_version: str, messages: Iterable[str]) -> str:
    """Compute the next ``MAJOR.MINOR.PATCH`` version after ``base_version``.

    A leading ``v`` on ``base_version`` is accepted; the result never has one.
    Raises :class:`ValueError` if ``base_version`` is not a plain SemVer core.
    """
    match = _VERSION_RE.match(base_version.strip())
    if match is None:
        raise ValueError(f"invalid base version: {base_version!r}")
    major, minor, patch = (int(match.group(name)) for name in ("major", "minor", "patch"))
    level = bump_level(messages)
    if level == "major" and major == 0:
        level = "minor"
    if level == "major":
        return f"{major + 1}.0.0"
    if level == "minor":
        return f"{major}.{minor + 1}.0"
    if level == "patch":
        return f"{major}.{minor}.{patch + 1}"
    return f"{major}.{minor}.{patch}"


def render_release_notes(
    messages: Iterable[str], version: str, date: str | None = None
) -> str:
    """Render grouped Markdown release notes for ``messages``.

    Breaking commits are listed only under "Breaking Changes", using the
    footer description when present.  Empty sections are omitted.
    """
    breaking: list[tuple[str, str]] = []
    features: list[tuple[str, str]] = []
    fixes: list[tuple[str, str]] = []
    other: list[tuple[str, str]] = []
    for message in messages:
        commit = parse_commit(message)
        if commit is None:
            first_line = message.strip().split("\n", 1)[0].strip()
            if first_line:
                other.append(("", first_line))
        elif commit.breaking:
            breaking.append(_entry(commit, commit.breaking_description or commit.subject))
        elif commit.type == "feat":
            features.append(_entry(commit, commit.subject))
        elif commit.type == "fix":
            fixes.append(_entry(commit, commit.subject))
        else:
            other.append(_entry(commit, f"{commit.subject} ({commit.type})"))

    title = f"## {version}" + (f" ({date})" if date else "")
    out = [title, ""]
    sections = (
        ("Breaking Changes", breaking),
        ("Features", features),
        ("Bug Fixes", fixes),
        ("Other Changes", other),
    )
    for heading, entries in sections:
        if not entries:
            continue
        out.append(f"### {heading}")
        out.append("")
        out.extend(f"- {text}" for _, text in sorted(entries))
        out.append("")
    if len(out) == 2:
        out.extend(["_No notable changes._", ""])
    return "\n".join(out)


def _entry(commit: ConventionalCommit, text: str) -> tuple[str, str]:
    """Return a ``(sort key, bullet text)`` pair with a bold scope prefix."""
    if commit.scope is None:
        return ("", text)
    return (commit.scope, f"**{commit.scope}:** {text}")
