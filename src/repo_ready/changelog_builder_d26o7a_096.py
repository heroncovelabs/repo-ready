"""Conventional Commits parser and deterministic SemVer release builder.

``parse_commit`` splits a commit message following the `Conventional Commits
<https://www.conventionalcommits.org/>`_ specification into its type,
optional scope, subject and breaking-change markers (``!`` after the
type/scope or a ``BREAKING CHANGE:``/``BREAKING-CHANGE:`` footer).  Messages
that do not follow the convention are still returned, flagged as
non-conventional, so no commit is silently dropped.

``next_version`` derives the next ``MAJOR.MINOR.PATCH`` version from a base
version and a list of commits:

- ``>= 1.0.0``: breaking change -> major, ``feat`` -> minor, ``fix``/``perf``
  -> patch;
- ``0.x`` (pre-1.0, where the public API is not yet stable): breaking change
  -> minor, ``feat``/``fix``/``perf`` -> patch.

Commits of any other type, and non-conventional commits, do not trigger a
release; the base version is then returned unchanged.

``render_release_notes`` produces grouped Markdown with sections in a fixed
order (breaking changes, features, bug fixes, other changes).  Entries are
sorted within each section, so the output does not depend on commit order.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass

__all__ = [
    "ConventionalCommit",
    "bump_level",
    "build_release",
    "next_version",
    "parse_commit",
    "render_release_notes",
]

_HEADER_RE = re.compile(
    r"^(?P<type>[A-Za-z][A-Za-z0-9-]*)"
    r"(?:\((?P<scope>[^()\r\n]*)\))?"
    r"(?P<bang>!)?: (?P<subject>.*\S.*)$"
)
_BREAKING_FOOTER_RE = re.compile(r"^BREAKING[ -]CHANGE: ?(?P<description>.*)$")
_FOOTER_TOKEN_RE = re.compile(r"^(?:[A-Za-z][A-Za-z0-9-]*|BREAKING CHANGE)(?:: | #)")
_VERSION_RE = re.compile(
    r"^v?(?P<major>0|[1-9]\d*)\.(?P<minor>0|[1-9]\d*)\.(?P<patch>0|[1-9]\d*)$"
)

_PATCH_TYPES = frozenset({"fix", "perf"})
_BUMP_RANK = {"patch": 1, "minor": 2, "major": 3}


@dataclass(frozen=True)
class ConventionalCommit:
    """A parsed commit message.

    For non-conventional messages ``conventional`` is ``False``, ``type`` is
    empty and ``subject`` holds the message's first line.
    """

    type: str
    scope: str | None
    subject: str
    breaking: bool
    breaking_description: str | None
    conventional: bool


def parse_commit(message: str) -> ConventionalCommit:
    """Parse one commit message into a :class:`ConventionalCommit`."""
    lines = message.strip().splitlines()
    header = lines[0].strip() if lines else ""
    match = _HEADER_RE.match(header)
    if match is None:
        return ConventionalCommit(
            type="",
            scope=None,
            subject=header,
            breaking=False,
            breaking_description=None,
            conventional=False,
        )

    scope = (match.group("scope") or "").strip() or None
    footer_description = _breaking_footer(lines[1:])
    return ConventionalCommit(
        type=match.group("type").lower(),
        scope=scope,
        subject=match.group("subject").strip(),
        breaking=bool(match.group("bang")) or footer_description is not None,
        breaking_description=footer_description or None,
        conventional=True,
    )


def _breaking_footer(body_lines: list[str]) -> str | None:
    """Return the ``BREAKING CHANGE`` footer text, or ``None`` if absent.

    The footer value may continue over following lines until a blank line or
    the next footer token.  An empty string means the footer is present but
    carries no description.
    """
    for index, line in enumerate(body_lines):
        match = _BREAKING_FOOTER_RE.match(line)
        if match is None:
            continue
        parts = [match.group("description").strip()]
        for continuation in body_lines[index + 1 :]:
            if not continuation.strip() or _FOOTER_TOKEN_RE.match(continuation):
                break
            parts.append(continuation.strip())
        return " ".join(part for part in parts if part)
    return None


def _coerce(commits: Iterable[str | ConventionalCommit]) -> list[ConventionalCommit]:
    return [
        commit if isinstance(commit, ConventionalCommit) else parse_commit(commit)
        for commit in commits
    ]


def _parse_version(version: str) -> tuple[int, int, int]:
    match = _VERSION_RE.match(version.strip())
    if match is None:
        raise ValueError(f"not a MAJOR.MINOR.PATCH version: {version!r}")
    return (
        int(match.group("major")),
        int(match.group("minor")),
        int(match.group("patch")),
    )


def bump_level(
    base_version: str, commits: Iterable[str | ConventionalCommit]
) -> str | None:
    """Return ``"major"``, ``"minor"``, ``"patch"`` or ``None`` for no release.

    Applies the 0.x rules described in the module docstring when the base
    version's major component is zero.
    """
    pre_1_0 = _parse_version(base_version)[0] == 0
    level: str | None = None
    for commit in _coerce(commits):
        if commit.breaking:
            candidate: str | None = "minor" if pre_1_0 else "major"
        elif commit.type == "feat":
            candidate = "patch" if pre_1_0 else "minor"
        elif commit.type in _PATCH_TYPES:
            candidate = "patch"
        else:
            candidate = None
        if candidate and (level is None or _BUMP_RANK[candidate] > _BUMP_RANK[level]):
            level = candidate
    return level


def next_version(base_version: str, commits: Iterable[str | ConventionalCommit]) -> str:
    """Return the next version after ``base_version`` (a leading ``v`` is dropped)."""
    parsed = _coerce(commits)
    major, minor, patch = _parse_version(base_version)
    level = bump_level(base_version, parsed)
    if level == "major":
        return f"{major + 1}.0.0"
    if level == "minor":
        return f"{major}.{minor + 1}.0"
    if level == "patch":
        return f"{major}.{minor}.{patch + 1}"
    return f"{major}.{minor}.{patch}"


def _scoped(scope: str | None, text: str) -> str:
    return f"**{scope}:** {text}" if scope else text


def render_release_notes(
    version: str, commits: Iterable[str | ConventionalCommit]
) -> str:
    """Render grouped Markdown release notes for ``version``.

    Breaking commits are listed only under "Breaking Changes", using the
    footer description when one is given.  Empty sections are omitted.
    """
    sections: dict[str, list[tuple[str, str]]] = {
        "Breaking Changes": [],
        "Features": [],
        "Bug Fixes": [],
        "Other Changes": [],
    }
    for commit in _coerce(commits):
        scope = commit.scope or ""
        if commit.breaking:
            text = commit.breaking_description or commit.subject
            sections["Breaking Changes"].append((scope, _scoped(commit.scope, text)))
        elif commit.type == "feat":
            sections["Features"].append((scope, _scoped(commit.scope, commit.subject)))
        elif commit.type == "fix":
            sections["Bug Fixes"].append((scope, _scoped(commit.scope, commit.subject)))
        elif commit.conventional:
            prefix = f"{commit.type}({commit.scope})" if commit.scope else commit.type
            sections["Other Changes"].append((scope, f"{prefix}: {commit.subject}"))
        elif commit.subject:
            sections["Other Changes"].append(("", commit.subject))

    lines = [f"## {version}"]
    for title, entries in sections.items():
        if not entries:
            continue
        lines.extend(["", f"### {title}", ""])
        lines.extend(f"- {text}" for _, text in sorted(entries))
    if len(lines) == 1:
        lines.extend(["", "_No changes._"])
    return "\n".join(lines) + "\n"


def build_release(
    base_version: str, commits: Iterable[str | ConventionalCommit]
) -> tuple[str, str]:
    """Return ``(next_version, release_notes_markdown)`` for ``commits``."""
    parsed = _coerce(commits)
    version = next_version(base_version, parsed)
    return version, render_release_notes(version, parsed)
