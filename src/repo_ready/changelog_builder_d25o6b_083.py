"""Conventional Commits parser and deterministic SemVer changelog builder.

``parse_commit`` splits a commit message following the `Conventional Commits
<https://www.conventionalcommits.org/>`_ specification into its type,
optional scope, subject and breaking-change markers (a ``!`` before the colon
or a ``BREAKING CHANGE:`` / ``BREAKING-CHANGE:`` footer).  Messages that do
not follow the convention are still accepted and reported with
``conventional=False``.

``next_version`` derives the next semantic version from a base version and a
list of commits:

- ``>= 1.0.0``: breaking change -> major, ``feat`` -> minor, ``fix`` -> patch;
- ``0.y.z`` (pre-1.0, where the minor number plays the role of major):
  breaking change -> minor, ``feat`` or ``fix`` -> patch.

Any other commit leaves the version unchanged.

``render_release_notes`` produces Markdown release notes grouped into
Breaking Changes, Features, Bug Fixes and Other Changes.  Entries within each
group are sorted, so the output does not depend on commit order.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass

__all__ = [
    "ConventionalCommit",
    "build_changelog",
    "next_version",
    "parse_commit",
    "render_release_notes",
]

_HEADER_RE = re.compile(
    r"^(?P<type>[A-Za-z][A-Za-z0-9_-]*)"
    r"(?:\((?P<scope>[^()\r\n]*)\))?"
    r"(?P<bang>!)?"
    r":[ \t]+(?P<subject>\S.*?)[ \t]*$"
)
_BREAKING_FOOTER_RE = re.compile(r"^BREAKING[ -]CHANGE:[ \t]*(?P<note>.*?)[ \t]*$")
_FOOTER_TOKEN_RE = re.compile(r"^(?:[A-Za-z][A-Za-z0-9-]*|BREAKING CHANGE)(?:: | #)")
_VERSION_RE = re.compile(
    r"^v?(?P<major>0|[1-9]\d*)\.(?P<minor>0|[1-9]\d*)\.(?P<patch>0|[1-9]\d*)$"
)

_BUMP_NONE, _BUMP_PATCH, _BUMP_MINOR, _BUMP_MAJOR = range(4)


@dataclass(frozen=True)
class ConventionalCommit:
    """A parsed commit message.

    For non-conventional messages ``type`` and ``scope`` are ``None``,
    ``breaking`` is ``False`` and ``subject`` is the first line.
    ``breaking_note`` holds the text of a ``BREAKING CHANGE`` footer, if any.
    """

    type: str | None
    scope: str | None
    subject: str
    breaking: bool = False
    breaking_note: str | None = None
    conventional: bool = True


def parse_commit(message: str) -> ConventionalCommit:
    """Parse a single commit message into a :class:`ConventionalCommit`."""
    lines = message.strip().splitlines()
    header = lines[0].strip() if lines else ""
    match = _HEADER_RE.match(header)
    if match is None:
        return ConventionalCommit(type=None, scope=None, subject=header, conventional=False)

    scope = (match.group("scope") or "").strip() or None
    note = _breaking_footer(lines[1:])
    return ConventionalCommit(
        type=match.group("type").lower(),
        scope=scope,
        subject=match.group("subject"),
        breaking=match.group("bang") is not None or note is not None,
        breaking_note=note,
    )


def _breaking_footer(body: list[str]) -> str | None:
    """Return the ``BREAKING CHANGE`` footer text (with continuations) or ``None``."""
    for index, line in enumerate(body):
        match = _BREAKING_FOOTER_RE.match(line)
        if match is None:
            continue
        parts = [match.group("note")] if match.group("note") else []
        for continuation in body[index + 1 :]:
            if not continuation.strip() or _FOOTER_TOKEN_RE.match(continuation):
                break
            parts.append(continuation.strip())
        return " ".join(parts)
    return None


def _coerce(commits: Iterable[str | ConventionalCommit]) -> list[ConventionalCommit]:
    return [c if isinstance(c, ConventionalCommit) else parse_commit(c) for c in commits]


def _bump_level(commit: ConventionalCommit) -> int:
    if commit.breaking:
        return _BUMP_MAJOR
    if commit.type == "feat":
        return _BUMP_MINOR
    if commit.type == "fix":
        return _BUMP_PATCH
    return _BUMP_NONE


def next_version(base: str, commits: Iterable[str | ConventionalCommit]) -> str:
    """Return the next ``MAJOR.MINOR.PATCH`` version after ``base``.

    ``base`` may carry a leading ``v``; the result never does.  Raises
    :class:`ValueError` if ``base`` is not a plain semantic version.
    """
    match = _VERSION_RE.match(base.strip())
    if match is None:
        raise ValueError(f"invalid base version: {base!r}")
    major, minor, patch = (int(match.group(name)) for name in ("major", "minor", "patch"))

    level = max((_bump_level(c) for c in _coerce(commits)), default=_BUMP_NONE)
    if major == 0 and level != _BUMP_NONE:
        # Pre-1.0: breaking changes bump the minor, everything else the patch.
        level = _BUMP_MINOR if level == _BUMP_MAJOR else _BUMP_PATCH

    if level == _BUMP_MAJOR:
        return f"{major + 1}.0.0"
    if level == _BUMP_MINOR:
        return f"{major}.{minor + 1}.0"
    if level == _BUMP_PATCH:
        return f"{major}.{minor}.{patch + 1}"
    return f"{major}.{minor}.{patch}"


def _entry(commit: ConventionalCommit, *, with_type: bool = False) -> str:
    if not commit.conventional:
        return f"- {commit.subject}"
    if with_type:
        scope = f"({commit.scope})" if commit.scope else ""
        return f"- {commit.type}{scope}: {commit.subject}"
    scope = f"**{commit.scope}:** " if commit.scope else ""
    return f"- {scope}{commit.subject}"


def _sort_key(commit: ConventionalCommit) -> tuple[str, str, str]:
    return (commit.type or "", commit.scope or "", commit.subject)


def render_release_notes(version: str, commits: Iterable[str | ConventionalCommit]) -> str:
    """Render grouped Markdown release notes for ``version``.

    Breaking commits appear only under Breaking Changes, with their footer
    note as a nested bullet.  Empty groups are omitted.
    """
    parsed = sorted(_coerce(commits), key=_sort_key)
    breaking = [c for c in parsed if c.breaking]
    features = [c for c in parsed if not c.breaking and c.type == "feat"]
    fixes = [c for c in parsed if not c.breaking and c.type == "fix"]
    others = [c for c in parsed if not c.breaking and c.type not in ("feat", "fix")]

    sections: list[str] = [f"## {version}"]
    if breaking:
        entries = []
        for commit in breaking:
            entries.append(_entry(commit))
            if commit.breaking_note:
                entries.append(f"  - {commit.breaking_note}")
        sections.append("### Breaking Changes\n\n" + "\n".join(entries))
    if features:
        sections.append("### Features\n\n" + "\n".join(_entry(c) for c in features))
    if fixes:
        sections.append("### Bug Fixes\n\n" + "\n".join(_entry(c) for c in fixes))
    if others:
        sections.append(
            "### Other Changes\n\n" + "\n".join(_entry(c, with_type=True) for c in others)
        )
    if len(sections) == 1:
        sections.append("_No changes._")
    return "\n\n".join(sections) + "\n"


def build_changelog(base: str, messages: Iterable[str]) -> tuple[str, str]:
    """Return ``(next_version, release_notes)`` for raw commit ``messages``."""
    commits = _coerce(messages)
    version = next_version(base, commits)
    return version, render_release_notes(version, commits)
