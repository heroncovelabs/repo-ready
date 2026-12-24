"""Conventional Commits parser and deterministic SemVer release-notes builder.

``parse_commit`` splits a `Conventional Commits
<https://www.conventionalcommits.org/>`_ message into its type, optional
scope, subject and breaking-change markers (a ``!`` before the colon or a
``BREAKING CHANGE:`` / ``BREAKING-CHANGE:`` footer).  Messages whose header
does not follow the convention are kept as non-conventional commits so they
still appear in the release notes.

``next_version`` derives the next ``MAJOR.MINOR.PATCH`` version from a base
version and a list of commits:

- from ``1.0.0`` on, a breaking change bumps major, ``feat`` bumps minor and
  ``fix``/``perf`` bump patch;
- before ``1.0.0`` (``0.y.z``) every level shifts down one place, so a
  breaking change bumps minor and ``feat``/``fix``/``perf`` bump patch;
- any other commit (``docs``, ``chore``, non-conventional, ...) does not
  trigger a release, and the base version is returned unchanged.

``render_release_notes`` produces Markdown grouped into Breaking Changes,
Features, Bug Fixes and Other Changes, in that order.  Entries inside each
group are sorted by scope and subject, so the output does not depend on the
order commits were supplied in.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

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
    r"(?:\((?P<scope>[^()\r\n]+)\))?"
    r"(?P<bang>!)?: (?P<subject>\S.*)$"
)
_BREAKING_FOOTER_RE = re.compile(r"^BREAKING[ -]CHANGE: ?(?P<note>.*)$")
_FOOTER_TOKEN_RE = re.compile(r"^(?:[A-Za-z][A-Za-z0-9-]*: |[A-Za-z][A-Za-z0-9-]* #)")
_VERSION_RE = re.compile(r"^v?(?P<major>0|[1-9]\d*)\.(?P<minor>0|[1-9]\d*)\.(?P<patch>0|[1-9]\d*)$")

_BUMP_ORDER = ("patch", "minor", "major")
_PATCH_TYPES = frozenset({"fix", "perf"})
_SECTIONS = (
    ("breaking", "Breaking Changes"),
    ("feat", "Features"),
    ("fix", "Bug Fixes"),
    ("other", "Other Changes"),
)


@dataclass(frozen=True)
class ConventionalCommit:
    """A parsed commit message.

    ``type`` is ``None`` for non-conventional commits, whose ``subject`` is
    the first line of the message.  ``breaking_note`` holds the text of a
    ``BREAKING CHANGE`` footer, if any.
    """

    type: str | None
    scope: str | None
    subject: str
    breaking: bool = False
    breaking_note: str | None = None

    @property
    def conventional(self) -> bool:
        return self.type is not None


def parse_commit(message: str) -> ConventionalCommit:
    """Parse one commit message into a :class:`ConventionalCommit`."""
    lines = message.strip().splitlines()
    header = lines[0].strip() if lines else ""
    match = _HEADER_RE.match(header)
    if match is None:
        return ConventionalCommit(type=None, scope=None, subject=header)

    note = _breaking_footer(lines[1:])
    scope = match.group("scope")
    return ConventionalCommit(
        type=match.group("type").lower(),
        scope=scope.strip() if scope else None,
        subject=match.group("subject").strip(),
        breaking=bool(match.group("bang")) or note is not None,
        breaking_note=note,
    )


def _breaking_footer(lines: list[str]) -> str | None:
    """Return the text of the first ``BREAKING CHANGE`` footer in ``lines``.

    The footer value continues over following lines until a blank line or
    the next footer token.
    """
    for index, line in enumerate(lines):
        match = _BREAKING_FOOTER_RE.match(line)
        if match is None:
            continue
        parts = [match.group("note").strip()]
        for continuation in lines[index + 1 :]:
            if not continuation.strip() or _FOOTER_TOKEN_RE.match(continuation):
                break
            parts.append(continuation.strip())
        return " ".join(part for part in parts if part)
    return None


def _coerce(commits: Iterable[str | ConventionalCommit]) -> list[ConventionalCommit]:
    return [c if isinstance(c, ConventionalCommit) else parse_commit(c) for c in commits]


def bump_level(
    commits: Iterable[str | ConventionalCommit], *, pre_1_0: bool = False
) -> str | None:
    """Return ``"major"``, ``"minor"``, ``"patch"`` or ``None`` for ``commits``.

    With ``pre_1_0`` the 0.x rules apply: breaking changes bump minor and
    features bump patch.
    """
    level = -1
    for commit in _coerce(commits):
        if commit.breaking:
            level = max(level, 2)
        elif commit.type == "feat":
            level = max(level, 1)
        elif commit.type in _PATCH_TYPES:
            level = max(level, 0)
    if level < 0:
        return None
    if pre_1_0:
        level = max(level - 1, 0)
    return _BUMP_ORDER[level]


def _parse_version(version: str) -> tuple[int, int, int]:
    match = _VERSION_RE.match(version.strip())
    if match is None:
        raise ValueError(f"invalid version (expected X.Y.Z): {version!r}")
    return int(match.group("major")), int(match.group("minor")), int(match.group("patch"))


def next_version(base: str, commits: Iterable[str | ConventionalCommit]) -> str:
    """Return the version following ``base`` (``X.Y.Z``, optional ``v``)."""
    major, minor, patch = _parse_version(base)
    level = bump_level(commits, pre_1_0=major == 0)
    if level == "major":
        return f"{major + 1}.0.0"
    if level == "minor":
        return f"{major}.{minor + 1}.0"
    if level == "patch":
        return f"{major}.{minor}.{patch + 1}"
    return f"{major}.{minor}.{patch}"


def _section(commit: ConventionalCommit) -> str:
    if commit.breaking:
        return "breaking"
    if commit.type in ("feat", "fix"):
        return commit.type
    return "other"


def _entry(commit: ConventionalCommit, section: str) -> str:
    text = commit.breaking_note if section == "breaking" and commit.breaking_note else commit.subject
    if section == "other" and commit.type is not None:
        label = f"{commit.type}({commit.scope})" if commit.scope else commit.type
        return f"- **{label}:** {text}"
    if commit.scope:
        return f"- **{commit.scope}:** {text}"
    return f"- {text}"


def render_release_notes(
    version: str,
    commits: Iterable[str | ConventionalCommit],
    *,
    date: str | None = None,
) -> str:
    """Render grouped Markdown release notes for ``version``.

    Each commit appears exactly once: breaking commits only under Breaking
    Changes, non-conventional and other-typed commits under Other Changes.
    Commits with an empty subject are skipped.
    """
    groups: dict[str, list[ConventionalCommit]] = {key: [] for key, _ in _SECTIONS}
    for commit in _coerce(commits):
        if commit.subject:
            groups[_section(commit)].append(commit)

    heading = f"## {version} ({date})" if date else f"## {version}"
    lines = [heading]
    for key, title in _SECTIONS:
        entries = sorted(
            groups[key],
            key=lambda c: (c.scope or "", c.type or "", c.subject.lower(), c.subject),
        )
        if not entries:
            continue
        lines += ["", f"### {title}", ""]
        lines += [_entry(commit, key) for commit in entries]
    if len(lines) == 1:
        lines += ["", "_No changes._"]
    return "\n".join(lines) + "\n"


def build_release(
    base: str,
    messages: Iterable[str],
    *,
    date: str | None = None,
) -> dict[str, Any]:
    """Return the next version, bump level and release notes for ``messages``."""
    commits = _coerce(messages)
    major = _parse_version(base)[0]
    version = next_version(base, commits)
    return {
        "version": version,
        "bump": bump_level(commits, pre_1_0=major == 0),
        "notes": render_release_notes(version, commits, date=date),
    }
