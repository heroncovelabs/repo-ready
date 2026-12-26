"""Conventional Commits parser and deterministic SemVer release-notes builder.

``parse_commit`` reads a single commit message following the `Conventional
Commits <https://www.conventionalcommits.org/>`_ format::

    <type>[(<scope>)][!]: <subject>

    [body]

    [BREAKING CHANGE: <description>]

and returns a :class:`ConventionalCommit`, or ``None`` when the header does
not follow the convention.

``next_version`` derives the next semantic version from a base version and a
list of commit messages:

- from ``1.0.0`` onwards a breaking change bumps MAJOR, a ``feat`` bumps
  MINOR and a ``fix`` bumps PATCH;
- before ``1.0.0`` (``0.y.z``) the public API is unstable, so a breaking
  change bumps MINOR and a ``feat`` or ``fix`` bumps PATCH;
- any other commit, conventional or not, does not trigger a release.

``render_release_notes`` produces grouped Markdown with the sections
"Breaking changes", "Features", "Fixes" and "Other changes", in that order.
Entries are sorted by scope and subject so the output does not depend on the
order in which commits were supplied.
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
    r"^(?P<type>[A-Za-z][A-Za-z0-9-]*)"
    r"(?:\((?P<scope>[^()\r\n]*[^()\s][^()\r\n]*)\))?"
    r"(?P<bang>!)?: (?P<subject>\S.*?)\s*$"
)
_BREAKING_FOOTER_RE = re.compile(r"^BREAKING[ -]CHANGE: ?(?P<note>.*)$")
_FOOTER_TOKEN_RE = re.compile(r"^(?:[A-Za-z][A-Za-z0-9-]*(?:: | #)|BREAKING[ -]CHANGE: ?)")
_VERSION_RE = re.compile(r"^v?(?P<major>0|[1-9]\d*)\.(?P<minor>0|[1-9]\d*)\.(?P<patch>0|[1-9]\d*)$")

_MAJOR, _MINOR, _PATCH = 3, 2, 1

_SECTIONS = (
    ("breaking", "Breaking changes"),
    ("feat", "Features"),
    ("fix", "Fixes"),
    ("other", "Other changes"),
)


@dataclass(frozen=True)
class ConventionalCommit:
    """A parsed Conventional Commit message."""

    type: str
    scope: str | None
    subject: str
    breaking: bool
    breaking_note: str | None = None
    body: str = ""


def parse_commit(message: str) -> ConventionalCommit | None:
    """Parse ``message``; return ``None`` if it is not a Conventional Commit."""
    lines = message.strip().splitlines()
    if not lines:
        return None
    match = _HEADER_RE.match(lines[0])
    if match is None:
        return None

    rest = lines[1:]
    breaking_note = _breaking_footer(rest)
    scope = match.group("scope")
    return ConventionalCommit(
        type=match.group("type").lower(),
        scope=scope.strip() if scope is not None else None,
        subject=match.group("subject"),
        breaking=match.group("bang") is not None or breaking_note is not None,
        breaking_note=breaking_note,
        body="\n".join(rest).strip(),
    )


def _breaking_footer(lines: list[str]) -> str | None:
    """Return the ``BREAKING CHANGE`` footer text, including continuation lines."""
    for index, line in enumerate(lines):
        match = _BREAKING_FOOTER_RE.match(line)
        if match is None:
            continue
        note = [match.group("note").strip()]
        for continuation in lines[index + 1 :]:
            if _FOOTER_TOKEN_RE.match(continuation):
                break
            note.append(continuation.strip())
        return " ".join(part for part in note if part)
    return None


def _bump_level(commit: ConventionalCommit | None) -> int:
    if commit is None:
        return 0
    if commit.breaking:
        return _MAJOR
    if commit.type == "feat":
        return _MINOR
    if commit.type == "fix":
        return _PATCH
    return 0


def next_version(base_version: str, messages: Iterable[str]) -> str:
    """Return the next ``MAJOR.MINOR.PATCH`` version after ``base_version``.

    ``base_version`` may carry a leading ``v``; the result never does.  When
    no commit warrants a release the base version is returned unchanged.
    """
    match = _VERSION_RE.match(base_version.strip())
    if match is None:
        raise ValueError(f"invalid base version: {base_version!r}")
    major, minor, patch = (int(match.group(name)) for name in ("major", "minor", "patch"))

    level = max((_bump_level(parse_commit(message)) for message in messages), default=0)
    if major == 0 and level:
        # Pre-1.0: breaking changes bump MINOR, everything else bumps PATCH.
        level = _MINOR if level == _MAJOR else _PATCH

    if level == _MAJOR:
        return f"{major + 1}.0.0"
    if level == _MINOR:
        return f"{major}.{minor + 1}.0"
    if level == _PATCH:
        return f"{major}.{minor}.{patch + 1}"
    return f"{major}.{minor}.{patch}"


def _classify(message: str) -> tuple[str, str | None, str]:
    """Return ``(section, scope, text)`` for one commit message."""
    commit = parse_commit(message)
    if commit is None:
        lines = message.strip().splitlines()
        return "other", None, lines[0].strip() if lines else ""
    if commit.breaking:
        return "breaking", commit.scope, commit.breaking_note or commit.subject
    if commit.type in ("feat", "fix"):
        return commit.type, commit.scope, commit.subject
    return "other", commit.scope, commit.subject


def render_release_notes(messages: Iterable[str], version: str) -> str:
    """Render grouped Markdown release notes for ``version``."""
    grouped: dict[str, list[tuple[str, str]]] = {key: [] for key, _ in _SECTIONS}
    for message in messages:
        section, scope, text = _classify(message)
        if text:
            grouped[section].append((scope or "", text))

    out = [f"## {version}", ""]
    for key, title in _SECTIONS:
        entries = sorted(grouped[key])
        if not entries:
            continue
        out.append(f"### {title}")
        out.append("")
        for scope, text in entries:
            prefix = f"**{scope}:** " if scope else ""
            out.append(f"- {prefix}{text}")
        out.append("")
    if len(out) == 2:
        out.extend(["_No changes._", ""])
    return "\n".join(out)


def build_changelog(base_version: str, messages: Iterable[str]) -> tuple[str, str]:
    """Return ``(next_version, release_notes_markdown)`` for ``messages``."""
    messages = list(messages)
    version = next_version(base_version, messages)
    return version, render_release_notes(messages, version)
