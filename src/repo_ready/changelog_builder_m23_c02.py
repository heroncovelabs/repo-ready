"""Conventional Commits parser and deterministic SemVer release builder.

``parse_commit`` turns a commit message into a :class:`Commit` following the
`Conventional Commits <https://www.conventionalcommits.org/>`_ grammar::

    <type>[(<scope>)][!]: <subject>

    [body]

    [BREAKING CHANGE: <description>]

Messages whose header does not match the grammar are still returned, with
``conventional=False``, so they can be reported under "Other Changes".

``bump_level`` and ``next_version`` derive the SemVer increment from a list
of commits:

- a breaking change bumps the major version (the minor version while the
  base version is ``0.x``, since pre-1.0 minor releases may break the API);
- a ``feat`` bumps the minor version;
- a ``fix`` or ``perf`` bumps the patch version;
- anything else (including non-conventional commits) does not bump.

``render_release_notes`` produces Markdown grouped into Breaking Changes,
Features, Bug Fixes and Other Changes, in that order.  Entries inside a group
are sorted, so the output does not depend on the order of the input commits.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass

__all__ = [
    "Commit",
    "build_release",
    "bump_level",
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
_FOOTER_TOKEN_RE = re.compile(r"^(?:BREAKING[ -]CHANGE|[A-Za-z][A-Za-z0-9-]*)(?:: | #)")
_VERSION_RE = re.compile(
    r"^v?(?P<major>0|[1-9]\d*)\.(?P<minor>0|[1-9]\d*)\.(?P<patch>0|[1-9]\d*)$"
)

_MAJOR = "major"
_MINOR = "minor"
_PATCH = "patch"
_BUMP_RANK = {None: 0, _PATCH: 1, _MINOR: 2, _MAJOR: 3}
_PATCH_TYPES = frozenset({"fix", "perf"})


@dataclass(frozen=True)
class Commit:
    """A parsed commit message.

    ``type`` and ``scope`` are ``None`` for non-conventional commits, whose
    ``subject`` is the first line of the message.  ``breaking_description``
    holds the ``BREAKING CHANGE`` footer text when one is present.
    """

    subject: str
    type: str | None = None
    scope: str | None = None
    breaking: bool = False
    breaking_description: str | None = None
    body: str = ""

    @property
    def conventional(self) -> bool:
        return self.type is not None


def parse_commit(message: str) -> Commit:
    """Parse one commit message; raise ``ValueError`` if it is blank."""
    lines = message.strip().splitlines()
    if not lines:
        raise ValueError("commit message is empty")
    header = lines[0].strip()
    body = "\n".join(lines[1:]).strip()

    match = _HEADER_RE.match(header)
    if match is None:
        return Commit(subject=header, body=body)

    breaking_description = _breaking_footer(lines[1:])
    scope = match.group("scope")
    return Commit(
        subject=match.group("subject").strip(),
        type=match.group("type").lower(),
        scope=scope.strip() if scope else None,
        breaking=bool(match.group("bang")) or breaking_description is not None,
        breaking_description=breaking_description,
        body=body,
    )


def _breaking_footer(lines: list[str]) -> str | None:
    """Return the ``BREAKING CHANGE`` footer text, including continuations."""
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


def bump_level(commits: Iterable[Commit], base_version: str) -> str | None:
    """Return ``"major"``, ``"minor"``, ``"patch"`` or ``None`` (no release)."""
    major, _, _ = _parse_version(base_version)
    level: str | None = None
    for commit in commits:
        if commit.breaking:
            candidate = _MAJOR if major > 0 else _MINOR
        elif commit.type == "feat":
            candidate = _MINOR
        elif commit.type in _PATCH_TYPES:
            candidate = _PATCH
        else:
            candidate = None
        if _BUMP_RANK[candidate] > _BUMP_RANK[level]:
            level = candidate
    return level


def next_version(base_version: str, commits: Iterable[Commit]) -> str:
    """Return the version following ``base_version`` for ``commits``.

    The base version is returned unchanged (without any ``v`` prefix) when
    no commit warrants a release.
    """
    major, minor, patch = _parse_version(base_version)
    level = bump_level(commits, base_version)
    if level == _MAJOR:
        return f"{major + 1}.0.0"
    if level == _MINOR:
        return f"{major}.{minor + 1}.0"
    if level == _PATCH:
        return f"{major}.{minor}.{patch + 1}"
    return f"{major}.{minor}.{patch}"


def render_release_notes(
    version: str, commits: Iterable[Commit], date: str | None = None
) -> str:
    """Render grouped Markdown release notes for ``version``."""
    groups: dict[str, list[str]] = {
        "Breaking Changes": [],
        "Features": [],
        "Bug Fixes": [],
        "Other Changes": [],
    }
    for commit in commits:
        if commit.breaking:
            text = commit.breaking_description or commit.subject
            groups["Breaking Changes"].append(_entry(commit.scope, text))
        elif commit.type == "feat":
            groups["Features"].append(_entry(commit.scope, commit.subject))
        elif commit.type == "fix":
            groups["Bug Fixes"].append(_entry(commit.scope, commit.subject))
        elif commit.conventional:
            label = f"{commit.type}({commit.scope})" if commit.scope else commit.type
            groups["Other Changes"].append(_entry(label, commit.subject))
        else:
            groups["Other Changes"].append(_entry(None, commit.subject))

    heading = f"## {version} ({date})" if date else f"## {version}"
    out = [heading]
    for title, entries in groups.items():
        if entries:
            out.extend(["", f"### {title}", ""])
            out.extend(sorted(entries, key=lambda entry: (entry.casefold(), entry)))
    if len(out) == 1:
        out.extend(["", "No notable changes."])
    return "\n".join(out) + "\n"


def build_release(
    base_version: str, messages: Iterable[str], date: str | None = None
) -> tuple[str, str]:
    """Parse ``messages`` and return ``(next_version, release_notes)``."""
    commits = [parse_commit(message) for message in messages]
    version = next_version(base_version, commits)
    return version, render_release_notes(version, commits, date)


def _entry(label: str | None, text: str) -> str:
    return f"- **{label}:** {text}" if label else f"- {text}"


def _parse_version(version: str) -> tuple[int, int, int]:
    match = _VERSION_RE.match(version.strip())
    if match is None:
        raise ValueError(f"invalid base version: {version!r}")
    return int(match.group("major")), int(match.group("minor")), int(match.group("patch"))
