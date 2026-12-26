"""Conventional Commits parsing and deterministic SemVer release notes.

``parse_commit`` splits a commit message following the `Conventional Commits
<https://www.conventionalcommits.org/>`_ specification into its type,
optional scope, subject and breaking-change markers (a ``!`` before the colon
or a ``BREAKING CHANGE:`` / ``BREAKING-CHANGE:`` footer).  Messages whose
header does not match the specification are still returned, flagged with
``conventional=False``, so callers never lose a commit.

``next_version`` derives the next semantic version from a base version and a
list of commit messages:

- any breaking change bumps MAJOR (MINOR while the version is ``0.x``);
- otherwise a ``feat`` bumps MINOR;
- otherwise a ``fix`` or ``perf`` bumps PATCH;
- anything else leaves the version unchanged.

``render_release_notes`` produces Markdown grouped as Breaking Changes,
Features, Bug Fixes and Other Changes.  Entries inside each group are sorted
by scope and subject, so the output does not depend on commit order.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass

__all__ = [
    "ConventionalCommit",
    "next_version",
    "parse_commit",
    "render_release_notes",
]

_HEADER_RE = re.compile(
    r"^(?P<type>[A-Za-z][A-Za-z0-9-]*)"
    r"(?:\((?P<scope>[^()\r\n]*)\))?"
    r"(?P<bang>!)?: +(?P<subject>\S.*)$"
)
_BREAKING_FOOTER_RE = re.compile(r"^BREAKING[ -]CHANGE: *(?P<text>.*)$")
_FOOTER_TOKEN_RE = re.compile(r"^(?:[A-Za-z][A-Za-z0-9-]*|BREAKING CHANGE)(?:: | #)")
_VERSION_RE = re.compile(
    r"^v?(?P<major>0|[1-9]\d*)\.(?P<minor>0|[1-9]\d*)\.(?P<patch>0|[1-9]\d*)$"
)

_PATCH_TYPES = frozenset({"fix", "perf"})
_SECTIONS = ("Breaking Changes", "Features", "Bug Fixes", "Other Changes")


@dataclass(frozen=True)
class ConventionalCommit:
    """A parsed commit message.

    ``type`` is lower-cased and ``scope`` is ``None`` when absent.  For a
    non-conventional message ``type`` is ``""`` and ``subject`` is the first
    line.  ``breaking_description`` holds the ``BREAKING CHANGE`` footer text
    when present.
    """

    type: str
    scope: str | None
    subject: str
    breaking: bool
    breaking_description: str | None
    conventional: bool


def parse_commit(message: str) -> ConventionalCommit:
    """Parse one commit message; raise ``ValueError`` if it is blank."""
    lines = message.strip().splitlines()
    if not lines:
        raise ValueError("commit message is empty")
    header = lines[0].strip()
    match = _HEADER_RE.match(header)
    scope = match.group("scope") if match else None
    if match is None or (scope is not None and not scope.strip()):
        return ConventionalCommit(
            type="",
            scope=None,
            subject=header,
            breaking=False,
            breaking_description=None,
            conventional=False,
        )
    description = _breaking_footer(lines[1:])
    return ConventionalCommit(
        type=match.group("type").lower(),
        scope=scope.strip() if scope is not None else None,
        subject=match.group("subject").strip(),
        breaking=bool(match.group("bang")) or description is not None,
        breaking_description=description,
        conventional=True,
    )


def _breaking_footer(body: list[str]) -> str | None:
    """Return the ``BREAKING CHANGE`` footer text, joining continuation lines."""
    for index, line in enumerate(body):
        footer = _BREAKING_FOOTER_RE.match(line)
        if footer is None:
            continue
        parts = [footer.group("text").strip()]
        for continuation in body[index + 1 :]:
            if not continuation.strip() or _FOOTER_TOKEN_RE.match(continuation):
                break
            parts.append(continuation.strip())
        return " ".join(part for part in parts if part)
    return None


def next_version(base_version: str, messages: Iterable[str]) -> str:
    """Return the version following ``base_version`` for ``messages``.

    ``base_version`` is ``MAJOR.MINOR.PATCH`` with an optional ``v`` prefix;
    the result never carries the prefix.  Raises ``ValueError`` for any other
    version format.
    """
    match = _VERSION_RE.match(base_version.strip())
    if match is None:
        raise ValueError(f"invalid base version: {base_version!r}")
    major, minor, patch = (int(match.group(part)) for part in ("major", "minor", "patch"))
    commits = [parse_commit(message) for message in messages]
    if any(commit.breaking for commit in commits):
        if major == 0:
            return f"0.{minor + 1}.0"
        return f"{major + 1}.0.0"
    if any(commit.type == "feat" for commit in commits):
        return f"{major}.{minor + 1}.0"
    if any(commit.type in _PATCH_TYPES for commit in commits):
        return f"{major}.{minor}.{patch + 1}"
    return f"{major}.{minor}.{patch}"


def render_release_notes(
    version: str, messages: Iterable[str], date: str | None = None
) -> str:
    """Render grouped Markdown release notes for ``version``.

    Breaking commits are listed only under Breaking Changes, using the footer
    text when present.  Empty groups are omitted.
    """
    groups: dict[str, list[tuple[str, str]]] = {name: [] for name in _SECTIONS}
    for message in messages:
        commit = parse_commit(message)
        if commit.breaking:
            section = "Breaking Changes"
        elif commit.type == "feat":
            section = "Features"
        elif commit.type == "fix":
            section = "Bug Fixes"
        else:
            section = "Other Changes"
        text = commit.breaking_description or commit.subject
        groups[section].append((commit.scope or "", text))

    heading = f"## {version}" + (f" ({date})" if date else "")
    out = [heading]
    for name in _SECTIONS:
        entries = sorted(groups[name], key=lambda e: (e[0], e[1].lower(), e[1]))
        if not entries:
            continue
        out += ["", f"### {name}", ""]
        out += [
            f"- **{scope}:** {text}" if scope else f"- {text}" for scope, text in entries
        ]
    if len(out) == 1:
        out += ["", "No notable changes."]
    return "\n".join(out) + "\n"
