"""Conventional Commits parser and deterministic SemVer release-notes builder.

``parse_commit`` reads a commit message following the `Conventional Commits
<https://www.conventionalcommits.org/>`_ header format
``type(scope)!: subject`` and an optional ``BREAKING CHANGE:`` (or
``BREAKING-CHANGE:``) footer.  Messages that do not match the header format
are *non-conventional*: ``parse_commit`` returns ``None`` for them.

``next_version`` derives the next semantic version from a base version and a
list of commit messages:

- a breaking change bumps MAJOR (MINOR while the base version is ``0.x``);
- a ``feat`` bumps MINOR;
- a ``fix`` bumps PATCH;
- anything else (other types, non-conventional messages) does not bump.

``render_release_notes`` groups commits into Markdown sections in the fixed
order Breaking Changes, Features, Fixes, Other Changes.  Each commit appears
in exactly one section (breaking commits only under Breaking Changes), empty
sections are omitted and entries are sorted by scope and text, so the output
does not depend on the order of the input messages.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable

__all__ = [
    "MAJOR",
    "MINOR",
    "PATCH",
    "ConventionalCommit",
    "determine_bump",
    "next_version",
    "parse_commit",
    "render_release_notes",
]

_HEADER_RE = re.compile(
    r"^(?P<type>[A-Za-z][A-Za-z0-9-]*)"
    r"(?:\((?P<scope>[^()\s][^()]*)\))?"
    r"(?P<bang>!)?: (?P<subject>\S.*)$"
)
_BREAKING_FOOTER_RE = re.compile(r"^BREAKING[ -]CHANGE: ?(?P<text>.*)$")
_FOOTER_TOKEN_RE = re.compile(
    r"^(?:[A-Za-z][A-Za-z0-9-]*|BREAKING CHANGE)(?:: | #)"
)
_VERSION_RE = re.compile(
    r"^v?(?P<major>0|[1-9]\d*)\.(?P<minor>0|[1-9]\d*)\.(?P<patch>0|[1-9]\d*)$"
)

MAJOR = "major"
MINOR = "minor"
PATCH = "patch"
_BUMP_RANK = {None: 0, PATCH: 1, MINOR: 2, MAJOR: 3}

_SECTIONS = (
    ("breaking", "Breaking Changes"),
    ("feat", "Features"),
    ("fix", "Fixes"),
    ("other", "Other Changes"),
)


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
    header = _HEADER_RE.match(lines[0].strip())
    if header is None:
        return None

    footer = _breaking_footer(lines[1:])
    scope = header.group("scope")
    return ConventionalCommit(
        type=header.group("type").lower(),
        scope=scope.strip() if scope else None,
        subject=header.group("subject").strip(),
        breaking=bool(header.group("bang")) or footer is not None,
        breaking_description=footer or None,
    )


def _breaking_footer(lines: list[str]) -> str | None:
    """Return the ``BREAKING CHANGE`` footer text, or ``None`` if absent.

    The footer value continues over following lines until a blank line or
    the next footer token.
    """
    for index, line in enumerate(lines):
        match = _BREAKING_FOOTER_RE.match(line)
        if match is None:
            continue
        parts = [match.group("text").strip()]
        for continuation in lines[index + 1 :]:
            if not continuation.strip() or _FOOTER_TOKEN_RE.match(continuation):
                break
            parts.append(continuation.strip())
        return " ".join(part for part in parts if part)
    return None


def determine_bump(messages: Iterable[str]) -> str | None:
    """Return ``"major"``, ``"minor"``, ``"patch"`` or ``None`` for ``messages``.

    This is the bump implied by the commits alone, before pre-1.0 rules.
    """
    bump = None
    for message in messages:
        commit = parse_commit(message)
        if commit is None:
            continue
        if commit.breaking:
            level = MAJOR
        elif commit.type == "feat":
            level = MINOR
        elif commit.type == "fix":
            level = PATCH
        else:
            continue
        if _BUMP_RANK[level] > _BUMP_RANK[bump]:
            bump = level
    return bump


def next_version(base_version: str, messages: Iterable[str]) -> str:
    """Return the next ``MAJOR.MINOR.PATCH`` version after ``base_version``.

    ``base_version`` may carry a leading ``v``; the result never does.  While
    the major version is ``0`` a breaking change bumps MINOR instead of
    MAJOR.  If no commit warrants a release the base version is returned.
    """
    match = _VERSION_RE.match(base_version.strip())
    if match is None:
        raise ValueError(f"invalid base version: {base_version!r}")
    major, minor, patch = (
        int(match.group(part)) for part in ("major", "minor", "patch")
    )

    bump = determine_bump(messages)
    if bump == MAJOR and major == 0:
        bump = MINOR
    if bump == MAJOR:
        return f"{major + 1}.0.0"
    if bump == MINOR:
        return f"{major}.{minor + 1}.0"
    if bump == PATCH:
        return f"{major}.{minor}.{patch + 1}"
    return f"{major}.{minor}.{patch}"


def render_release_notes(version: str, messages: Iterable[str]) -> str:
    """Render grouped Markdown release notes for ``version``."""
    groups: dict[str, list[tuple[str, str]]] = {key: [] for key, _ in _SECTIONS}
    for message in messages:
        key, sort_key, entry = _entry(message)
        if entry:
            groups[key].append((sort_key, entry))

    out = [f"## {version}", ""]
    for key, title in _SECTIONS:
        if not groups[key]:
            continue
        out.append(f"### {title}")
        out.append("")
        out.extend(f"- {entry}" for _, entry in sorted(groups[key]))
        out.append("")
    if len(out) == 2:
        out.extend(["No notable changes.", ""])
    return "\n".join(out)


def _entry(message: str) -> tuple[str, str, str]:
    """Return ``(section key, sort key, Markdown entry)`` for one message."""
    commit = parse_commit(message)
    if commit is None:
        lines = message.strip().splitlines()
        text = lines[0].strip() if lines else ""
        return "other", f"\0{text}", text

    if commit.breaking:
        key, label = "breaking", commit.scope
        text = commit.breaking_description or commit.subject
    elif commit.type in ("feat", "fix"):
        key, label, text = commit.type, commit.scope, commit.subject
    else:
        key, text = "other", commit.subject
        label = f"{commit.type}({commit.scope})" if commit.scope else commit.type

    entry = f"**{label}:** {text}" if label else text
    return key, f"{label or ''}\0{text}", entry
