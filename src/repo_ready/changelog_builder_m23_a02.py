"""Conventional Commits parser and deterministic SemVer release builder.

``parse_commit`` splits a commit message into the parts defined by the
`Conventional Commits <https://www.conventionalcommits.org/>`_ spec: the
``type``, an optional ``(scope)``, the ``!`` breaking marker, the subject and
any ``BREAKING CHANGE:`` / ``BREAKING-CHANGE:`` footers.  Messages whose
header does not follow the convention are kept as non-conventional commits so
they can still be listed under "Other Changes".

``next_version`` derives the next ``MAJOR.MINOR.PATCH`` version from a base
version and a list of commits:

- any breaking change bumps the major version;
- otherwise any ``feat`` bumps the minor version;
- otherwise any ``fix`` or ``perf`` bumps the patch version;
- otherwise the version is unchanged.

While the major version is ``0`` (pre-1.0 development) a breaking change
bumps the minor version instead, so ``0.x`` releases never jump to ``1.0.0``
implicitly.

``render_release_notes`` produces Markdown grouped, in this order, into
breaking changes, features, bug fixes and other changes.  Entries within a
group are sorted by scope and subject, so the output does not depend on the
order of the input commits.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass

__all__ = [
    "ConventionalCommit",
    "Release",
    "build_release",
    "bump_kind",
    "next_version",
    "parse_commit",
    "render_release_notes",
]

_HEADER_RE = re.compile(
    r"^(?P<type>[A-Za-z][A-Za-z0-9-]*)"
    r"(?:\((?P<scope>[^()\r\n]*[^()\s][^()\r\n]*)\))?"
    r"(?P<bang>!)?:[ \t]+(?P<subject>\S.*?)[ \t]*$"
)
_BREAKING_FOOTER_RE = re.compile(r"^BREAKING[ -]CHANGE:[ \t]*(?P<text>.*)$")
_FOOTER_TOKEN_RE = re.compile(r"^(?:BREAKING[ -]CHANGE|[A-Za-z][\w-]*)(?::[ \t]| #)")
_VERSION_RE = re.compile(
    r"^v?(?P<major>0|[1-9]\d*)\.(?P<minor>0|[1-9]\d*)\.(?P<patch>0|[1-9]\d*)$"
)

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

    ``type`` is lower-cased and empty for non-conventional commits, whose
    ``subject`` is simply the first line of the message.
    """

    type: str
    scope: str | None
    subject: str
    breaking: bool
    breaking_notes: tuple[str, ...]
    conventional: bool


@dataclass(frozen=True)
class Release:
    """The outcome of :func:`build_release`."""

    version: str
    notes: str


def parse_commit(message: str) -> ConventionalCommit:
    """Parse a single commit message."""
    lines = message.strip().splitlines()
    header = lines[0].strip() if lines else ""
    match = _HEADER_RE.match(header)
    if match is None:
        return ConventionalCommit(
            type="",
            scope=None,
            subject=header,
            breaking=False,
            breaking_notes=(),
            conventional=False,
        )

    notes = _breaking_notes(lines[1:])
    scope = match.group("scope")
    return ConventionalCommit(
        type=match.group("type").lower(),
        scope=scope.strip() if scope is not None else None,
        subject=match.group("subject"),
        breaking=bool(match.group("bang")) or bool(notes),
        breaking_notes=notes,
        conventional=True,
    )


def _breaking_notes(body_lines: list[str]) -> tuple[str, ...]:
    """Collect ``BREAKING CHANGE`` footer texts, joining continuation lines."""
    notes: list[str] = []
    current: list[str] | None = None
    for raw in body_lines:
        line = raw.strip()
        footer = _BREAKING_FOOTER_RE.match(line)
        if footer is not None:
            if current is not None:
                notes.append(" ".join(current))
            current = [footer.group("text")] if footer.group("text") else []
        elif current is not None:
            if not line or _FOOTER_TOKEN_RE.match(line):
                notes.append(" ".join(current))
                current = None
            else:
                current.append(line)
    if current is not None:
        notes.append(" ".join(current))
    return tuple(note for note in notes if note)


def bump_kind(commits: Iterable[ConventionalCommit]) -> str | None:
    """Return ``"major"``, ``"minor"``, ``"patch"`` or ``None`` for *commits*."""
    kind: str | None = None
    for commit in commits:
        if commit.breaking:
            return "major"
        if commit.type == "feat":
            kind = "minor"
        elif commit.type in _PATCH_TYPES and kind is None:
            kind = "patch"
    return kind


def next_version(base_version: str, commits: Iterable[ConventionalCommit]) -> str:
    """Compute the version following *base_version* (``[v]MAJOR.MINOR.PATCH``)."""
    match = _VERSION_RE.match(base_version.strip())
    if match is None:
        raise ValueError(f"invalid base version: {base_version!r}")
    major, minor, patch = (int(match.group(part)) for part in ("major", "minor", "patch"))

    kind = bump_kind(commits)
    if kind == "major" and major == 0:
        kind = "minor"
    if kind == "major":
        return f"{major + 1}.0.0"
    if kind == "minor":
        return f"{major}.{minor + 1}.0"
    if kind == "patch":
        return f"{major}.{minor}.{patch + 1}"
    return f"{major}.{minor}.{patch}"


def render_release_notes(
    version: str, commits: Iterable[ConventionalCommit], date: str | None = None
) -> str:
    """Render grouped Markdown release notes for *version*."""
    groups: dict[str, list[ConventionalCommit]] = {key: [] for key, _ in _SECTIONS}
    for commit in commits:
        groups[_section_of(commit)].append(commit)

    heading = f"## {version}" + (f" ({date})" if date else "")
    out = [heading, ""]
    for key, title in _SECTIONS:
        entries = sorted(groups[key], key=_sort_key)
        if not entries:
            continue
        out.append(f"### {title}")
        out.append("")
        for commit in entries:
            out.append(_render_entry(commit, show_type=key in ("breaking", "other")))
            out.extend(f"  - {note}" for note in commit.breaking_notes)
        out.append("")
    if len(out) == 2:
        out.extend(["_No changes._", ""])
    return "\n".join(out)


def _section_of(commit: ConventionalCommit) -> str:
    if commit.breaking:
        return "breaking"
    if commit.type == "feat":
        return "feat"
    if commit.type == "fix":
        return "fix"
    return "other"


def _sort_key(commit: ConventionalCommit) -> tuple[str, str, str, str]:
    return (commit.scope or "", commit.subject.casefold(), commit.subject, commit.type)


def _render_entry(commit: ConventionalCommit, show_type: bool) -> str:
    if not commit.conventional:
        return f"- {commit.subject}"
    label = commit.scope
    if show_type:
        label = f"{commit.type}({commit.scope})" if commit.scope else commit.type
    return f"- **{label}:** {commit.subject}" if label else f"- {commit.subject}"


def build_release(
    base_version: str, messages: Iterable[str], date: str | None = None
) -> Release:
    """Parse *messages* and return the next version with its release notes."""
    commits = [parse_commit(message) for message in messages]
    version = next_version(base_version, commits)
    return Release(version=version, notes=render_release_notes(version, commits, date))
