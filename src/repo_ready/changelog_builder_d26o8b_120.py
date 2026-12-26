"""Conventional Commits parser and deterministic SemVer release-notes builder.

``parse_commit`` splits a commit message into its `Conventional Commits
<https://www.conventionalcommits.org/>`_ parts: ``type``, optional ``scope``,
the ``!`` breaking marker, ``BREAKING CHANGE:`` / ``BREAKING-CHANGE:`` footers
and the subject.  Messages whose header does not follow the convention are
kept as non-conventional commits (``type`` is ``None``) rather than rejected.

``next_version`` derives the next ``MAJOR.MINOR.PATCH`` version from a base
version and a list of commit messages:

- a breaking change bumps MAJOR, a ``feat`` bumps MINOR, a ``fix`` bumps PATCH;
- before 1.0.0 (``0.y.z``) the public API is not considered stable, so a
  breaking change bumps MINOR instead of MAJOR, and a ``feat`` bumps PATCH;
- other types and non-conventional commits do not trigger a release, so the
  base version is returned unchanged.

``render_release_notes`` produces Markdown grouped into breaking changes,
features, bug fixes and other changes, in that order.  Entries within a group
are sorted, so the output does not depend on the order of the input commits.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass

__all__ = [
    "Commit",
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
_BREAKING_FOOTER_RE = re.compile(r"^BREAKING[ -]CHANGE: ?(?P<text>.*)$")
_FOOTER_TOKEN_RE = re.compile(r"^(?:[A-Za-z][A-Za-z0-9-]*|BREAKING CHANGE)(?:: | #)")
_VERSION_RE = re.compile(
    r"^v?(?P<major>0|[1-9]\d*)\.(?P<minor>0|[1-9]\d*)\.(?P<patch>0|[1-9]\d*)$"
)

_SECTIONS = (
    ("breaking", "⚠ BREAKING CHANGES"),
    ("feat", "Features"),
    ("fix", "Bug Fixes"),
    ("other", "Other Changes"),
)


@dataclass(frozen=True)
class Commit:
    """A parsed commit message.

    ``type`` and ``scope`` are ``None`` when absent; ``type`` is lower-cased.
    ``breaking_notes`` holds the text of every breaking-change footer, in
    message order.  ``conventional`` is ``False`` when the header does not
    follow the Conventional Commits format, in which case ``subject`` is the
    whole header line.
    """

    type: str | None
    scope: str | None
    subject: str
    breaking: bool
    breaking_notes: tuple[str, ...] = ()

    @property
    def conventional(self) -> bool:
        return self.type is not None


def parse_commit(message: str) -> Commit:
    """Parse a single commit ``message``.

    Raises :class:`ValueError` if the message has no non-blank header line.
    """
    lines = message.strip().splitlines()
    if not lines:
        raise ValueError("commit message is empty")
    header = lines[0].strip()
    match = _HEADER_RE.match(header)
    if match is None:
        return Commit(type=None, scope=None, subject=header, breaking=False)

    footers = _breaking_footers(lines[1:])
    scope = match.group("scope")
    return Commit(
        type=match.group("type").lower(),
        scope=scope.strip() if scope else None,
        subject=match.group("subject").strip(),
        breaking=bool(match.group("bang")) or bool(footers),
        breaking_notes=tuple(note for note in footers if note),
    )


def next_version(base_version: str, messages: Iterable[str]) -> str:
    """Return the version that follows ``base_version`` given ``messages``.

    ``base_version`` is ``MAJOR.MINOR.PATCH`` with an optional ``v`` prefix;
    the result never carries the prefix.  Raises :class:`ValueError` for any
    other version format.
    """
    match = _VERSION_RE.match(base_version.strip())
    if match is None:
        raise ValueError(f"invalid base version: {base_version!r}")
    major, minor, patch = (int(part) for part in match.group("major", "minor", "patch"))

    commits = [parse_commit(message) for message in messages]
    breaking = any(commit.breaking for commit in commits)
    feature = any(commit.type == "feat" for commit in commits)
    fix = any(commit.type == "fix" for commit in commits)

    if major == 0:
        if breaking:
            return f"0.{minor + 1}.0"
        if feature or fix:
            return f"0.{minor}.{patch + 1}"
    else:
        if breaking:
            return f"{major + 1}.0.0"
        if feature:
            return f"{major}.{minor + 1}.0"
        if fix:
            return f"{major}.{minor}.{patch + 1}"
    return f"{major}.{minor}.{patch}"


def render_release_notes(version: str, messages: Iterable[str]) -> str:
    """Render Markdown release notes for ``version`` from ``messages``.

    Each commit appears in exactly one section: breaking commits under
    breaking changes (one entry per footer note, or the subject when there is
    none), then ``feat`` under features, ``fix`` under bug fixes and anything
    else, including non-conventional commits, under other changes.  Empty
    sections are omitted.
    """
    groups: dict[str, list[str]] = {key: [] for key, _ in _SECTIONS}
    for commit in (parse_commit(message) for message in messages):
        if commit.breaking:
            for text in commit.breaking_notes or (commit.subject,):
                groups["breaking"].append(_entry(commit.scope, text))
        elif commit.type in ("feat", "fix"):
            groups[commit.type].append(_entry(commit.scope, commit.subject))
        elif commit.type is None:
            groups["other"].append(f"- {commit.subject}")
        else:
            groups["other"].append(_entry(commit.scope, commit.subject, commit.type))

    lines = [f"## {version}"]
    for key, title in _SECTIONS:
        if groups[key]:
            lines += ["", f"### {title}", ""] + sorted(groups[key])
    if len(lines) == 1:
        lines += ["", "_No changes._"]
    return "\n".join(lines) + "\n"


def build_release(base_version: str, messages: Iterable[str]) -> tuple[str, str]:
    """Return ``(next_version, release_notes)`` for ``messages``."""
    messages = list(messages)
    version = next_version(base_version, messages)
    return version, render_release_notes(version, messages)


def _breaking_footers(body_lines: list[str]) -> list[str]:
    """Collect breaking-change footer texts, joining continuation lines.

    A footer with no text yields an empty string, so its presence still
    marks the commit as breaking.
    """
    footers: list[list[str]] = []
    in_footer = False
    for line in body_lines:
        stripped = line.strip()
        footer = _BREAKING_FOOTER_RE.match(stripped)
        if footer is not None:
            footers.append([footer.group("text").strip()])
            in_footer = True
        elif in_footer and stripped and not _FOOTER_TOKEN_RE.match(stripped):
            footers[-1].append(stripped)
        else:
            in_footer = False
    return [" ".join(part for part in parts if part) for parts in footers]


def _entry(scope: str | None, text: str, prefix: str | None = None) -> str:
    label = f"{prefix}({scope})" if prefix and scope else prefix or scope
    return f"- **{label}:** {text}" if label else f"- {text}"
