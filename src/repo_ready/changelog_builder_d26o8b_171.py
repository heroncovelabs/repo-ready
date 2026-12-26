"""Conventional Commits parser and deterministic SemVer changelog builder.

``parse_commit`` turns a commit message into a :class:`Commit` following the
`Conventional Commits <https://www.conventionalcommits.org/>`_ grammar::

    type(scope)!: subject

    optional body

    BREAKING CHANGE: description

Messages whose header does not match the grammar are kept as non-conventional
commits so they can still be listed under "Other Changes".

``next_version`` computes the next ``MAJOR.MINOR.PATCH`` version from a base
version and a list of commits:

- ``>= 1.0.0``: breaking change -> major, ``feat`` -> minor, ``fix`` -> patch;
- ``0.x.y`` (pre-1.0, public API not yet stable): breaking change -> minor,
  ``feat`` / ``fix`` -> patch;
- no breaking change, ``feat`` or ``fix`` -> the base version is returned
  unchanged.

``render_release_notes`` renders grouped Markdown release notes with sections
ordered breaking changes, features, fixes, other changes.  Entries within a
section are sorted by scope and subject, so the output does not depend on the
order of the input commits.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable, Optional, Union

__all__ = [
    "Commit",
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
    r"^(?P<prefix>v?)(?P<major>0|[1-9]\d*)\.(?P<minor>0|[1-9]\d*)\.(?P<patch>0|[1-9]\d*)$"
)

_SECTIONS = (
    ("breaking", "BREAKING CHANGES"),
    ("feat", "Features"),
    ("fix", "Bug Fixes"),
    ("other", "Other Changes"),
)


@dataclass(frozen=True)
class Commit:
    """A parsed commit message.

    ``type`` and ``scope`` are ``None`` for non-conventional commits, whose
    ``subject`` is the first line of the message.  ``breaking_description``
    holds the ``BREAKING CHANGE`` footer text, if any.
    """

    subject: str
    type: Optional[str] = None
    scope: Optional[str] = None
    breaking: bool = False
    breaking_description: Optional[str] = None
    body: str = ""

    @property
    def conventional(self) -> bool:
        return self.type is not None


CommitLike = Union[str, Commit]


def parse_commit(message: str) -> Commit:
    """Parse a commit message into a :class:`Commit`."""
    lines = message.strip().splitlines()
    if not lines:
        return Commit(subject="")
    header, rest = lines[0].strip(), lines[1:]
    body = "\n".join(rest).strip()

    match = _HEADER_RE.match(header)
    if match is None:
        return Commit(subject=header, body=body)

    footer = _breaking_footer(rest)
    scope = match.group("scope")
    return Commit(
        subject=match.group("subject"),
        type=match.group("type").lower(),
        scope=scope.strip() if scope is not None else None,
        breaking=bool(match.group("bang")) or footer is not None,
        breaking_description=footer or None,
        body=body,
    )


def _breaking_footer(lines: list[str]) -> Optional[str]:
    """Return the ``BREAKING CHANGE`` footer text, or ``None`` if absent.

    The footer value continues over following lines until the next footer
    token or a blank line.
    """
    parts: Optional[list[str]] = None
    for line in lines:
        if parts is None:
            match = _BREAKING_FOOTER_RE.match(line)
            if match:
                parts = [match.group("text").strip()]
        elif not line.strip() or _FOOTER_TOKEN_RE.match(line):
            break
        else:
            parts.append(line.strip())
    if parts is None:
        return None
    return " ".join(part for part in parts if part)


def _as_commits(commits: Iterable[CommitLike]) -> list[Commit]:
    return [c if isinstance(c, Commit) else parse_commit(c) for c in commits]


def next_version(base: str, commits: Iterable[CommitLike]) -> str:
    """Return the next SemVer version after ``base`` for ``commits``.

    ``base`` must be ``MAJOR.MINOR.PATCH`` with an optional ``v`` prefix, which
    is preserved.  Raises :class:`ValueError` for any other format.
    """
    match = _VERSION_RE.match(base.strip())
    if match is None:
        raise ValueError(f"invalid base version: {base!r}")
    major, minor, patch = (int(match.group(k)) for k in ("major", "minor", "patch"))

    parsed = _as_commits(commits)
    breaking = any(c.breaking for c in parsed)
    feature = any(c.type == "feat" for c in parsed)
    fix = any(c.type == "fix" for c in parsed)

    if major == 0:
        if breaking:
            minor, patch = minor + 1, 0
        elif feature or fix:
            patch += 1
    elif breaking:
        major, minor, patch = major + 1, 0, 0
    elif feature:
        minor, patch = minor + 1, 0
    elif fix:
        patch += 1
    return f"{match.group('prefix')}{major}.{minor}.{patch}"


def _entry(commit: Commit, text: str) -> str:
    if commit.scope:
        return f"- **{commit.scope}:** {text}"
    return f"- {text}"


def _sort_key(commit: Commit, text: str) -> tuple[str, str, str]:
    return (commit.scope or "", text.lower(), text)


def render_release_notes(
    version: str, commits: Iterable[CommitLike], date: Optional[str] = None
) -> str:
    """Render grouped Markdown release notes for ``version``.

    Breaking commits are listed under "BREAKING CHANGES" (using the footer
    text when present) and also in their regular type section.  Empty
    sections are omitted.
    """
    groups: dict[str, list[tuple[Commit, str]]] = {key: [] for key, _ in _SECTIONS}
    for commit in _as_commits(commits):
        if commit.breaking:
            groups["breaking"].append((commit, commit.breaking_description or commit.subject))
        key = commit.type if commit.type in ("feat", "fix") else "other"
        groups[key].append((commit, commit.subject))

    heading = f"## {version}" + (f" ({date})" if date else "")
    out = [heading]
    for key, title in _SECTIONS:
        entries = sorted(groups[key], key=lambda item: _sort_key(*item))
        if not entries:
            continue
        out.extend(["", f"### {title}", ""])
        out.extend(_entry(commit, text) for commit, text in entries)
    return "\n".join(out) + "\n"
