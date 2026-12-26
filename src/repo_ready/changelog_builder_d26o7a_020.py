"""Conventional Commits parser with deterministic SemVer release notes.

``parse_commit`` splits a commit message following the `Conventional Commits
<https://www.conventionalcommits.org/>`_ specification into its type,
optional scope, subject, body and breaking-change marker (either the ``!``
after the type/scope or a ``BREAKING CHANGE:`` / ``BREAKING-CHANGE:``
footer).  Messages that do not follow the convention are still returned, but
flagged as non-conventional so they can be listed as "other" changes.

``next_version`` computes the next ``MAJOR.MINOR.PATCH`` version from a base
version and a list of commits:

- a breaking change bumps the major version;
- a ``feat`` commit bumps the minor version;
- a ``fix`` or ``perf`` commit bumps the patch version;
- anything else leaves the version unchanged.

While the major version is ``0`` (initial development) the public API is not
considered stable, so a breaking change bumps the minor version instead of
the major one; features and fixes behave as above.

``render_release_notes`` produces grouped Markdown with sections ordered
Breaking Changes, Features, Bug Fixes, Other Changes.  Entries within a
section are sorted by scope and subject, so the output does not depend on the
order in which commits are supplied.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass

__all__ = ["Commit", "next_version", "parse_commit", "render_release_notes"]

_HEADER_RE = re.compile(
    r"^(?P<type>[A-Za-z][A-Za-z0-9-]*)"
    r"(?:\((?P<scope>[^()\s][^()]*)\))?"
    r"(?P<bang>!)?: (?P<subject>\S.*)$"
)
_BREAKING_FOOTER_RE = re.compile(r"^BREAKING[ -]CHANGE: ?(?P<text>.*)$")
_FOOTER_TOKEN_RE = re.compile(
    r"^(?:BREAKING[ -]CHANGE|[A-Za-z][A-Za-z0-9-]*)(?:: | #)"
)
_VERSION_RE = re.compile(r"^(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)$")

_MAJOR, _MINOR, _PATCH = 3, 2, 1
_PATCH_TYPES = frozenset({"fix", "perf"})


@dataclass(frozen=True)
class Commit:
    """A parsed commit message.

    ``type`` is lower-cased and empty for non-conventional messages, whose
    ``subject`` is simply the first line of the message.  ``breaking_note``
    holds the text of a ``BREAKING CHANGE`` footer when one is present.
    """

    type: str
    scope: str | None
    subject: str
    body: str
    breaking: bool
    breaking_note: str | None
    conventional: bool


def parse_commit(message: str) -> Commit:
    """Parse a single commit ``message`` into a :class:`Commit`."""
    lines = message.strip().splitlines()
    if not lines:
        raise ValueError("commit message is empty")
    header, rest = lines[0].strip(), lines[1:]
    body = "\n".join(rest).strip()

    match = _HEADER_RE.match(header)
    if match is None:
        return Commit(
            type="",
            scope=None,
            subject=header,
            body=body,
            breaking=False,
            breaking_note=None,
            conventional=False,
        )

    scope = match.group("scope")
    note = _breaking_footer(rest)
    return Commit(
        type=match.group("type").lower(),
        scope=scope.strip() if scope else None,
        subject=match.group("subject").strip(),
        body=body,
        breaking=bool(match.group("bang")) or note is not None,
        breaking_note=note,
        conventional=True,
    )


def _breaking_footer(lines: list[str]) -> str | None:
    """Return the text of the first breaking-change footer, if any.

    The footer value continues over following lines until the next footer
    token or a blank line.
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


def _coerce(commits: Iterable[Commit | str]) -> list[Commit]:
    return [c if isinstance(c, Commit) else parse_commit(c) for c in commits]


def _bump_level(commit: Commit) -> int:
    if commit.breaking:
        return _MAJOR
    if commit.type == "feat":
        return _MINOR
    if commit.type in _PATCH_TYPES:
        return _PATCH
    return 0


def next_version(base: str, commits: Iterable[Commit | str]) -> str:
    """Return the version following ``base`` given ``commits``.

    ``base`` must be a plain ``MAJOR.MINOR.PATCH`` version (an optional
    leading ``v`` is accepted and dropped).  The base is returned unchanged
    when no commit warrants a release.
    """
    match = _VERSION_RE.match(base.strip().removeprefix("v"))
    if match is None:
        raise ValueError(f"invalid base version: {base!r}")
    major, minor, patch = (int(part) for part in match.groups())

    level = max((_bump_level(c) for c in _coerce(commits)), default=0)
    if major == 0 and level == _MAJOR:
        level = _MINOR

    if level == _MAJOR:
        return f"{major + 1}.0.0"
    if level == _MINOR:
        return f"{major}.{minor + 1}.0"
    if level == _PATCH:
        return f"{major}.{minor}.{patch + 1}"
    return f"{major}.{minor}.{patch}"


def _sort_key(commit: Commit) -> tuple[str, str, str, str]:
    return (commit.scope or "", commit.subject.lower(), commit.subject, commit.type)


def _entry(commit: Commit, text: str) -> str:
    if commit.scope:
        return f"- **{commit.scope}:** {text}"
    return f"- {text}"


def _other_entry(commit: Commit) -> str:
    if not commit.conventional:
        return f"- {commit.subject}"
    return _entry(commit, f"{commit.type}: {commit.subject}")


def render_release_notes(
    version: str, commits: Iterable[Commit | str], date: str | None = None
) -> str:
    """Render grouped Markdown release notes for ``version``.

    Breaking commits are listed only under "Breaking Changes", using the
    footer text when present and the subject otherwise.
    """
    breaking: list[Commit] = []
    features: list[Commit] = []
    fixes: list[Commit] = []
    others: list[Commit] = []
    for commit in sorted(_coerce(commits), key=_sort_key):
        if commit.breaking:
            breaking.append(commit)
        elif commit.type == "feat":
            features.append(commit)
        elif commit.type == "fix":
            fixes.append(commit)
        else:
            others.append(commit)

    sections = [
        (
            "Breaking Changes",
            [_entry(c, c.breaking_note or c.subject) for c in breaking],
        ),
        ("Features", [_entry(c, c.subject) for c in features]),
        ("Bug Fixes", [_entry(c, c.subject) for c in fixes]),
        ("Other Changes", [_other_entry(c) for c in others]),
    ]

    heading = f"## {version} ({date})" if date else f"## {version}"
    blocks = [heading]
    for title, entries in sections:
        if entries:
            blocks.append(f"### {title}\n\n" + "\n".join(entries))
    if len(blocks) == 1:
        blocks.append("No notable changes.")
    return "\n\n".join(blocks) + "\n"
