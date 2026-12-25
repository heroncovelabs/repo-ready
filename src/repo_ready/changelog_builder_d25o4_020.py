"""Conventional Commits parser and deterministic SemVer changelog builder.

``parse_commit`` turns a commit message into a :class:`ConventionalCommit`
following the `Conventional Commits 1.0.0
<https://www.conventionalcommits.org/en/v1.0.0/>`_ header grammar
``type(scope)!: subject``.  A change is breaking when the header carries
``!`` or the message has a ``BREAKING CHANGE:`` (or ``BREAKING-CHANGE:``)
footer.  Messages that do not match the header grammar are kept as
non-conventional commits so they still appear in release notes.

``next_version`` derives the next ``MAJOR.MINOR.PATCH`` version:

- breaking change -> major, ``feat`` -> minor, ``fix``/``perf`` -> patch;
- for pre-1.0 versions (``0.y.z``) every level shifts down one step, so a
  breaking change bumps the minor and a feature bumps the patch;
- other types and non-conventional commits do not trigger a release, and
  the base version is returned unchanged.

``render_release_notes`` produces Markdown grouped as Breaking Changes,
Features, Bug Fixes and Other Changes.  Entries within a group are sorted
by scope and subject, so the output does not depend on commit order.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass

__all__ = [
    "ConventionalCommit",
    "determine_bump",
    "next_version",
    "parse_commit",
    "render_release_notes",
]

MAJOR = "major"
MINOR = "minor"
PATCH = "patch"

_HEADER_RE = re.compile(
    r"^(?P<type>[A-Za-z][A-Za-z0-9-]*)"
    r"(?:\((?P<scope>[^()\r\n]+)\))?"
    r"(?P<bang>!)?: +(?P<subject>\S.*)$"
)
_BREAKING_FOOTER_RE = re.compile(r"^BREAKING[ -]CHANGE: *(?P<note>.*)$")
_FOOTER_TOKEN_RE = re.compile(r"^(?:[A-Za-z][A-Za-z0-9-]*|BREAKING CHANGE)(?:: | #)")
_VERSION_RE = re.compile(r"^v?(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)$")

_PATCH_TYPES = frozenset({"fix", "perf"})
_RANK = {None: 0, PATCH: 1, MINOR: 2, MAJOR: 3}


@dataclass(frozen=True)
class ConventionalCommit:
    """A parsed commit message.

    ``type`` is ``None`` (and ``conventional`` is ``False``) when the header
    does not follow the Conventional Commits grammar; ``subject`` then holds
    the first line of the message.  ``type`` is normalized to lower case.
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
    """Parse a single commit message."""
    lines = message.strip().splitlines()
    header = lines[0].strip() if lines else ""
    match = _HEADER_RE.match(header)
    if match is None:
        return ConventionalCommit(type=None, scope=None, subject=header)

    scope = match.group("scope")
    note = _breaking_footer(lines[1:])
    return ConventionalCommit(
        type=match.group("type").lower(),
        scope=scope.strip() if scope else None,
        subject=match.group("subject").strip(),
        breaking=bool(match.group("bang")) or note is not None,
        breaking_note=note or None,
    )


def _breaking_footer(lines: list[str]) -> str | None:
    """Return the ``BREAKING CHANGE`` footer text, or ``None`` if absent.

    The footer value continues over following non-blank lines until the
    next footer token.  An empty string means the footer has no text.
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


def _commit_bump(commit: ConventionalCommit) -> str | None:
    if commit.breaking:
        return MAJOR
    if commit.type == "feat":
        return MINOR
    if commit.type in _PATCH_TYPES:
        return PATCH
    return None


def determine_bump(commits: Iterable[str | ConventionalCommit]) -> str | None:
    """Return the highest SemVer level (``"major"``, ``"minor"``, ``"patch"``)
    required by ``commits``, or ``None`` if none of them warrants a release.

    This is the level before the pre-1.0 adjustment in :func:`next_version`.
    """
    return max((_commit_bump(c) for c in _coerce(commits)), key=_RANK.__getitem__, default=None)


def next_version(base: str, commits: Iterable[str | ConventionalCommit]) -> str:
    """Compute the version following ``base`` (``X.Y.Z``, optional ``v``).

    Raises :class:`ValueError` if ``base`` is not a plain SemVer core version.
    """
    match = _VERSION_RE.match(base.strip())
    if match is None:
        raise ValueError(f"invalid base version: {base!r}")
    major, minor, patch = (int(part) for part in match.groups())

    bump = determine_bump(commits)
    if major == 0 and bump is not None:
        bump = MINOR if bump == MAJOR else PATCH

    if bump == MAJOR:
        return f"{major + 1}.0.0"
    if bump == MINOR:
        return f"{major}.{minor + 1}.0"
    if bump == PATCH:
        return f"{major}.{minor}.{patch + 1}"
    return f"{major}.{minor}.{patch}"


def _sort_key(commit: ConventionalCommit) -> tuple[str, str, str]:
    return (commit.scope or "", commit.type or "", commit.subject)


def _scoped(commit: ConventionalCommit, text: str) -> str:
    return f"- **{commit.scope}:** {text}" if commit.scope else f"- {text}"


def _other_entry(commit: ConventionalCommit) -> str:
    if not commit.conventional:
        return f"- {commit.subject}"
    prefix = f"{commit.type}({commit.scope})" if commit.scope else commit.type
    return f"- {prefix}: {commit.subject}"


def render_release_notes(
    version: str,
    commits: Iterable[str | ConventionalCommit],
    date: str | None = None,
) -> str:
    """Render grouped Markdown release notes for ``version``.

    Breaking commits are listed only under Breaking Changes, using the
    footer text when present.  Empty groups are omitted.
    """
    parsed = sorted(_coerce(commits), key=_sort_key)
    breaking = [c for c in parsed if c.breaking]
    features = [c for c in parsed if not c.breaking and c.type == "feat"]
    fixes = [c for c in parsed if not c.breaking and c.type == "fix"]
    others = [c for c in parsed if not c.breaking and c.type not in ("feat", "fix")]

    sections = [
        ("Breaking Changes", [_scoped(c, c.breaking_note or c.subject) for c in breaking]),
        ("Features", [_scoped(c, c.subject) for c in features]),
        ("Bug Fixes", [_scoped(c, c.subject) for c in fixes]),
        ("Other Changes", [_other_entry(c) for c in others]),
    ]

    heading = f"## {version} ({date})" if date else f"## {version}"
    lines = [heading]
    for title, entries in sections:
        if entries:
            lines += ["", f"### {title}", "", *entries]
    if len(lines) == 1:
        lines += ["", "_No changes._"]
    return "\n".join(lines) + "\n"
