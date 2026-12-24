"""Conventional Commits parser and deterministic SemVer changelog builder.

``parse_commit`` turns a commit message into a :class:`ConventionalCommit`
following the `Conventional Commits 1.0.0 <https://www.conventionalcommits.org/>`_
header grammar ``type(scope)!: subject`` plus ``BREAKING CHANGE:`` (or
``BREAKING-CHANGE:``) footers.  Messages that do not follow the grammar are
kept as non-conventional commits instead of being rejected.

``next_version`` computes the next ``MAJOR.MINOR.PATCH`` version:

- a breaking change bumps MAJOR (MINOR while the base is ``0.x``);
- a ``feat`` bumps MINOR;
- a ``fix`` bumps PATCH;
- anything else leaves the version unchanged.

While the base major version is ``0`` the public API is not considered
stable, so breaking changes never promote a release to ``1.0.0``.

``render_release_notes`` renders grouped Markdown sections in a fixed order
(breaking changes, features, bug fixes, other changes).  Entries are sorted
within each section, so the output does not depend on commit order.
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
    r"(?P<bang>!)?: (?P<subject>\S.*)$"
)
_BREAKING_FOOTER_RE = re.compile(r"^BREAKING[ -]CHANGE: (?P<note>.*)$")
_FOOTER_TOKEN_RE = re.compile(r"^(?:BREAKING CHANGE|[A-Za-z][A-Za-z0-9-]*)(?:: | #)")
_VERSION_RE = re.compile(
    r"^v?(?P<major>0|[1-9]\d*)\.(?P<minor>0|[1-9]\d*)\.(?P<patch>0|[1-9]\d*)$"
)


@dataclass(frozen=True)
class ConventionalCommit:
    """A parsed commit message.

    ``type`` is ``None`` (and ``conventional`` is ``False``) when the header
    does not follow the Conventional Commits grammar; ``subject`` then holds
    the raw first line.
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
    """Parse a commit message; raise ``ValueError`` if it is blank."""
    lines = message.strip().splitlines()
    if not lines:
        raise ValueError("commit message is empty")
    header = lines[0].strip()
    match = _HEADER_RE.match(header)
    if match is None:
        return ConventionalCommit(type=None, scope=None, subject=header)

    scope = (match.group("scope") or "").strip() or None
    note = _breaking_footer_note(lines[1:])
    return ConventionalCommit(
        type=match.group("type").lower(),
        scope=scope,
        subject=match.group("subject").strip(),
        breaking=bool(match.group("bang")) or note is not None,
        breaking_note=note,
    )


def _breaking_footer_note(lines: list[str]) -> str | None:
    """Return the first ``BREAKING CHANGE`` footer value, joining continuations."""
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


def next_version(base: str, commits: Iterable[str | ConventionalCommit]) -> str:
    """Return the next version after ``base`` for ``commits``.

    ``base`` must be ``MAJOR.MINOR.PATCH`` with an optional leading ``v``;
    the result never carries the prefix.
    """
    match = _VERSION_RE.match(base.strip())
    if match is None:
        raise ValueError(f"invalid base version: {base!r}")
    major, minor, patch = (int(match.group(part)) for part in ("major", "minor", "patch"))

    parsed = _coerce(commits)
    if any(commit.breaking for commit in parsed):
        if major == 0:
            return f"0.{minor + 1}.0"
        return f"{major + 1}.0.0"
    if any(commit.type == "feat" for commit in parsed):
        return f"{major}.{minor + 1}.0"
    if any(commit.type == "fix" for commit in parsed):
        return f"{major}.{minor}.{patch + 1}"
    return f"{major}.{minor}.{patch}"


def _scoped(label: str | None, text: str) -> str:
    return f"- **{label}:** {text}" if label else f"- {text}"


def _breaking_entry(commit: ConventionalCommit) -> str:
    entry = _scoped(commit.scope, commit.subject)
    if commit.breaking_note and commit.breaking_note != commit.subject:
        entry += f"\n  {commit.breaking_note}"
    return entry


def _other_entry(commit: ConventionalCommit) -> str:
    if not commit.conventional:
        return f"- {commit.subject}"
    label = f"{commit.type}({commit.scope})" if commit.scope else commit.type
    return _scoped(label, commit.subject)


def _sort_key(commit: ConventionalCommit) -> tuple[str, str, str]:
    return (commit.type or "", commit.scope or "", commit.subject)


def render_release_notes(version: str, commits: Iterable[str | ConventionalCommit]) -> str:
    """Render Markdown release notes for ``version`` grouped by change kind."""
    parsed = sorted(_coerce(commits), key=_sort_key)
    breaking = [c for c in parsed if c.breaking]
    features = [c for c in parsed if not c.breaking and c.type == "feat"]
    fixes = [c for c in parsed if not c.breaking and c.type == "fix"]
    others = [c for c in parsed if not c.breaking and c.type not in ("feat", "fix")]

    sections = [
        ("Breaking Changes", [_breaking_entry(c) for c in breaking]),
        ("Features", [_scoped(c.scope, c.subject) for c in features]),
        ("Bug Fixes", [_scoped(c.scope, c.subject) for c in fixes]),
        ("Other Changes", [_other_entry(c) for c in others]),
    ]
    blocks = [f"## {version}"]
    for title, entries in sections:
        if entries:
            blocks.append(f"### {title}\n\n" + "\n".join(entries))
    if len(blocks) == 1:
        blocks.append("_No changes._")
    return "\n\n".join(blocks) + "\n"
