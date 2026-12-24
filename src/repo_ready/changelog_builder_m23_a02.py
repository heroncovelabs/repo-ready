"""Conventional Commits parser and deterministic SemVer changelog builder.

``parse_commit`` splits a commit message into the parts defined by the
`Conventional Commits <https://www.conventionalcommits.org/>`_ spec: type,
optional scope, ``!`` breaking marker, subject and a ``BREAKING CHANGE``
(or ``BREAKING-CHANGE``) footer.  Messages whose header does not follow the
``type(scope)!: subject`` shape are kept as non-conventional commits.

``next_version`` derives the next ``MAJOR.MINOR.PATCH`` version from a base
version and a list of commits:

- a breaking change bumps major (minor while the base is ``0.x``);
- a ``feat`` bumps minor (patch while the base is ``0.x``);
- a ``fix`` or ``perf`` bumps patch;
- anything else (other types, non-conventional commits) bumps nothing.

``render_release_notes`` renders grouped Markdown with sections ordered
Breaking Changes, Features, Bug Fixes, Other Changes.  Entries within a
section are sorted, so the output depends only on the set of commits.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable

__all__ = [
    "ConventionalCommit",
    "bump_level",
    "next_version",
    "parse_commit",
    "render_release_notes",
]

_HEADER_RE = re.compile(
    r"^(?P<type>[A-Za-z][A-Za-z0-9-]*)"
    r"(?:\((?P<scope>[^()\r\n]+)\))?"
    r"(?P<bang>!)?: (?P<subject>\S.*)$"
)
_FOOTER_RE = re.compile(
    r"^(?P<token>BREAKING CHANGE|BREAKING-CHANGE|[A-Za-z][A-Za-z0-9-]*)"
    r"(?:: | #)(?P<value>.*)$"
)
_BREAKING_TOKENS = frozenset({"BREAKING CHANGE", "BREAKING-CHANGE"})
_VERSION_RE = re.compile(
    r"^v?(?P<major>0|[1-9]\d*)\.(?P<minor>0|[1-9]\d*)\.(?P<patch>0|[1-9]\d*)$"
)
_PATCH_TYPES = frozenset({"fix", "perf"})
_LEVELS = ("patch", "minor", "major")


@dataclass(frozen=True)
class ConventionalCommit:
    """A parsed commit message.

    ``type`` is lower-cased and is ``None`` for non-conventional commits,
    whose ``subject`` is the first line of the message.
    """

    type: str | None
    scope: str | None
    subject: str
    breaking: bool = False
    breaking_description: str | None = None

    @property
    def conventional(self) -> bool:
        return self.type is not None


def parse_commit(message: str) -> ConventionalCommit:
    """Parse one commit message into a :class:`ConventionalCommit`."""
    lines = message.strip().splitlines()
    header = lines[0].strip() if lines else ""
    match = _HEADER_RE.match(header)
    if match is None:
        return ConventionalCommit(type=None, scope=None, subject=header)

    description = _breaking_footer(lines[1:])
    scope = match.group("scope")
    return ConventionalCommit(
        type=match.group("type").lower(),
        scope=scope.strip() if scope else None,
        subject=match.group("subject").strip(),
        breaking=bool(match.group("bang")) or description is not None,
        breaking_description=description,
    )


def _breaking_footer(lines: list[str]) -> str | None:
    """Return the ``BREAKING CHANGE`` footer text, including continuations."""
    collected: list[str] | None = None
    for line in lines:
        footer = _FOOTER_RE.match(line)
        if footer is not None:
            if collected is not None:
                break
            if footer.group("token") in _BREAKING_TOKENS:
                collected = [footer.group("value").strip()]
        elif collected is not None and line.strip():
            collected.append(line.strip())
    if collected is None:
        return None
    return " ".join(part for part in collected if part) or None


def _as_commits(
    commits: Iterable[str | ConventionalCommit],
) -> list[ConventionalCommit]:
    return [
        c if isinstance(c, ConventionalCommit) else parse_commit(c)
        for c in commits
    ]


def _parse_version(version: str) -> tuple[int, int, int]:
    match = _VERSION_RE.match(version.strip())
    if match is None:
        raise ValueError(f"not a MAJOR.MINOR.PATCH version: {version!r}")
    return int(match["major"]), int(match["minor"]), int(match["patch"])


def bump_level(
    base_version: str, commits: Iterable[str | ConventionalCommit]
) -> str | None:
    """Return ``"major"``, ``"minor"``, ``"patch"`` or ``None`` for no bump.

    The level already accounts for the pre-1.0 rules of a ``0.x`` base.
    """
    major, _, _ = _parse_version(base_version)
    pre_one = major == 0
    best = -1
    for commit in _as_commits(commits):
        if commit.breaking:
            level = "minor" if pre_one else "major"
        elif commit.type == "feat":
            level = "patch" if pre_one else "minor"
        elif commit.type in _PATCH_TYPES:
            level = "patch"
        else:
            continue
        best = max(best, _LEVELS.index(level))
    return _LEVELS[best] if best >= 0 else None


def next_version(
    base_version: str, commits: Iterable[str | ConventionalCommit]
) -> str:
    """Return the next ``MAJOR.MINOR.PATCH`` version after ``base_version``.

    A leading ``v`` on the base is accepted; the result never has one.  When
    no commit warrants a release the base version is returned unchanged.
    """
    major, minor, patch = _parse_version(base_version)
    level = bump_level(base_version, commits)
    if level == "major":
        return f"{major + 1}.0.0"
    if level == "minor":
        return f"{major}.{minor + 1}.0"
    if level == "patch":
        return f"{major}.{minor}.{patch + 1}"
    return f"{major}.{minor}.{patch}"


def _entry(commit: ConventionalCommit) -> str:
    scope = f"**{commit.scope}:** " if commit.scope else ""
    return f"- {scope}{commit.subject}"


def _other_entry(commit: ConventionalCommit) -> str:
    if commit.type is None:
        return f"- {commit.subject}"
    scope = f"({commit.scope})" if commit.scope else ""
    return f"- {commit.type}{scope}: {commit.subject}"


def _sort_key(commit: ConventionalCommit) -> tuple[str, str, str]:
    return (commit.type or "", commit.scope or "", commit.subject)


def render_release_notes(
    version: str,
    commits: Iterable[str | ConventionalCommit],
    date: str | None = None,
) -> str:
    """Render grouped Markdown release notes for ``version``.

    Each commit appears in exactly one section: breaking commits under
    Breaking Changes (with their footer text as a sub-bullet), then ``feat``
    under Features, ``fix`` under Bug Fixes and everything else under Other
    Changes.  Empty sections are omitted.
    """
    parsed = sorted(_as_commits(commits), key=_sort_key)
    breaking = [c for c in parsed if c.breaking]
    features = [c for c in parsed if not c.breaking and c.type == "feat"]
    fixes = [c for c in parsed if not c.breaking and c.type == "fix"]
    others = [
        c for c in parsed if not c.breaking and c.type not in ("feat", "fix")
    ]

    breaking_lines: list[str] = []
    for commit in breaking:
        breaking_lines.append(_entry(commit))
        if commit.breaking_description:
            breaking_lines.append(f"  - {commit.breaking_description}")

    sections = [
        ("Breaking Changes", breaking_lines),
        ("Features", [_entry(c) for c in features]),
        ("Bug Fixes", [_entry(c) for c in fixes]),
        ("Other Changes", [_other_entry(c) for c in others]),
    ]

    heading = f"## {version}" + (f" ({date})" if date else "")
    out = [heading, ""]
    for title, lines in sections:
        if lines:
            out += [f"### {title}", "", *lines, ""]
    if len(out) == 2:
        out += ["_No notable changes._", ""]
    return "\n".join(out).rstrip("\n") + "\n"
