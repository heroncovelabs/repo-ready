"""Conventional Commits parsing and deterministic SemVer release notes.

``parse_commit`` turns one commit message into a :class:`ConventionalCommit`
(type, optional scope, ``!`` breaking marker, ``BREAKING CHANGE`` footers and
subject).  Messages that do not follow the convention are kept with
``conventional=False`` so they can still be listed under other changes.

``next_version`` computes the next ``MAJOR.MINOR.PATCH`` from a base version
and a commit list:

- a breaking change bumps MAJOR, except while the base is ``0.x`` where it
  bumps MINOR (pre-1.0 rules);
- ``feat`` bumps MINOR (also in ``0.x``);
- ``fix`` bumps PATCH;
- anything else (including non-conventional commits) does not bump.

``render_release_notes`` produces grouped Markdown ordered as breaking
changes, features, bug fixes and other changes.  Commit order within a group
is preserved from the input, so output is fully deterministic.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Iterable, Optional, Sequence, Tuple, Union

__all__ = [
    "ConventionalCommit",
    "parse_commit",
    "parse_commits",
    "next_version",
    "render_release_notes",
]

_HEADER_RE = re.compile(
    r"^(?P<type>[A-Za-z][A-Za-z0-9_-]*)"
    r"(?:\((?P<scope>[^()]+)\))?"
    r"(?P<bang>!)?"
    r": (?P<subject>\S.*)$"
)
_FOOTER_RE = re.compile(
    r"^(?P<token>BREAKING[ -]CHANGE|[A-Za-z][A-Za-z0-9-]*)(?::[ \t]|[ \t]#)(?P<value>.*)$"
)
_VERSION_RE = re.compile(r"^v?(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)$")
_BREAKING_TOKENS = ("BREAKING CHANGE", "BREAKING-CHANGE")


@dataclass(frozen=True)
class ConventionalCommit:
    """A parsed commit message.

    ``type`` and ``scope`` are ``None`` for non-conventional commits, and
    ``breaking`` is only ever true for conventional commits.
    """

    raw: str
    subject: str
    conventional: bool = True
    type: Optional[str] = None
    scope: Optional[str] = None
    breaking: bool = False
    body: str = ""
    footers: Tuple[Tuple[str, str], ...] = field(default_factory=tuple)


def parse_commit(message: str) -> ConventionalCommit:
    """Parse a single commit message.

    Raises :class:`TypeError` for non-string input and :class:`ValueError`
    for an empty or whitespace-only message.
    """
    if not isinstance(message, str):
        raise TypeError("commit message must be a string")
    text = message.replace("\r\n", "\n").replace("\r", "\n").strip("\n")
    if not text.strip():
        raise ValueError("commit message is empty")

    lines = text.split("\n")
    header = lines[0].strip()
    rest = lines[1:]

    match = _HEADER_RE.match(header)
    if match is None:
        return ConventionalCommit(
            raw=message,
            subject=header,
            conventional=False,
            body="\n".join(rest).strip(),
        )

    footers: list = []
    body_lines: list = []
    for line in rest:
        footer = _FOOTER_RE.match(line)
        if footer is not None:
            footers.append([footer.group("token"), footer.group("value").strip()])
        elif footers and line.strip():
            # continuation line of the previous footer value
            footers[-1][1] = (footers[-1][1] + "\n" + line.strip()).strip()
        else:
            body_lines.append(line)

    footer_tuples = tuple((token, value) for token, value in footers)
    breaking = bool(match.group("bang")) or any(
        token in _BREAKING_TOKENS for token, _ in footer_tuples
    )
    return ConventionalCommit(
        raw=message,
        subject=match.group("subject").strip(),
        conventional=True,
        type=match.group("type").lower(),
        scope=match.group("scope").strip() if match.group("scope") else None,
        breaking=breaking,
        body="\n".join(body_lines).strip(),
        footers=footer_tuples,
    )


def parse_commits(messages: Iterable[str]) -> list:
    """Parse several commit messages, preserving their order."""
    return [parse_commit(message) for message in messages]


def _parse_version(version: str) -> Tuple[int, int, int]:
    if not isinstance(version, str):
        raise TypeError("version must be a string")
    match = _VERSION_RE.match(version.strip())
    if match is None:
        raise ValueError(f"invalid semantic version: {version!r}")
    major, minor, patch = (int(part) for part in match.groups())
    return major, minor, patch


def _as_commit(commit: Union[str, ConventionalCommit]) -> ConventionalCommit:
    if isinstance(commit, ConventionalCommit):
        return commit
    return parse_commit(commit)


def _bump_kind(commit: ConventionalCommit) -> Optional[str]:
    if not commit.conventional:
        return None
    if commit.breaking:
        return "major"
    if commit.type == "feat":
        return "minor"
    if commit.type == "fix":
        return "patch"
    return None


_RANK = {None: 0, "patch": 1, "minor": 2, "major": 3}


def next_version(
    base_version: str, commits: Sequence[Union[str, ConventionalCommit]]
) -> str:
    """Return the next version for ``base_version`` given ``commits``.

    ``base_version`` must be ``MAJOR.MINOR.PATCH`` (an optional leading ``v``
    is accepted).  When no commit warrants a release the base version is
    returned unchanged.
    """
    major, minor, patch = _parse_version(base_version)
    kind: Optional[str] = None
    for commit in commits:
        candidate = _bump_kind(_as_commit(commit))
        if _RANK[candidate] > _RANK[kind]:
            kind = candidate

    if kind is None:
        return f"{major}.{minor}.{patch}"
    if kind == "major":
        if major == 0:
            # pre-1.0: breaking changes move the minor version
            return f"0.{minor + 1}.0"
        return f"{major + 1}.0.0"
    if kind == "minor":
        return f"{major}.{minor + 1}.0"
    return f"{major}.{minor}.{patch + 1}"


def _entry(commit: ConventionalCommit) -> str:
    if commit.conventional and commit.scope:
        return f"- **{commit.scope}:** {commit.subject}"
    return f"- {commit.subject}"


def render_release_notes(
    version: str,
    commits: Sequence[Union[str, ConventionalCommit]],
    date: Optional[str] = None,
) -> str:
    """Render Markdown release notes for ``version``.

    Sections appear in the order *Breaking changes*, *Features*, *Bug fixes*,
    *Other changes*; empty sections are omitted.  ``date`` is appended to the
    heading when given.
    """
    _parse_version(version)
    parsed = [_as_commit(commit) for commit in commits]

    breaking = [c for c in parsed if c.breaking]
    features = [c for c in parsed if not c.breaking and c.conventional and c.type == "feat"]
    fixes = [c for c in parsed if not c.breaking and c.conventional and c.type == "fix"]
    others = [
        c
        for c in parsed
        if not c.breaking and not (c.conventional and c.type in ("feat", "fix"))
    ]

    heading = f"## [{version.strip().lstrip('v')}]"
    if date:
        heading += f" - {date}"
    lines = [heading, ""]

    sections = [
        ("Breaking changes", breaking),
        ("Features", features),
        ("Bug fixes", fixes),
        ("Other changes", others),
    ]
    blocks = []
    for title, items in sections:
        if not items:
            continue
        block = [f"### {title}", ""] + [_entry(c) for c in items]
        blocks.append("\n".join(block))
    if not blocks:
        blocks.append("_No notable changes._")
    lines.append("\n\n".join(blocks))
    return "\n".join(lines) + "\n"
