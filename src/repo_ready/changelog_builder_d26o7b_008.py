"""Conventional Commits parser and deterministic SemVer changelog builder.

- :func:`parse_commit` splits a commit message into its Conventional Commits
  parts: ``type``, optional ``scope``, the ``!`` breaking marker, the subject
  and any ``BREAKING CHANGE:`` / ``BREAKING-CHANGE:`` footer.  Messages that do
  not follow the convention are returned with ``conventional=False`` and are
  never treated as breaking.
- :func:`bump_level` and :func:`next_version` compute the next SemVer version
  from a base version and a commit list.  ``breaking`` raises the major
  number, ``feat`` the minor number and ``fix`` the patch number.  Pre-1.0
  (``0.x``) versions follow the usual 0.x convention: a breaking change bumps
  the minor number instead of the major one, so 1.0.0 is never reached
  automatically.  Other commit types do not release a new version.
- :func:`render_release_notes` renders Markdown release notes grouped as
  breaking changes, features, bug fixes and other changes.  Output depends
  only on its inputs and keeps the order in which commits were given.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

__all__ = [
    "ConventionalCommit",
    "bump_level",
    "next_version",
    "parse_commit",
    "parse_version",
    "render_release_notes",
]

_HEADER_RE = re.compile(
    r"^(?P<type>[A-Za-z]+)"
    r"(?:\((?P<scope>[^()\r\n]*)\))?"
    r"(?P<breaking>!)?"
    r": (?P<subject>\S.*)$"
)
_FOOTER_RE = re.compile(r"^BREAKING[ -]CHANGE: ?(?P<text>.*)$")
_VERSION_RE = re.compile(r"^v?(?P<major>0|[1-9]\d*)\.(?P<minor>0|[1-9]\d*)\.(?P<patch>0|[1-9]\d*)$")

_SECTIONS: tuple[tuple[str, str], ...] = (
    ("breaking", "Breaking Changes"),
    ("feat", "Features"),
    ("fix", "Bug Fixes"),
    ("other", "Other Changes"),
)


@dataclass(frozen=True)
class ConventionalCommit:
    """The parsed parts of one commit message."""

    raw: str
    conventional: bool
    type: str | None
    scope: str | None
    subject: str
    breaking: bool
    breaking_description: str | None
    body: str


def parse_commit(message: str) -> ConventionalCommit:
    """Parse a commit message into a :class:`ConventionalCommit`.

    The header is the first line.  A header of the form
    ``type(scope)!: subject`` is conventional; ``type`` is lower-cased and
    ``scope`` is ``None`` when absent.  A ``BREAKING CHANGE:`` or
    ``BREAKING-CHANGE:`` footer in the body, or a ``!`` before the colon,
    marks the commit as breaking.  Any other message is non-conventional:
    its subject is the first line, and it is never breaking.
    """
    lines = message.replace("\r\n", "\n").split("\n")
    header = lines[0].strip()
    rest = lines[1:]
    body = "\n".join(rest).strip("\n")

    match = _HEADER_RE.match(header)
    if match is None:
        return ConventionalCommit(
            raw=message,
            conventional=False,
            type=None,
            scope=None,
            subject=header,
            breaking=False,
            breaking_description=None,
            body=body,
        )

    breaking_description: str | None = None
    if match.group("breaking"):
        breaking_description = match.group("subject")

    lines_iter = iter(rest)
    for line in lines_iter:
        footer = _FOOTER_RE.match(line)
        if footer is None:
            continue
        parts = [footer.group("text").strip()]
        for cont in lines_iter:
            if not cont.strip():
                break
            parts.append(cont.strip())
        text = " ".join(part for part in parts if part)
        breaking_description = text
        break

    scope = match.group("scope")
    return ConventionalCommit(
        raw=message,
        conventional=True,
        type=match.group("type").lower(),
        scope=scope if scope else None,
        subject=match.group("subject").strip(),
        breaking=breaking_description is not None,
        breaking_description=breaking_description,
        body=body,
    )


def parse_version(version: str) -> tuple[int, int, int]:
    """Return ``(major, minor, patch)`` for ``MAJOR.MINOR.PATCH`` (optional ``v``)."""
    match = _VERSION_RE.match(version.strip())
    if match is None:
        raise ValueError(f"not a MAJOR.MINOR.PATCH version: {version!r}")
    return int(match.group("major")), int(match.group("minor")), int(match.group("patch"))


def bump_level(commits: Iterable[ConventionalCommit], *, pre_1_0: bool = False) -> str | None:
    """Return ``"major"``, ``"minor"``, ``"patch"`` or ``None`` for the commits.

    ``pre_1_0`` makes breaking changes map to ``"minor"`` (0.x rule).
    """
    level: str | None = None
    rank = {None: 0, "patch": 1, "minor": 2, "major": 3}
    for commit in commits:
        if not commit.conventional:
            continue
        if commit.breaking:
            candidate = "minor" if pre_1_0 else "major"
        elif commit.type == "feat":
            candidate = "minor"
        elif commit.type == "fix":
            candidate = "patch"
        else:
            continue
        if rank[candidate] > rank[level]:
            level = candidate
    return level


def next_version(base: str, commits: Iterable[ConventionalCommit]) -> str:
    """Return the next version after ``base`` for ``commits``.

    Returns ``base`` (normalised without a ``v`` prefix) when no commit
    warrants a release.
    """
    major, minor, patch = parse_version(base)
    level = bump_level(commits, pre_1_0=(major == 0))
    if level == "major":
        return f"{major + 1}.0.0"
    if level == "minor":
        return f"{major}.{minor + 1}.0"
    if level == "patch":
        return f"{major}.{minor}.{patch + 1}"
    return f"{major}.{minor}.{patch}"


def _entry(commit: ConventionalCommit, text: str) -> str:
    if commit.scope:
        return f"- **{commit.scope}:** {text}"
    return f"- {text}"


def render_release_notes(
    version: str,
    commits: Sequence[ConventionalCommit],
    *,
    date: str | None = None,
) -> str:
    """Render Markdown release notes for ``version``.

    Sections appear in the order Breaking Changes, Features, Bug Fixes, Other
    Changes; empty sections are omitted.  A breaking commit is listed only
    under Breaking Changes, using its footer text when present.  Non-conventional
    commits are listed under Other Changes by their first line.
    """
    groups: dict[str, list[str]] = {key: [] for key, _ in _SECTIONS}
    for commit in commits:
        if commit.breaking:
            text = commit.breaking_description or commit.subject
            groups["breaking"].append(_entry(commit, text))
        elif commit.conventional and commit.type == "feat":
            groups["feat"].append(_entry(commit, commit.subject))
        elif commit.conventional and commit.type == "fix":
            groups["fix"].append(_entry(commit, commit.subject))
        else:
            groups["other"].append(_entry(commit, commit.subject))

    heading = f"## {version}" + (f" - {date}" if date else "")
    out = [heading, ""]
    for key, title in _SECTIONS:
        if not groups[key]:
            continue
        out.append(f"### {title}")
        out.append("")
        out.extend(groups[key])
        out.append("")
    if len(out) == 2:
        out.append("No notable changes.")
        out.append("")
    return "\n".join(out).rstrip("\n") + "\n"
