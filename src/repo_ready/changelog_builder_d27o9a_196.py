"""Conventional Commits parsing and deterministic SemVer release builder.

- :func:`parse_commit` parses one commit message into a :class:`ParsedCommit`
  (type, optional scope, ``!`` breaking marker, ``BREAKING CHANGE`` footer,
  subject).  Messages that do not follow the convention are returned with
  ``conventional=False`` and ``type=None`` instead of raising.
- :func:`next_version` computes the next SemVer version from a base version
  and a commit list.  Pre-1.0 (``0.x``) projects follow the usual convention:
  a breaking change bumps the minor version and resets the patch version, while
  features and fixes bump the patch version.
- :func:`render_release_notes` renders grouped Markdown release notes ordered
  as breaking changes, features, fixes, other changes.
- :func:`build_release` combines the above into one result dict.

Everything is pure and deterministic: no dates, clocks or environment access.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Iterable, Sequence

__all__ = [
    "ParsedCommit",
    "NextVersion",
    "parse_commit",
    "parse_commits",
    "next_version",
    "render_release_notes",
    "build_release",
]

_HEADER_RE = re.compile(
    r"^(?P<type>[A-Za-z]+)"
    r"(?:\((?P<scope>[^()\r\n]+)\))?"
    r"(?P<breaking>!)?"
    r": (?P<subject>\S.*)$"
)
_FOOTER_RE = re.compile(
    r"^(?P<token>BREAKING[ -]CHANGE)(?::[ \t]*| #)(?P<value>.*)$"
)
_VERSION_RE = re.compile(
    r"^v?(?P<major>0|[1-9]\d*)\.(?P<minor>0|[1-9]\d*)\.(?P<patch>0|[1-9]\d*)$"
)

_SECTIONS: tuple[tuple[str, str], ...] = (
    ("breaking", "Breaking changes"),
    ("feat", "Features"),
    ("fix", "Fixes"),
    ("other", "Other changes"),
)


@dataclass(frozen=True)
class ParsedCommit:
    """A parsed commit message.

    ``type`` and ``scope`` are lower-cased type and the scope text as written.
    ``breaking`` is true for a ``!`` marker or a ``BREAKING CHANGE`` footer.
    ``breaking_description`` holds the text of the ``BREAKING CHANGE`` footer
    (empty when the breaking marker is only a ``!``).  ``subject`` is the
    header description; for non-conventional messages it is the first line.
    """

    message: str
    conventional: bool
    type: str | None
    scope: str | None
    subject: str
    body: str
    breaking: bool
    breaking_description: str


@dataclass(frozen=True)
class NextVersion:
    """Result of :func:`next_version`.

    ``bump`` is one of ``"major"``, ``"minor"``, ``"patch"`` or ``"none"``.
    ``version`` is the ``MAJOR.MINOR.PATCH`` string after the bump (equal to the
    base version when ``bump`` is ``"none"``).
    """

    previous: str
    version: str
    bump: str


def parse_commit(message: str) -> ParsedCommit:
    """Parse one commit ``message``.

    Raises :class:`TypeError` for non-string input and :class:`ValueError` for
    an empty or whitespace-only message.  A message whose first line does not
    match ``type(scope)!: subject`` is returned as non-conventional.
    """
    if not isinstance(message, str):
        raise TypeError("message must be a str")
    if not message.strip():
        raise ValueError("commit message must not be empty")

    text = message.replace("\r\n", "\n").strip("\n")
    lines = text.split("\n")
    header = lines[0].strip()
    rest = lines[1:]
    body = "\n".join(rest).strip("\n")

    footer_breaking = ""
    footer_found = False
    for line in rest:
        footer = _FOOTER_RE.match(line.strip())
        if footer is not None:
            footer_found = True
            footer_breaking = footer.group("value").strip()
            break

    match = _HEADER_RE.match(header)
    if match is None or not match.group("subject").strip():
        return ParsedCommit(
            message=message,
            conventional=False,
            type=None,
            scope=None,
            subject=header,
            body=body,
            breaking=False,
            breaking_description="",
        )

    scope = match.group("scope")
    if scope is not None:
        scope = scope.strip()
        if not scope:
            return ParsedCommit(
                message=message,
                conventional=False,
                type=None,
                scope=None,
                subject=header,
                body=body,
                breaking=False,
                breaking_description="",
            )
    breaking = match.group("breaking") is not None or footer_found
    return ParsedCommit(
        message=message,
        conventional=True,
        type=match.group("type").lower(),
        scope=scope,
        subject=match.group("subject").strip(),
        body=body,
        breaking=breaking,
        breaking_description=footer_breaking,
    )


def parse_commits(messages: Iterable[str]) -> list[ParsedCommit]:
    """Parse every message in ``messages`` preserving order.

    Raises :class:`TypeError` if ``messages`` is a plain string or contains a
    non-string item, and :class:`ValueError` for an empty message.
    """
    if isinstance(messages, (str, bytes)):
        raise TypeError("messages must be an iterable of str, not a single str")
    return [parse_commit(message) for message in messages]


def _coerce_commits(commits: Iterable[ParsedCommit | str]) -> list[ParsedCommit]:
    if isinstance(commits, (str, bytes)):
        raise TypeError("commits must be an iterable, not a single str")
    result: list[ParsedCommit] = []
    for item in commits:
        if isinstance(item, ParsedCommit):
            result.append(item)
        elif isinstance(item, str):
            result.append(parse_commit(item))
        else:
            raise TypeError("each commit must be a str or ParsedCommit")
    return result


def _parse_base(base: str) -> tuple[int, int, int]:
    if not isinstance(base, str):
        raise TypeError("base version must be a str")
    match = _VERSION_RE.match(base.strip())
    if match is None:
        raise ValueError(f"invalid base version (expected MAJOR.MINOR.PATCH): {base!r}")
    return (int(match.group("major")), int(match.group("minor")), int(match.group("patch")))


def next_version(base: str, commits: Iterable[ParsedCommit | str]) -> NextVersion:
    """Compute the next version after ``base`` for ``commits``.

    ``base`` must be ``MAJOR.MINOR.PATCH`` (an optional ``v`` prefix is allowed).
    Rules:

    - breaking change: major bump when ``major >= 1``; on ``0.x`` the minor
      version is bumped instead (``0.4.2`` -> ``0.5.0``);
    - ``feat``: minor bump when ``major >= 1``; on ``0.x`` a patch bump;
    - ``fix``: patch bump;
    - anything else, or a non-conventional commit: no bump.

    The largest bump wins; with no bumping commits the version is unchanged and
    ``bump`` is ``"none"``.  Lower bumps reset the parts below them.

    Raises :class:`TypeError` / :class:`ValueError` for malformed input.
    """
    major, minor, patch = _parse_base(base)
    parsed = _coerce_commits(commits)

    level = 0  # 0 none, 1 patch, 2 minor, 3 major
    for commit in parsed:
        if not commit.conventional:
            continue
        if commit.breaking:
            wanted = 3 if major >= 1 else 2
        elif commit.type == "feat":
            wanted = 2 if major >= 1 else 1
        elif commit.type == "fix":
            wanted = 1
        else:
            wanted = 0
        level = max(level, wanted)

    base_text = f"{major}.{minor}.{patch}"
    if level == 3:
        return NextVersion(base_text, f"{major + 1}.0.0", "major")
    if level == 2:
        return NextVersion(base_text, f"{major}.{minor + 1}.0", "minor")
    if level == 1:
        return NextVersion(base_text, f"{major}.{minor}.{patch + 1}", "patch")
    return NextVersion(base_text, base_text, "none")


def render_release_notes(
    version: str, commits: Iterable[ParsedCommit | str]
) -> str:
    """Render Markdown release notes for ``version`` from ``commits``.

    Sections appear in the order Breaking changes, Features, Fixes, Other
    changes; empty sections are omitted and commits keep their input order
    within a section.  A breaking commit is listed only under Breaking changes.
    Non-conventional commits go under Other changes using their first line.
    Commits of other conventional types (``docs``, ``chore``...) are listed
    under Other changes too.  Raises :class:`ValueError` for an empty version.
    """
    if not isinstance(version, str):
        raise TypeError("version must be a str")
    if not version.strip():
        raise ValueError("version must not be empty")
    parsed = _coerce_commits(commits)

    groups: dict[str, list[str]] = {key: [] for key, _ in _SECTIONS}
    for commit in parsed:
        line = _bullet(commit)
        if commit.conventional and commit.breaking:
            groups["breaking"].append(line)
        elif commit.conventional and commit.type == "feat":
            groups["feat"].append(line)
        elif commit.conventional and commit.type == "fix":
            groups["fix"].append(line)
        else:
            groups["other"].append(line)

    out = [f"## {version.strip()}", ""]
    if not any(groups.values()):
        out.append("No notable changes.")
        return "\n".join(out) + "\n"
    for key, title in _SECTIONS:
        if not groups[key]:
            continue
        out.append(f"### {title}")
        out.append("")
        out.extend(groups[key])
        out.append("")
    return "\n".join(out).rstrip("\n") + "\n"


def _bullet(commit: ParsedCommit) -> str:
    if not commit.conventional:
        return f"- {commit.subject}"
    prefix = f"**{commit.scope}:** " if commit.scope else ""
    text = f"- {prefix}{commit.subject}"
    if commit.breaking and commit.breaking_description:
        text += f" ({commit.breaking_description})"
    return text


def build_release(
    base: str, commits: Sequence[ParsedCommit | str], version: str | None = None
) -> dict[str, Any]:
    """Build the next release for ``base`` and ``commits``.

    Returns a dict with ``previous``, ``version``, ``bump`` and ``notes``
    (the Markdown from :func:`render_release_notes`).  The notes are headed by
    ``version`` when given, otherwise by the computed next version.
    """
    result = next_version(base, commits)
    heading = version if version is not None else result.version
    notes = render_release_notes(heading, commits)
    return {
        "previous": result.previous,
        "version": result.version,
        "bump": result.bump,
        "notes": notes,
    }
