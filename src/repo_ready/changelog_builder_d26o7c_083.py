"""Conventional Commits parsing and deterministic SemVer release notes.

``parse_commit`` splits one commit message into its Conventional Commits parts
(type, optional scope, ``!`` breaking marker, ``BREAKING CHANGE`` footer and
subject).  Messages that do not follow the convention are returned with
``conventional=False`` rather than rejected.

``next_version`` computes the next semantic version from a base
``MAJOR.MINOR.PATCH`` version and a list of commit messages:

- a breaking change bumps MAJOR when the base is ``>= 1.0.0``; while the base
  is ``0.x`` a breaking change bumps MINOR instead (pre-1.0 rule);
- a ``feat`` commit bumps MINOR (also while ``0.x``);
- a ``fix`` commit bumps PATCH;
- anything else (other types, non-conventional messages) does not bump.

When no commit requires a bump the base version is returned unchanged.

``render_release_notes`` renders deterministic Markdown for a release, with
groups in the fixed order Breaking Changes, Features, Fixes, Other Changes.
Within a group entries keep the order of the input commits.  Empty groups are
omitted.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass

__all__ = ["ParsedCommit", "parse_commit", "next_version", "render_release_notes"]

_HEADER_RE = re.compile(
    r"^(?P<type>[A-Za-z][A-Za-z0-9-]*)"
    r"(?:\((?P<scope>\S[^()]*)\))?"
    r"(?P<breaking>!)?"
    r": (?P<subject>\S.*)$"
)
_FOOTER_RE = re.compile(r"^BREAKING[ -]CHANGE: ?(?P<text>.*)$")
_VERSION_RE = re.compile(r"^(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)$")


@dataclass(frozen=True)
class ParsedCommit:
    """The parts of one commit message.

    ``type`` and ``scope`` are ``None`` for non-conventional messages, where
    ``subject`` is the whole first line.  ``breaking_description`` is the text
    of the first ``BREAKING CHANGE:`` footer, or ``None`` when there is none.
    """

    conventional: bool
    type: str | None
    scope: str | None
    subject: str
    breaking: bool
    breaking_description: str | None
    body: str


def parse_commit(message: str) -> ParsedCommit:
    """Parse one commit ``message`` into a :class:`ParsedCommit`.

    Raises :class:`TypeError` if ``message`` is not a string and
    :class:`ValueError` if it is empty or whitespace only.
    """
    if not isinstance(message, str):
        raise TypeError("commit message must be a str")
    lines = [line.rstrip() for line in message.splitlines()]
    while lines and not lines[0]:
        lines.pop(0)
    if not lines:
        raise ValueError("commit message must not be empty")

    header, rest = lines[0], lines[1:]
    body = "\n".join(rest).strip()

    match = _HEADER_RE.match(header)
    if match is None:
        return ParsedCommit(
            conventional=False,
            type=None,
            scope=None,
            subject=header.strip(),
            breaking=False,
            breaking_description=None,
            body=body,
        )

    footer_texts: list[str] = []
    for line in rest:
        footer = _FOOTER_RE.match(line)
        if footer is not None:
            footer_texts.append(footer.group("text").strip())

    scope = match.group("scope")
    return ParsedCommit(
        conventional=True,
        type=match.group("type").lower(),
        scope=scope.strip() if scope is not None else None,
        subject=match.group("subject").strip(),
        breaking=match.group("breaking") is not None or bool(footer_texts),
        breaking_description=footer_texts[0] if footer_texts else None,
        body=body,
    )


def _parse_base(base: str) -> tuple[int, int, int]:
    if not isinstance(base, str):
        raise TypeError("base version must be a str")
    match = _VERSION_RE.match(base)
    if match is None:
        raise ValueError(
            f"base version must be MAJOR.MINOR.PATCH without prefix, got {base!r}"
        )
    return int(match.group(1)), int(match.group(2)), int(match.group(3))


def _bump_level(commit: ParsedCommit) -> str | None:
    if not commit.conventional:
        return None
    if commit.breaking:
        return "major"
    if commit.type == "feat":
        return "minor"
    if commit.type == "fix":
        return "patch"
    return None


_LEVEL_RANK = {None: 0, "patch": 1, "minor": 2, "major": 3}


def next_version(base: str, commit_messages: Iterable[str]) -> str:
    """Return the next ``MAJOR.MINOR.PATCH`` version after ``base``.

    ``base`` must be ``MAJOR.MINOR.PATCH`` (no prefix, no pre-release).
    ``commit_messages`` is an iterable of commit message strings; every
    message is parsed, so a malformed (empty) message raises
    :class:`ValueError`.  Returns ``base`` unchanged when no commit calls for
    a bump.

    Raises :class:`TypeError` for a non-string ``base`` or a ``commit_messages``
    that is a plain string or contains non-strings, and :class:`ValueError`
    for a malformed ``base``.
    """
    major, minor, patch = _parse_base(base)
    if isinstance(commit_messages, str):
        raise TypeError("commit_messages must be an iterable of str, not str")

    level: str | None = None
    for message in commit_messages:
        commit_level = _bump_level(parse_commit(message))
        if _LEVEL_RANK[commit_level] > _LEVEL_RANK[level]:
            level = commit_level

    if level is None:
        return base
    if level == "major":
        if major == 0:
            return f"0.{minor + 1}.0"
        return f"{major + 1}.0.0"
    if level == "minor":
        return f"{major}.{minor + 1}.0"
    return f"{major}.{minor}.{patch + 1}"


def _entry(commit: ParsedCommit) -> str:
    if commit.scope:
        return f"**{commit.scope}**: {commit.subject}"
    return commit.subject


def render_release_notes(version: str, commit_messages: Iterable[str]) -> str:
    """Render Markdown release notes for ``version`` from ``commit_messages``.

    ``version`` must be ``MAJOR.MINOR.PATCH``.  The output starts with a
    ``## [version]`` heading, then one ``###`` group per non-empty category in
    the order Breaking Changes, Features, Fixes, Other Changes.  A release with
    no commits renders ``_No changes._`` instead.  The result ends with a
    newline.

    Raises :class:`TypeError` / :class:`ValueError` on bad input as
    :func:`next_version` does.
    """
    _parse_base(version)
    if isinstance(commit_messages, str):
        raise TypeError("commit_messages must be an iterable of str, not str")

    groups: dict[str, list[str]] = {
        "Breaking Changes": [],
        "Features": [],
        "Fixes": [],
        "Other Changes": [],
    }
    for message in commit_messages:
        commit = parse_commit(message)
        if commit.conventional and commit.breaking:
            title = "Breaking Changes"
        elif commit.conventional and commit.type == "feat":
            title = "Features"
        elif commit.conventional and commit.type == "fix":
            title = "Fixes"
        else:
            title = "Other Changes"
        groups[title].append(_entry(commit))

    lines = [f"## [{version}]"]
    populated = False
    for title, entries in groups.items():
        if not entries:
            continue
        populated = True
        lines.extend(["", f"### {title}", ""])
        lines.extend(f"- {entry}" for entry in entries)
    if not populated:
        lines.extend(["", "_No changes._"])
    return "\n".join(lines) + "\n"
