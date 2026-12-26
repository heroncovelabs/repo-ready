"""Conventional Commits parser and deterministic SemVer changelog builder.

``parse_commit`` splits one Conventional Commit message into its parts:

- ``type`` (lower-cased) and optional ``scope`` from ``type(scope): subject``;
- the ``!`` breaking marker, e.g. ``feat(api)!: drop v1``;
- ``BREAKING CHANGE`` (or ``BREAKING-CHANGE``) footers, which mark a breaking
  change and carry its note;
- the ``subject`` text, plus the free-form ``body`` and the other footers.

A message whose first line does not match the Conventional Commits header is
kept as a non-conventional commit: ``conventional`` is ``False``, ``type`` and
``scope`` are ``None`` and the whole first line is its ``subject``.  Such
commits are never breaking and carry no footers.

``next_version`` applies SemVer rules to a base ``MAJOR.MINOR.PATCH`` version:

- a breaking change bumps MAJOR (``1.2.3`` -> ``2.0.0``);
- a ``feat`` bumps MINOR (``1.2.3`` -> ``1.3.0``);
- a ``fix`` bumps PATCH (``1.2.3`` -> ``1.2.4``);
- other commits do not change the version.

Pre-1.0 (``0.x``) versions follow the 0.x convention: a breaking change bumps
MINOR and resets PATCH (``0.2.3`` -> ``0.3.0``), a ``feat`` or ``fix`` bumps
PATCH (``0.2.3`` -> ``0.2.4``).  The highest-impact commit wins.

``render_release_notes`` renders Markdown release notes with the sections
``Breaking Changes``, ``Features``, ``Bug Fixes`` and ``Other Changes``, in
that order.  Entries keep the order of the input commits, so the output is
deterministic for a given input.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass

__all__ = [
    "ParsedCommit",
    "parse_commit",
    "parse_commits",
    "parse_version",
    "bump_level",
    "next_version",
    "render_release_notes",
]

_HEADER_RE = re.compile(
    r"^(?P<type>[A-Za-z][A-Za-z0-9-]*)"
    r"(?:\((?P<scope>[^()\r\n]+)\))?"
    r"(?P<bang>!)?"
    r": (?P<subject>\S.*)$"
)
_FOOTER_RE = re.compile(
    r"^(?P<token>BREAKING[ -]CHANGE|[A-Za-z][A-Za-z0-9-]*): (?P<value>.*)$"
)
_BREAKING_TOKENS = ("BREAKING CHANGE", "BREAKING-CHANGE")
_VERSION_RE = re.compile(
    r"^(?P<major>0|[1-9]\d*)\.(?P<minor>0|[1-9]\d*)\.(?P<patch>0|[1-9]\d*)$"
)

_SECTIONS = (
    ("breaking", "Breaking Changes"),
    ("feat", "Features"),
    ("fix", "Bug Fixes"),
    ("other", "Other Changes"),
)


@dataclass(frozen=True)
class ParsedCommit:
    """One parsed commit message.

    ``raw`` is the original message.  ``conventional`` tells whether the
    header matched Conventional Commits.  ``type`` and ``scope`` are ``None``
    for non-conventional commits and ``scope`` is ``None`` when absent.
    ``breaking_notes`` holds the text of each ``BREAKING CHANGE`` footer.
    ``footers`` is a tuple of ``(token, value)`` pairs for every footer
    (breaking footers included), in message order.
    """

    raw: str
    conventional: bool
    type: str | None
    scope: str | None
    subject: str
    body: str
    breaking: bool
    breaking_notes: tuple[str, ...]
    footers: tuple[tuple[str, str], ...]


def parse_commit(message: str) -> ParsedCommit:
    """Parse one commit ``message`` into a :class:`ParsedCommit`.

    Raises :class:`TypeError` if ``message`` is not a string and
    :class:`ValueError` if it is empty or contains only whitespace.
    """
    if not isinstance(message, str):
        raise TypeError("commit message must be a str")
    text = message.replace("\r\n", "\n").strip()
    if not text:
        raise ValueError("commit message must not be empty")

    lines = text.split("\n")
    header = lines[0].strip()
    match = _HEADER_RE.match(header)
    if match is None:
        return ParsedCommit(
            raw=message,
            conventional=False,
            type=None,
            scope=None,
            subject=header,
            body="",
            breaking=False,
            breaking_notes=(),
            footers=(),
        )

    body_text, footers = _split_body_and_footers(lines[1:])
    notes = tuple(value for token, value in footers if token in _BREAKING_TOKENS)
    scope = match.group("scope")
    return ParsedCommit(
        raw=message,
        conventional=True,
        type=match.group("type").lower(),
        scope=scope.strip() if scope is not None else None,
        subject=match.group("subject").strip(),
        body=body_text,
        breaking=match.group("bang") is not None or bool(notes),
        breaking_notes=notes,
        footers=tuple(footers),
    )


def _split_body_and_footers(
    lines: list[str],
) -> tuple[str, list[tuple[str, str]]]:
    """Split the lines after the header into a body and a footer list.

    Paragraphs (separated by blank lines) are footers once a paragraph starts
    with a ``Token: value`` line; that paragraph and every later one are
    footer paragraphs.  Continuation lines join the value of the last footer.
    """
    paragraphs: list[list[str]] = []
    current: list[str] = []
    for line in lines:
        if line.strip():
            current.append(line.rstrip())
        elif current:
            paragraphs.append(current)
            current = []
    if current:
        paragraphs.append(current)

    body_parts: list[str] = []
    footers: list[tuple[str, str]] = []
    in_footers = False
    for paragraph in paragraphs:
        if not in_footers and _FOOTER_RE.match(paragraph[0]):
            in_footers = True
        if not in_footers:
            body_parts.append("\n".join(paragraph))
            continue
        for line in paragraph:
            footer = _FOOTER_RE.match(line)
            if footer is not None:
                token = footer.group("token")
                if token.upper() in ("BREAKING CHANGE", "BREAKING-CHANGE"):
                    token = "BREAKING CHANGE"
                footers.append((token, footer.group("value").strip()))
            elif footers:
                token, value = footers[-1]
                footers[-1] = (token, f"{value}\n{line.strip()}")
            else:
                body_parts.append(line)
    return "\n\n".join(body_parts), footers


def parse_commits(messages: Iterable[str]) -> list[ParsedCommit]:
    """Parse every message in ``messages``, keeping their order.

    Raises :class:`TypeError` if ``messages`` is not an iterable of strings
    and :class:`ValueError` for an empty message (see :func:`parse_commit`).
    """
    if isinstance(messages, str) or not isinstance(messages, Iterable):
        raise TypeError("messages must be an iterable of str")
    return [parse_commit(message) for message in messages]


def parse_version(version: str) -> tuple[int, int, int]:
    """Return ``(major, minor, patch)`` for a plain ``MAJOR.MINOR.PATCH`` string.

    Raises :class:`TypeError` for non-strings and :class:`ValueError` for
    anything else that is not a plain version (no ``v`` prefix, no
    pre-release or build metadata, no leading zeros).
    """
    if not isinstance(version, str):
        raise TypeError("version must be a str")
    match = _VERSION_RE.match(version)
    if match is None:
        raise ValueError(f"invalid semantic version: {version!r}")
    return (int(match.group("major")), int(match.group("minor")), int(match.group("patch")))


def bump_level(commits: Iterable[ParsedCommit]) -> str:
    """Return the highest SemVer impact among ``commits``.

    The result is ``"major"`` for a breaking change, ``"minor"`` for a
    ``feat``, ``"patch"`` for a ``fix`` and ``"none"`` otherwise (including
    when there are no commits or only non-conventional ones).

    Raises :class:`TypeError` if an item is not a :class:`ParsedCommit`.
    """
    level = "none"
    rank = {"none": 0, "patch": 1, "minor": 2, "major": 3}
    for commit in commits:
        if not isinstance(commit, ParsedCommit):
            raise TypeError("commits must be ParsedCommit instances")
        if not commit.conventional:
            continue
        if commit.breaking:
            current = "major"
        elif commit.type == "feat":
            current = "minor"
        elif commit.type == "fix":
            current = "patch"
        else:
            current = "none"
        if rank[current] > rank[level]:
            level = current
    return level


def next_version(base_version: str, commits: Iterable[ParsedCommit]) -> str:
    """Return the next SemVer version after ``base_version`` for ``commits``.

    For ``1.x`` and later: breaking -> next major (patch and minor reset),
    ``feat`` -> next minor (patch reset), ``fix`` -> next patch.

    For ``0.x`` (pre-1.0): breaking -> next minor (patch reset); ``feat`` and
    ``fix`` -> next patch.

    If nothing bumps the version, ``base_version`` is returned unchanged.

    Raises :class:`TypeError` / :class:`ValueError` for a malformed base
    version (see :func:`parse_version`) and for non-:class:`ParsedCommit`
    items.
    """
    major, minor, patch = parse_version(base_version)
    level = bump_level(list(commits))
    if level == "none":
        return base_version
    if major == 0:
        if level == "major":
            return f"0.{minor + 1}.0"
        return f"0.{minor}.{patch + 1}"
    if level == "major":
        return f"{major + 1}.0.0"
    if level == "minor":
        return f"{major}.{minor + 1}.0"
    return f"{major}.{minor}.{patch + 1}"


def _entry_text(commit: ParsedCommit) -> str:
    prefix = f"**{commit.scope}:** " if commit.scope else ""
    return f"- {prefix}{commit.subject}"


def render_release_notes(version: str, commits: Iterable[ParsedCommit]) -> str:
    """Render Markdown release notes for ``version`` from ``commits``.

    The heading is ``## [version]``.  Sections appear in this order, each only
    when it has entries: ``### Breaking Changes``, ``### Features``,
    ``### Bug Fixes``, ``### Other Changes``.  A breaking commit is listed
    only under Breaking Changes.  Other Changes holds non-conventional commits
    and conventional types other than ``feat``/``fix``.  Entries keep input
    order.  With no commits the body is ``_No notable changes._``.

    Raises :class:`TypeError` / :class:`ValueError` for a malformed version
    (see :func:`parse_version`) and for non-:class:`ParsedCommit` items.
    """
    parse_version(version)
    buckets: dict[str, list[str]] = {key: [] for key, _ in _SECTIONS}
    for commit in commits:
        if not isinstance(commit, ParsedCommit):
            raise TypeError("commits must be ParsedCommit instances")
        if commit.conventional and commit.breaking:
            key = "breaking"
        elif commit.conventional and commit.type == "feat":
            key = "feat"
        elif commit.conventional and commit.type == "fix":
            key = "fix"
        else:
            key = "other"
        buckets[key].append(_entry_text(commit))

    lines = [f"## [{version}]", ""]
    if not any(buckets.values()):
        lines.append("_No notable changes._")
        return "\n".join(lines) + "\n"
    for key, title in _SECTIONS:
        if not buckets[key]:
            continue
        lines.append(f"### {title}")
        lines.append("")
        lines.extend(buckets[key])
        lines.append("")
    return "\n".join(lines).rstrip("\n") + "\n"
