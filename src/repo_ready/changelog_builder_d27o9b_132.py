"""Conventional Commits parser and deterministic SemVer changelog builder.

``parse_commit`` splits a commit message into the parts defined by the
`Conventional Commits <https://www.conventionalcommits.org/>`_ spec: type,
optional scope, ``!`` breaking marker, subject and a ``BREAKING CHANGE``
(or ``BREAKING-CHANGE``) footer.  Messages whose header does not follow the
``type(scope)!: subject`` shape are kept as non-conventional commits.

``next_version`` derives the next semantic version from a base version and
a list of commit messages:

- ``>= 1.0.0``: breaking changes bump major, ``feat`` bumps minor and
  ``fix`` bumps patch;
- ``0.y.z`` (initial development): breaking changes bump minor and ``feat``
  or ``fix`` bump patch, so nothing ever reaches ``1.0.0`` implicitly.

Any other commits do not trigger a release and leave the version unchanged.

``render_release_notes`` produces Markdown with the sections *Breaking
Changes*, *Features*, *Bug Fixes* and *Other Changes*, in that order.
Empty sections are omitted and entries are sorted by scope and subject, so
the output depends only on the set of commits, not their order.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass

__all__ = [
    "ParsedCommit",
    "bump_level",
    "next_version",
    "parse_commit",
    "render_release_notes",
]

_HEADER_RE = re.compile(
    r"^(?P<type>[A-Za-z][A-Za-z0-9-]*)"
    r"(?:\((?P<scope>[^()\s][^()]*)\))?"
    r"(?P<bang>!)?: (?P<subject>\S.*)$"
)
_BREAKING_FOOTER_RE = re.compile(r"^BREAKING[ -]CHANGE: ?(?P<note>.*)$")
_FOOTER_TOKEN_RE = re.compile(r"^(?:BREAKING[ -]CHANGE|[A-Za-z][\w-]*)(?:: | #)")
_VERSION_RE = re.compile(r"^(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)$")

MAJOR = "major"
MINOR = "minor"
PATCH = "patch"

_SECTIONS = ("Breaking Changes", "Features", "Bug Fixes", "Other Changes")


@dataclass(frozen=True)
class ParsedCommit:
    """One parsed commit message.

    ``type`` and ``scope`` are ``None`` for non-conventional commits, whose
    ``subject`` is the first line of the message.  ``breaking_note`` holds
    the text of a ``BREAKING CHANGE`` footer when one is present.
    """

    subject: str
    type: str | None = None
    scope: str | None = None
    breaking: bool = False
    breaking_note: str | None = None

    @property
    def conventional(self) -> bool:
        return self.type is not None


def parse_commit(message: str) -> ParsedCommit:
    """Parse a commit message into a :class:`ParsedCommit`.

    Raises :class:`ValueError` for an empty or whitespace-only message.
    """
    lines = message.replace("\r\n", "\n").strip().split("\n")
    header = lines[0].strip()
    if not header:
        raise ValueError("commit message is empty")

    match = _HEADER_RE.match(header)
    if match is None:
        return ParsedCommit(subject=header)

    note = _breaking_note(lines[1:])
    scope = match.group("scope")
    return ParsedCommit(
        subject=match.group("subject").strip(),
        type=match.group("type").lower(),
        scope=scope.strip() if scope else None,
        breaking=bool(match.group("bang")) or note is not None,
        breaking_note=note,
    )


def _breaking_note(body: list[str]) -> str | None:
    """Return the ``BREAKING CHANGE`` footer text, joining continuation lines."""
    for index, line in enumerate(body):
        match = _BREAKING_FOOTER_RE.match(line)
        if match is None:
            continue
        parts = [match.group("note").strip()]
        for continuation in body[index + 1 :]:
            if not continuation.strip() or _FOOTER_TOKEN_RE.match(continuation):
                break
            parts.append(continuation.strip())
        return " ".join(part for part in parts if part)
    return None


def bump_level(commits: Iterable[ParsedCommit]) -> str | None:
    """Return the SemVer bump (``major``/``minor``/``patch``) the commits need."""
    level = None
    for commit in commits:
        if commit.breaking:
            return MAJOR
        if commit.type == "feat":
            level = MINOR
        elif commit.type == "fix" and level is None:
            level = PATCH
    return level


def next_version(base_version: str, messages: Iterable[str]) -> str:
    """Return the version following ``base_version`` for ``messages``.

    ``base_version`` must be a plain ``MAJOR.MINOR.PATCH`` version.  Pre-1.0
    versions follow the initial-development rules described in the module
    docstring.
    """
    match = _VERSION_RE.match(base_version)
    if match is None:
        raise ValueError(f"invalid base version: {base_version!r}")
    major, minor, patch = (int(part) for part in match.groups())

    level = bump_level(parse_commit(message) for message in messages)
    if major == 0 and level is not None:
        level = MINOR if level == MAJOR else PATCH

    if level == MAJOR:
        return f"{major + 1}.0.0"
    if level == MINOR:
        return f"{major}.{minor + 1}.0"
    if level == PATCH:
        return f"{major}.{minor}.{patch + 1}"
    return base_version


def render_release_notes(version: str, messages: Iterable[str]) -> str:
    """Render grouped Markdown release notes for ``version``.

    Each commit appears exactly once: breaking commits under *Breaking
    Changes*, otherwise under *Features* (``feat``), *Bug Fixes* (``fix``)
    or *Other Changes* (everything else, including non-conventional
    commits).
    """
    sections: dict[str, list[tuple[str, str, str]]] = {name: [] for name in _SECTIONS}
    for message in messages:
        commit = parse_commit(message)
        if commit.breaking:
            section, label = "Breaking Changes", commit.scope
        elif commit.type == "feat":
            section, label = "Features", commit.scope
        elif commit.type == "fix":
            section, label = "Bug Fixes", commit.scope
        else:
            section, label = "Other Changes", _type_label(commit)
        sections[section].append((label or "", commit.subject, _entry(label, commit)))

    lines = [f"## {version}"]
    for name in _SECTIONS:
        entries = sorted(sections[name])
        if entries:
            lines += ["", f"### {name}", ""]
            lines += [text for _, _, text in entries]
    if len(lines) == 1:
        lines += ["", "_No changes._"]
    return "\n".join(lines) + "\n"


def _type_label(commit: ParsedCommit) -> str | None:
    if commit.type is None:
        return None
    return f"{commit.type}({commit.scope})" if commit.scope else commit.type


def _entry(label: str | None, commit: ParsedCommit) -> str:
    text = f"- **{label}:** {commit.subject}" if label else f"- {commit.subject}"
    if commit.breaking_note:
        text += f"\n  - {commit.breaking_note}"
    return text
