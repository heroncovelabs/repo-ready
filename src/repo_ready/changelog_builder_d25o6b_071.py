"""Conventional Commits parser and deterministic SemVer changelog builder.

- :func:`parse_commit` parses one commit message into a
  :class:`ConventionalCommit` (type, optional scope, ``!`` breaking marker,
  ``BREAKING CHANGE`` footers and subject).  Messages that do not follow the
  convention are returned with ``conventional=False`` instead of raising.
- :func:`next_version` computes the next SemVer version from a base version
  and a list of commit messages.  Pre-1.0 (``0.x``) versions follow the
  usual 0.x rules: a breaking change bumps the minor version and a feature
  bumps the minor version too, while fixes bump the patch version.
  At 1.0.0 and above a breaking change bumps major, a feature bumps minor
  and a fix bumps patch.  Commits that match none of these leave the version
  unchanged.
- :func:`render_changelog` renders grouped Markdown release notes in the
  fixed order: breaking changes, features, fixes, other changes.  Within a
  group the input order is kept, so the output is deterministic.

Results are plain dataclasses/strings and every malformed input raises a
clear :class:`ValueError` or :class:`TypeError`.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

__all__ = [
    "ConventionalCommit",
    "parse_commit",
    "parse_version",
    "next_version",
    "render_changelog",
]

_HEADER_RE = re.compile(
    r"^(?P<type>[A-Za-z][A-Za-z0-9-]*)"
    r"(?:\((?P<scope>[^()\r\n]*)\))?"
    r"(?P<breaking>!)?"
    r": (?P<subject>.*)$"
)
_FOOTER_RE = re.compile(
    r"^(?P<token>BREAKING[ -]CHANGE|[A-Za-z][A-Za-z0-9-]*)(?:: | #)(?P<value>.*)$"
)
_BREAKING_FOOTER_RE = re.compile(r"^BREAKING[ -]CHANGE: ?(?P<value>.*)$")
_VERSION_RE = re.compile(
    r"^v?(?P<major>0|[1-9]\d*)\.(?P<minor>0|[1-9]\d*)\.(?P<patch>0|[1-9]\d*)$"
)

_SECTIONS: tuple[tuple[str, str], ...] = (
    ("breaking", "Breaking Changes"),
    ("feat", "Features"),
    ("fix", "Fixes"),
    ("other", "Other Changes"),
)


@dataclass(frozen=True)
class ConventionalCommit:
    """A parsed commit message.

    ``type`` and ``scope`` are ``None`` for non-conventional messages, where
    ``subject`` holds the first line of the message unchanged.  ``breaking``
    is true for a ``!`` marker or a ``BREAKING CHANGE`` footer.
    ``breaking_descriptions`` lists the text of each ``BREAKING CHANGE``
    footer in message order.
    """

    raw: str
    conventional: bool
    type: str | None
    scope: str | None
    subject: str
    body: str
    breaking: bool
    breaking_descriptions: tuple[str, ...] = field(default_factory=tuple)


def _check_message(message: object) -> str:
    if not isinstance(message, str):
        raise TypeError("commit message must be a str")
    if not message.strip():
        raise ValueError("commit message must not be empty")
    return message


def parse_commit(message: str) -> ConventionalCommit:
    """Parse one commit ``message`` following the Conventional Commits spec.

    Raises :class:`TypeError` for non-string input and :class:`ValueError`
    for an empty or whitespace-only message.
    """
    text = _check_message(message).replace("\r\n", "\n").strip("\n")
    lines = text.split("\n")
    header = lines[0].strip()
    rest = lines[1:]
    body = "\n".join(rest).strip()

    match = _HEADER_RE.match(header)
    if match is None or not match.group("subject").strip():
        return ConventionalCommit(
            raw=message,
            conventional=False,
            type=None,
            scope=None,
            subject=header,
            body=body,
            breaking=False,
        )

    descriptions: list[str] = []
    footer_lines = [line.rstrip() for line in rest]
    for index, line in enumerate(footer_lines):
        breaking_match = _BREAKING_FOOTER_RE.match(line)
        if breaking_match is not None:
            value = [breaking_match.group("value")]
            for continuation in footer_lines[index + 1 :]:
                if not continuation or _FOOTER_RE.match(continuation):
                    break
                value.append(continuation)
            descriptions.append("\n".join(value).strip())

    scope = match.group("scope")
    breaking = match.group("breaking") is not None or bool(descriptions)
    return ConventionalCommit(
        raw=message,
        conventional=True,
        type=match.group("type").lower(),
        scope=scope if scope is None else scope.strip(),
        subject=match.group("subject").strip(),
        body=body,
        breaking=breaking,
        breaking_descriptions=tuple(descriptions),
    )


def parse_version(version: str) -> tuple[int, int, int]:
    """Parse a ``MAJOR.MINOR.PATCH`` version (optional leading ``v``).

    Raises :class:`TypeError` for non-string input and :class:`ValueError`
    for anything else that is not a plain core SemVer version.
    """
    if not isinstance(version, str):
        raise TypeError("version must be a str")
    match = _VERSION_RE.match(version.strip())
    if match is None:
        raise ValueError(
            f"invalid semantic version {version!r} (expected MAJOR.MINOR.PATCH)"
        )
    return (int(match.group("major")), int(match.group("minor")), int(match.group("patch")))


def _bump_level(commit: ConventionalCommit) -> int:
    """Return 3 for major, 2 for minor, 1 for patch and 0 for no bump."""
    if not commit.conventional:
        return 0
    if commit.breaking:
        return 3
    if commit.type == "feat":
        return 2
    if commit.type == "fix":
        return 1
    return 0


def next_version(base_version: str, commits: list[str] | tuple[str, ...]) -> str:
    """Return the next version after ``base_version`` for ``commits``.

    ``commits`` is a sequence of raw commit messages.  The highest bump wins:

    - at ``1.0.0`` and above: breaking -> major, ``feat`` -> minor,
      ``fix`` -> patch;
    - pre-1.0 (``0.x.y``): breaking and ``feat`` -> minor (the patch resets
      to 0 only for a minor bump), ``fix`` -> patch, and a breaking change
      never jumps to ``1.0.0`` on its own.

    Non-conventional commits and other types (``docs``, ``chore``...) do not
    bump the version.  With no bumping commits the base version is returned
    normalized (without a leading ``v``).

    Raises :class:`TypeError` / :class:`ValueError` for a malformed base
    version, a non-sequence ``commits`` or an empty commit message.
    """
    major, minor, patch = parse_version(base_version)
    if isinstance(commits, (str, bytes)) or not isinstance(commits, (list, tuple)):
        raise TypeError("commits must be a list or tuple of str")
    level = 0
    for message in commits:
        level = max(level, _bump_level(parse_commit(message)))

    if level == 0:
        return f"{major}.{minor}.{patch}"
    if major == 0:
        if level >= 2:
            return f"0.{minor + 1}.0"
        return f"0.{minor}.{patch + 1}"
    if level == 3:
        return f"{major + 1}.0.0"
    if level == 2:
        return f"{major}.{minor + 1}.0"
    return f"{major}.{minor}.{patch + 1}"


def render_changelog(version: str, commits: list[str] | tuple[str, ...]) -> str:
    """Render Markdown release notes for ``version`` from raw ``commits``.

    The heading is ``## [version]`` (the version is validated with
    :func:`parse_version` and a leading ``v`` is dropped).  Sections appear
    in the fixed order Breaking Changes, Features, Fixes, Other Changes;
    empty sections are omitted.  A breaking commit is listed only under
    Breaking Changes, using its ``BREAKING CHANGE`` footer descriptions when
    present and its subject otherwise.  Non-conventional commits go to Other
    Changes.  Entries keep the input order within each section.  With no
    commits the body is ``_No changes._``.

    Raises :class:`TypeError` / :class:`ValueError` for malformed input.
    """
    major, minor, patch = parse_version(version)
    if isinstance(commits, (str, bytes)) or not isinstance(commits, (list, tuple)):
        raise TypeError("commits must be a list or tuple of str")
    groups: dict[str, list[str]] = {key: [] for key, _ in _SECTIONS}
    for message in commits:
        commit = parse_commit(message)
        if commit.breaking:
            if commit.breaking_descriptions:
                items = list(commit.breaking_descriptions)
            else:
                items = [commit.subject]
            for item in items:
                groups["breaking"].append(_entry(commit, item))
        elif commit.conventional and commit.type == "feat":
            groups["feat"].append(_entry(commit, commit.subject))
        elif commit.conventional and commit.type == "fix":
            groups["fix"].append(_entry(commit, commit.subject))
        else:
            groups["other"].append(_entry(commit, commit.subject))

    lines = [f"## [{major}.{minor}.{patch}]", ""]
    if not any(groups.values()):
        lines.append("_No changes._")
    for key, title in _SECTIONS:
        if not groups[key]:
            continue
        lines.append(f"### {title}")
        lines.append("")
        lines.extend(f"- {entry}" for entry in groups[key])
        lines.append("")
    return "\n".join(lines).rstrip("\n") + "\n"


def _entry(commit: ConventionalCommit, text: str) -> str:
    if commit.scope:
        return f"**{commit.scope}**: {text}"
    return text
