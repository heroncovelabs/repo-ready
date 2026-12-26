"""Conventional Commits parsing and deterministic SemVer release notes.

``parse_commit`` turns one commit message into a :class:`ConventionalCommit`:
the type, optional scope, ``!`` breaking marker, subject, body and any
``BREAKING CHANGE:`` / ``BREAKING-CHANGE:`` footer.  Messages whose header
does not follow the convention are kept (``conventional=False``) instead of
being rejected.

``next_version`` computes the next SemVer version from a base ``MAJOR.MINOR.PATCH``
version and a list of commit messages:

- a breaking change bumps MAJOR, except while the major version is ``0``
  (pre-1.0), where it bumps MINOR instead;
- a ``feat`` commit bumps MINOR;
- a ``fix`` commit bumps PATCH;
- anything else does not release, so the base version is returned unchanged.

``render_release_notes`` renders grouped Markdown in the fixed order breaking
changes, features, fixes, other changes.  Entries inside a group are sorted by
scope and subject so the output does not depend on the input order.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass

__all__ = [
    "ConventionalCommit",
    "next_version",
    "parse_commit",
    "parse_commits",
    "parse_version",
    "render_release_notes",
]

_HEADER_RE = re.compile(
    r"^(?P<type>[A-Za-z][A-Za-z0-9-]*)"
    r"(?:\((?P<scope>[^()\r\n]+)\))?"
    r"(?P<bang>!)?: (?P<subject>\S.*)$"
)
_FOOTER_RE = re.compile(
    r"^(?P<token>BREAKING[ -]CHANGE|[A-Za-z][A-Za-z0-9-]*)"
    r"(?::[ \t]+| #)(?P<value>.*)$"
)
_VERSION_RE = re.compile(r"^(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)$")

# Group key, Markdown heading, in rendering order.
_SECTIONS: tuple[tuple[str, str], ...] = (
    ("breaking", "Breaking Changes"),
    ("feat", "Features"),
    ("fix", "Fixes"),
    ("other", "Other Changes"),
)


@dataclass(frozen=True)
class ConventionalCommit:
    """One parsed commit message.

    ``type`` and ``scope`` are ``None`` when the header is not conventional
    (``conventional`` is then ``False`` and ``subject`` is the first line).
    ``breaking_description`` is the value of a ``BREAKING CHANGE`` footer, or
    ``None``; ``breaking`` is also ``True`` for a ``!`` marker alone.
    """

    type: str | None
    scope: str | None
    subject: str
    body: str
    breaking: bool
    breaking_description: str | None
    conventional: bool
    raw: str


def parse_commit(message: str) -> ConventionalCommit:
    """Parse one commit ``message``.

    Raises :class:`TypeError` if ``message`` is not a string and
    :class:`ValueError` if it is empty or whitespace only.
    """
    if not isinstance(message, str):
        raise TypeError("commit message must be a str")
    if not message.strip():
        raise ValueError("commit message must not be empty")

    lines = message.replace("\r\n", "\n").split("\n")
    header = lines[0].strip()
    rest = lines[1:]
    match = _HEADER_RE.match(header)
    if match is None:
        body = "\n".join(rest).strip()
        return ConventionalCommit(
            type=None,
            scope=None,
            subject=header,
            body=body,
            breaking=False,
            breaking_description=None,
            conventional=False,
            raw=message,
        )

    breaking = match.group("bang") is not None
    breaking_description: str | None = None
    body_lines: list[str] = []
    in_footers = False
    previous_blank = True
    for line in rest:
        footer = _FOOTER_RE.match(line)
        if footer is not None and (in_footers or previous_blank):
            in_footers = True
            if footer.group("token").replace(" ", "-") == "BREAKING-CHANGE":
                breaking = True
                if breaking_description is None:
                    breaking_description = footer.group("value").strip()
        elif not in_footers:
            body_lines.append(line)
        previous_blank = line.strip() == ""

    return ConventionalCommit(
        type=match.group("type").lower(),
        scope=match.group("scope"),
        subject=match.group("subject").strip(),
        body="\n".join(body_lines).strip(),
        breaking=breaking,
        breaking_description=breaking_description,
        conventional=True,
        raw=message,
    )


def parse_commits(messages: Iterable[str]) -> list[ConventionalCommit]:
    """Parse every message in ``messages``, preserving order.

    Raises :class:`TypeError` if ``messages`` is a plain string or contains a
    non-string item, and :class:`ValueError` for an empty message.
    """
    if isinstance(messages, str):
        raise TypeError("messages must be an iterable of str, not a str")
    return [parse_commit(message) for message in messages]


def parse_version(version: str) -> tuple[int, int, int]:
    """Parse a strict ``MAJOR.MINOR.PATCH`` version string.

    Leading ``v``, pre-release and build suffixes are rejected.  Raises
    :class:`TypeError` for non-strings and :class:`ValueError` for anything
    that is not three dot-separated numbers without leading zeros.
    """
    if not isinstance(version, str):
        raise TypeError("version must be a str")
    match = _VERSION_RE.match(version)
    if match is None:
        raise ValueError(f"invalid semantic version {version!r} (expected MAJOR.MINOR.PATCH)")
    return int(match.group(1)), int(match.group(2)), int(match.group(3))


def next_version(base: str, messages: Iterable[str]) -> str:
    """Return the next ``MAJOR.MINOR.PATCH`` version for ``base``.

    ``messages`` are raw commit messages.  Rules, highest bump wins:

    - breaking change: MAJOR + 1 (MINOR + 1 while MAJOR is 0; PATCH resets);
    - ``feat``: MINOR + 1 (PATCH resets);
    - ``fix``: PATCH + 1;
    - otherwise the base version is returned unchanged.

    Raises :class:`TypeError`/:class:`ValueError` for a malformed ``base``
    or an empty message, as :func:`parse_version` and :func:`parse_commit` do.
    """
    major, minor, patch = parse_version(base)
    commits = parse_commits(messages)

    breaking = any(commit.breaking for commit in commits)
    features = any(commit.conventional and commit.type == "feat" for commit in commits)
    fixes = any(commit.conventional and commit.type == "fix" for commit in commits)

    if breaking:
        if major == 0:
            return f"0.{minor + 1}.0"
        return f"{major + 1}.0.0"
    if features:
        return f"{major}.{minor + 1}.0"
    if fixes:
        return f"{major}.{minor}.{patch + 1}"
    return f"{major}.{minor}.{patch}"


def render_release_notes(
    version: str, messages: Iterable[str], date: str | None = None
) -> str:
    """Render grouped Markdown release notes for ``version``.

    The heading is ``## [version]`` (with `` - date`` when ``date`` is given).
    Sections appear in the order Breaking Changes, Features, Fixes, Other
    Changes; empty sections are omitted.  Each entry is a bullet
    ``- **scope:** subject`` (scope part omitted when there is none).
    A commit with a breaking marker appears under Breaking Changes, using its
    ``BREAKING CHANGE`` description when present, otherwise its subject, and
    is not repeated in its type section.  Non-conventional commits go to
    Other Changes with their first line as the subject.

    Raises :class:`TypeError` for a non-string ``version``/``date`` and
    :class:`ValueError` for an empty or malformed ``version``.
    """
    parse_version(version)
    if date is not None:
        if not isinstance(date, str):
            raise TypeError("date must be a str or None")
        if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", date):
            raise ValueError(f"invalid date {date!r} (expected YYYY-MM-DD)")

    groups: dict[str, list[str]] = {key: [] for key, _ in _SECTIONS}
    for commit in parse_commits(messages):
        if commit.breaking:
            text = commit.breaking_description or commit.subject
            groups["breaking"].append(_entry(commit.scope, text))
        elif commit.conventional and commit.type == "feat":
            groups["feat"].append(_entry(commit.scope, commit.subject))
        elif commit.conventional and commit.type == "fix":
            groups["fix"].append(_entry(commit.scope, commit.subject))
        else:
            groups["other"].append(_entry(commit.scope, commit.subject))

    heading = f"## [{version}]"
    if date is not None:
        heading += f" - {date}"
    lines = [heading]
    for key, title in _SECTIONS:
        entries = sorted(set(groups[key]))
        if not entries:
            continue
        lines.append("")
        lines.append(f"### {title}")
        lines.append("")
        lines.extend(f"- {entry}" for entry in entries)
    return "\n".join(lines) + "\n"


def _entry(scope: str | None, text: str) -> str:
    if scope:
        return f"**{scope}:** {text}"
    return text
