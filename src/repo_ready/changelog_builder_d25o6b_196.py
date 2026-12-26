"""Conventional Commits parser and deterministic SemVer changelog builder.

``parse_commit`` turns one commit message into a :class:`ParsedCommit`
(type, optional scope, breaking flag, subject, body and footers).  Messages
that do not follow the Conventional Commits shape are returned with
``conventional=False`` instead of raising, so callers can still list them.

``next_version`` computes the next SemVer version from a base version and a
list of commit messages.  Rules:

- a breaking change bumps the major version; for ``0.x`` versions (pre-1.0)
  a breaking change bumps the minor version instead;
- a ``feat`` bumps the minor version (for ``0.x`` versions it bumps the
  patch version instead, since pre-1.0 minor bumps are reserved for breaking
  changes);
- a ``fix`` or ``perf`` bumps the patch version;
- anything else (including non-conventional commits) does not bump.

``render_release_notes`` renders deterministic grouped Markdown: breaking
changes first, then features, fixes and other changes.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Iterable, Sequence

__all__ = [
    "ParsedCommit",
    "parse_commit",
    "parse_commits",
    "next_version",
    "render_release_notes",
]

_HEADER_RE = re.compile(
    r"^(?P<type>[A-Za-z][A-Za-z0-9_-]*)"
    r"(?:\((?P<scope>[^()\r\n]*)\))?"
    r"(?P<breaking>!)?"
    r": (?P<subject>.*)$"
)
_FOOTER_RE = re.compile(
    r"^(?P<token>BREAKING[ -]CHANGE|[A-Za-z][A-Za-z0-9_-]*)"
    r"(?: #|: )(?P<value>.*)$"
)
_SEMVER_RE = re.compile(
    r"^(?P<major>0|[1-9]\d*)\.(?P<minor>0|[1-9]\d*)\.(?P<patch>0|[1-9]\d*)$"
)


@dataclass(frozen=True)
class ParsedCommit:
    """One parsed commit message.

    ``type`` and ``scope`` are lower-cased type / raw scope (``None`` when
    absent).  ``breaking`` is true when the header has ``!`` or a
    ``BREAKING CHANGE`` / ``BREAKING-CHANGE`` footer.  ``footers`` is a tuple
    of ``(token, value)`` pairs.  Non-conventional messages have
    ``conventional=False`` and ``type``/``scope``/``subject`` set to ``None``
    except ``subject``, which holds the raw first line.
    """

    raw: str
    conventional: bool
    type: str | None
    scope: str | None
    subject: str | None
    body: str
    footers: tuple[tuple[str, str], ...] = field(default_factory=tuple)
    breaking: bool = False


def parse_commit(message: str) -> ParsedCommit:
    """Parse one commit ``message``.

    Raises :class:`TypeError` for non-string input and :class:`ValueError`
    for an empty or whitespace-only message.
    """
    if not isinstance(message, str):
        raise TypeError("message must be a str")
    if not message.strip():
        raise ValueError("commit message must not be empty")

    lines = message.replace("\r\n", "\n").split("\n")
    header = lines[0].rstrip()
    rest = lines[1:]
    # Drop a single blank separator line between header and body/footers.
    body_lines = rest[1:] if rest and rest[0].strip() == "" else rest

    match = _HEADER_RE.match(header)
    if match is None or not match.group("subject").strip():
        return ParsedCommit(
            raw=message,
            conventional=False,
            type=None,
            scope=None,
            subject=header,
            body="\n".join(body_lines).strip(),
        )

    commit_type = match.group("type").lower()
    scope = match.group("scope")
    if scope is not None and not scope.strip():
        scope = None
    subject = match.group("subject").strip()
    breaking = match.group("breaking") is not None

    footers: list[tuple[str, str]] = []
    body_text: list[str] = []
    current: list[str] | None = None
    footer_started = False
    for line in body_lines:
        footer = _FOOTER_RE.match(line)
        if footer is not None:
            token = footer.group("token")
            if token.replace(" ", "-").upper() == "BREAKING-CHANGE":
                token = "BREAKING CHANGE"
                breaking = True
            footers.append((token, footer.group("value").strip()))
            current = [footer.group("value").strip()]
            footer_started = True
            continue
        if footer_started and current is not None and line.strip():
            # Continuation lines of a multi-line footer value.
            footers[-1] = (footers[-1][0], f"{footers[-1][1]}\n{line.strip()}")
            continue
        if not footer_started:
            body_text.append(line)

    body = "\n".join(body_text).strip()
    return ParsedCommit(
        raw=message,
        conventional=True,
        type=commit_type,
        scope=scope,
        subject=subject,
        body=body,
        footers=tuple(footers),
        breaking=breaking,
    )


def parse_commits(messages: Iterable[str]) -> list[ParsedCommit]:
    """Parse every message in ``messages`` in order.

    Raises :class:`TypeError` if ``messages`` is a plain string or contains a
    non-string item, and :class:`ValueError` for an empty message.
    """
    if isinstance(messages, str):
        raise TypeError("messages must be an iterable of str, not str")
    return [parse_commit(message) for message in messages]


def _parse_semver(version: str) -> tuple[int, int, int]:
    if not isinstance(version, str):
        raise TypeError("version must be a str")
    match = _SEMVER_RE.match(version)
    if match is None:
        raise ValueError(f"invalid base version (expected MAJOR.MINOR.PATCH): {version!r}")
    return (int(match.group("major")), int(match.group("minor")), int(match.group("patch")))


def next_version(base_version: str, messages: Sequence[str]) -> str:
    """Return the next SemVer version after ``base_version``.

    ``messages`` are raw commit messages.  The highest bump wins:
    breaking -> major (minor while ``major == 0``), ``feat`` -> minor
    (patch while ``major == 0``), ``fix``/``perf`` -> patch, otherwise the
    base version is returned unchanged.

    Raises :class:`TypeError` for a non-str base or non-str commit and
    :class:`ValueError` for a malformed base version or an empty commit.
    """
    major, minor, patch = _parse_semver(base_version)
    commits = parse_commits(messages)
    breaking = any(c.breaking for c in commits)
    features = any(c.conventional and c.type == "feat" for c in commits)
    fixes = any(c.conventional and c.type in ("fix", "perf") for c in commits)

    if breaking:
        if major == 0:
            return f"0.{minor + 1}.0"
        return f"{major + 1}.0.0"
    if features:
        if major == 0:
            return f"0.{minor}.{patch + 1}"
        return f"{major}.{minor + 1}.0"
    if fixes:
        return f"{major}.{minor}.{patch + 1}"
    return f"{major}.{minor}.{patch}"


_SECTION_ORDER: tuple[tuple[str, str], ...] = (
    ("breaking", "Breaking Changes"),
    ("feat", "Features"),
    ("fix", "Fixes"),
    ("other", "Other Changes"),
)


def render_release_notes(version: str, messages: Sequence[str]) -> str:
    """Render deterministic Markdown release notes for ``version``.

    Each commit appears once per applicable group: a breaking commit is listed
    under "Breaking Changes" (and not repeated in its type group); ``feat`` go
    under "Features", ``fix``/``perf`` under "Fixes", and everything else
    (including non-conventional commits) under "Other Changes".  Empty groups
    are omitted.  Entries keep input order within each group.

    Raises :class:`TypeError` / :class:`ValueError` on malformed input, as
    :func:`parse_commit` does.
    """
    if not isinstance(version, str):
        raise TypeError("version must be a str")
    if not version.strip():
        raise ValueError("version must not be empty")
    commits = parse_commits(messages)

    groups: dict[str, list[str]] = {key: [] for key, _ in _SECTION_ORDER}
    for commit in commits:
        line = _format_entry(commit)
        if commit.breaking:
            groups["breaking"].append(line)
        elif commit.conventional and commit.type == "feat":
            groups["feat"].append(line)
        elif commit.conventional and commit.type in ("fix", "perf"):
            groups["fix"].append(line)
        else:
            groups["other"].append(line)

    out = [f"## [{version.strip()}]", ""]
    for key, title in _SECTION_ORDER:
        if not groups[key]:
            continue
        out.append(f"### {title}")
        out.append("")
        out.extend(f"- {entry}" for entry in groups[key])
        out.append("")
    return "\n".join(out).rstrip("\n") + "\n"


def _format_entry(commit: ParsedCommit) -> str:
    if not commit.conventional:
        return commit.subject or ""
    prefix = f"**{commit.scope}:** " if commit.scope else ""
    return f"{prefix}{commit.subject}"
