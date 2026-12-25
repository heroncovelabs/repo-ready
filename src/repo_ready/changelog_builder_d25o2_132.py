"""Conventional Commits parser and deterministic SemVer changelog builder.

``parse_commit`` turns one commit message into a :class:`ConventionalCommit`
(type, optional scope, breaking flag, subject, body and footers).  Messages
that do not follow the Conventional Commits shape are returned with
``conventional=False`` instead of raising, so callers can still list them.

``next_version`` computes the next SemVer version from a base version and a
list of commit messages.  Rules:

- any breaking change (``!`` after type/scope or a ``BREAKING CHANGE`` /
  ``BREAKING-CHANGE`` footer) bumps MAJOR, except while the base is ``0.x``
  where it bumps MINOR (pre-1.0 rules: ``0.x`` makes no stability promise);
- otherwise a ``feat`` commit bumps MINOR (also while the base is ``0.x``);
- otherwise a ``fix`` or ``perf`` commit bumps PATCH;
- other types and non-conventional commits do not bump the version.
- with no bumping commits the base version is returned unchanged.

``build_release_notes`` renders deterministic grouped Markdown with the
sections Breaking changes, Features, Fixes and Other changes, in that order.
Sections without entries are omitted.

Versions are plain ``MAJOR.MINOR.PATCH`` strings (an optional leading ``v`` is
accepted on input and dropped on output).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

__all__ = [
    "ConventionalCommit",
    "ReleaseSummary",
    "parse_commit",
    "parse_version",
    "next_version",
    "build_release_notes",
    "build_changelog",
]

_HEADER_RE = re.compile(
    r"^(?P<type>[A-Za-z][A-Za-z0-9_-]*)"
    r"(?:\((?P<scope>[^()\r\n]*)\))?"
    r"(?P<breaking>!)?"
    r": (?P<subject>.*)$"
)
_FOOTER_RE = re.compile(
    r"^(?P<token>BREAKING[ -]CHANGE|[A-Za-z][A-Za-z0-9_-]*)(?::[ \t]| #)(?P<value>.*)$"
)
_SEMVER_RE = re.compile(
    r"^v?(?P<major>0|[1-9]\d*)\.(?P<minor>0|[1-9]\d*)\.(?P<patch>0|[1-9]\d*)$"
)

_SECTION_ORDER = ("breaking", "feat", "fix", "other")
_SECTION_TITLES = {
    "breaking": "Breaking changes",
    "feat": "Features",
    "fix": "Fixes",
    "other": "Other changes",
}


@dataclass(frozen=True)
class ConventionalCommit:
    """A parsed commit message.

    ``type`` and ``subject`` are ``None`` (and ``conventional`` is ``False``)
    when the message does not follow the Conventional Commits shape.
    ``raw`` always holds the original message with surrounding whitespace
    stripped.
    """

    raw: str
    conventional: bool
    type: str | None = None
    scope: str | None = None
    breaking: bool = False
    subject: str | None = None
    body: str = ""
    footers: tuple[tuple[str, str], ...] = field(default_factory=tuple)

    @property
    def breaking_footer(self) -> bool:
        """True when a ``BREAKING CHANGE`` footer is present."""
        return any(token in ("BREAKING CHANGE", "BREAKING-CHANGE") for token, _ in self.footers)

    @property
    def is_breaking(self) -> bool:
        """True for ``!`` markers or ``BREAKING CHANGE`` footers."""
        return self.breaking or self.breaking_footer


@dataclass(frozen=True)
class ReleaseSummary:
    """Result of :func:`build_changelog`: the next version and its notes."""

    version: str
    bump: str
    markdown: str


def parse_version(version: str) -> tuple[int, int, int]:
    """Parse ``MAJOR.MINOR.PATCH`` (optional leading ``v``) into integers.

    Raises :class:`TypeError` for non-strings and :class:`ValueError` for
    anything that is not a plain, leading-zero-free SemVer core version.
    """
    if not isinstance(version, str):
        raise TypeError("version must be a str")
    match = _SEMVER_RE.match(version.strip())
    if match is None:
        raise ValueError(f"invalid semantic version: {version!r}")
    return (int(match.group("major")), int(match.group("minor")), int(match.group("patch")))


def parse_commit(message: str) -> ConventionalCommit:
    """Parse one commit ``message``.

    Raises :class:`TypeError` for non-strings and :class:`ValueError` for an
    empty or whitespace-only message.  A message that does not match the
    Conventional Commits header is returned with ``conventional=False``.
    """
    if not isinstance(message, str):
        raise TypeError("message must be a str")
    raw = message.strip()
    if not raw:
        raise ValueError("commit message must not be empty")

    lines = raw.splitlines()
    header = lines[0].strip()
    match = _HEADER_RE.match(header)
    if match is None or not match.group("subject").strip():
        return ConventionalCommit(raw=raw, conventional=False)

    rest = lines[1:]
    footers: list[tuple[str, str]] = []
    body_lines: list[str] = []
    # Footers are the trailing block of ``Token: value`` lines after the body.
    # Continuation lines of a multi-line footer value are appended to it.
    in_footer = False
    for line in rest:
        footer = _FOOTER_RE.match(line)
        if footer is not None and (in_footer or not body_lines or body_lines[-1] == ""):
            token = footer.group("token")
            if token.upper().startswith("BREAKING"):
                token = "BREAKING CHANGE"
            footers.append((token, footer.group("value").strip()))
            in_footer = True
            continue
        if in_footer and line.startswith((" ", "\t")) and footers:
            token, value = footers[-1]
            footers[-1] = (token, f"{value}\n{line.strip()}".strip())
            continue
        if in_footer and line.strip() == "":
            continue
        in_footer = False
        body_lines.append(line)

    body = "\n".join(body_lines).strip()
    return ConventionalCommit(
        raw=raw,
        conventional=True,
        type=match.group("type").lower(),
        scope=match.group("scope"),
        breaking=match.group("breaking") is not None,
        subject=match.group("subject").strip(),
        body=body,
        footers=tuple(footers),
    )


def _bump_kind(commit: ConventionalCommit) -> str:
    """Classify one commit as ``major``, ``minor``, ``patch`` or ``none``."""
    if not commit.conventional:
        return "none"
    if commit.is_breaking:
        return "major"
    if commit.type == "feat":
        return "minor"
    if commit.type in ("fix", "perf"):
        return "patch"
    return "none"


def next_version(base_version: str, commit_messages: list[str]) -> str:
    """Return the next SemVer version after ``base_version``.

    ``commit_messages`` is a list of raw commit messages.  Raises
    :class:`TypeError` when the list is not a list of strings and
    :class:`ValueError` for an invalid base version.

    For ``0.x`` bases a breaking change bumps MINOR instead of MAJOR, and a
    feature bumps MINOR as usual.  Pre-1.0 patch bumps follow the same rules.
    The result is deterministic and has no leading ``v``.
    """
    major, minor, patch = parse_version(base_version)
    commits = _parse_all(commit_messages)
    kinds = {_bump_kind(commit) for commit in commits}

    if "major" in kinds:
        if major == 0:
            return f"0.{minor + 1}.0"
        return f"{major + 1}.0.0"
    if "minor" in kinds:
        return f"{major}.{minor + 1}.0"
    if "patch" in kinds:
        return f"{major}.{minor}.{patch + 1}"
    return f"{major}.{minor}.{patch}"


def _parse_all(commit_messages: list[str]) -> list[ConventionalCommit]:
    if not isinstance(commit_messages, (list, tuple)):
        raise TypeError("commit_messages must be a list of str")
    parsed: list[ConventionalCommit] = []
    for message in commit_messages:
        if not isinstance(message, str):
            raise TypeError("commit_messages must contain only str values")
        if not message.strip():
            raise ValueError("commit messages must not be empty")
        parsed.append(parse_commit(message))
    return parsed


def build_release_notes(commit_messages: list[str], version: str | None = None) -> str:
    """Render grouped Markdown release notes for ``commit_messages``.

    Entries are grouped into Breaking changes, Features, Fixes and Other
    changes (non-conventional commits go to Other changes).  Within each group
    entries keep input order.  Each entry is ``- [scope: ]subject``.  When
    ``version`` is given it is used as the heading (``## <version>``),
    otherwise the heading is ``## Unreleased``.  Output always ends with a
    single newline.
    """
    if version is not None:
        parse_version(version)
    commits = _parse_all(commit_messages)

    groups: dict[str, list[str]] = {key: [] for key in _SECTION_ORDER}
    for commit in commits:
        if commit.is_breaking:
            key = "breaking"
        elif commit.conventional and commit.type == "feat":
            key = "feat"
        elif commit.conventional and commit.type in ("fix", "perf"):
            key = "fix"
        else:
            key = "other"
        if not commit.conventional:
            entry = commit.raw.splitlines()[0].strip()
        elif commit.scope:
            entry = f"{commit.scope}: {commit.subject}"
        else:
            entry = commit.subject or ""
        groups[key].append(f"- {entry}")

    heading = f"## {version.strip().lstrip('v') if version else 'Unreleased'}"
    lines = [heading]
    for key in _SECTION_ORDER:
        if not groups[key]:
            continue
        lines.append("")
        lines.append(f"### {_SECTION_TITLES[key]}")
        lines.append("")
        lines.extend(groups[key])
    return "\n".join(lines) + "\n"


def build_changelog(base_version: str, commit_messages: list[str]) -> ReleaseSummary:
    """Compute the next version and its release notes in one call."""
    new_version = next_version(base_version, commit_messages)
    base = parse_version(base_version)
    target = parse_version(new_version)
    if target[0] > base[0]:
        bump = "major"
    elif target[1] > base[1]:
        bump = "minor"
    elif target[2] > base[2]:
        bump = "patch"
    else:
        bump = "none"
    notes = build_release_notes(commit_messages, new_version)
    return ReleaseSummary(version=new_version, bump=bump, markdown=notes)
