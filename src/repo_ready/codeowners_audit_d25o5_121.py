"""Parse GitHub CODEOWNERS files, match paths, and audit ownership coverage.

``parse_codeowners`` turns CODEOWNERS text into :class:`OwnerRule` entries in
file order.  ``resolve_owners`` applies GitHub's *last match wins* rule to a
repository-relative path.  ``audit_ownership`` resolves owners for a list of
repository files and reports:

* ``unowned``: files with no owner (no matching rule, or a winning rule with
  no owners);
* ``invalid_owners``: ``(line, owner)`` pairs for owner tokens that are not a
  ``@user``, ``@org/team`` or email address;
* ``dead_rules``: valid rules that never win for any file, either because
  every file they match is overridden by a later rule (``"shadowed"``) or
  because they match no file at all (``"no-match"``);
* ``per_owner``: deterministic file counts per owner (sorted by owner);
* ``coverage_percent``: owned files as a percentage of all files, rounded to
  two decimals (``100.0`` when there are no files).

Pattern syntax is the gitignore-style subset GitHub supports:

* a pattern without a ``/`` (other than a trailing one) matches at any depth;
  otherwise it is anchored at the repository root;
* a trailing ``/`` matches directories only, i.e. everything beneath them;
* a pattern naming a directory also owns everything beneath it, except that a
  final ``*`` segment (``docs/*``) only matches direct children;
* ``*`` and ``?`` never cross ``/``; ``**/``, ``/**/`` and a trailing ``/**``
  span any number of directories.

A rule with an invalid owner is ignored when resolving owners, as on GitHub.
Only the Python standard library is used; results are deterministic.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass, field

__all__ = [
    "OwnerRule",
    "DeadRule",
    "OwnershipAudit",
    "is_valid_owner",
    "normalize_path",
    "parse_codeowners",
    "match_pattern",
    "resolve_owners",
    "audit_ownership",
]

MAX_USERNAME_LENGTH = 39
_USER_RE = re.compile(r"^@[A-Za-z0-9](?:-?[A-Za-z0-9])*$")
_TEAM_RE = re.compile(r"^@[A-Za-z0-9](?:-?[A-Za-z0-9])*/[A-Za-z0-9][A-Za-z0-9_.-]*$")
_EMAIL_RE = re.compile(r"^[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+$")


@dataclass(frozen=True)
class OwnerRule:
    """One ``pattern owner...`` line; ``line`` is its 1-based line number."""

    line: int
    pattern: str
    owners: tuple[str, ...]

    @property
    def invalid_owners(self) -> tuple[str, ...]:
        """Owner tokens that are not a user, team or email address."""
        return tuple(owner for owner in self.owners if not is_valid_owner(owner))

    @property
    def valid(self) -> bool:
        """``True`` when the rule has no invalid owner tokens."""
        return not self.invalid_owners


@dataclass(frozen=True)
class DeadRule:
    """A valid rule that never determines the owner of any file."""

    line: int
    pattern: str
    reason: str  # "shadowed" or "no-match"


@dataclass(frozen=True)
class OwnershipAudit:
    """Result of :func:`audit_ownership`; see the module docstring."""

    files: tuple[str, ...]
    owners: dict[str, tuple[str, ...]]
    unowned: tuple[str, ...]
    invalid_owners: tuple[tuple[int, str], ...]
    dead_rules: tuple[DeadRule, ...]
    per_owner: dict[str, int] = field(default_factory=dict)
    coverage_percent: float = 100.0


def is_valid_owner(token: str) -> bool:
    """Return ``True`` for ``@user``, ``@org/team`` or an email address."""
    if not isinstance(token, str):
        return False
    if _USER_RE.match(token):
        return len(token) - 1 <= MAX_USERNAME_LENGTH
    if _TEAM_RE.match(token):
        return token.index("/") - 1 <= MAX_USERNAME_LENGTH
    return bool(_EMAIL_RE.match(token))


def normalize_path(path: str) -> str:
    """Return ``path`` as a repository-relative POSIX path.

    Backslashes become ``/``, ``.`` segments and repeated slashes are dropped.
    Raises ``ValueError`` for non-strings, empty paths, absolute paths, Windows
    drive paths, and paths containing ``..`` segments.
    """
    if not isinstance(path, str):
        raise ValueError(f"path must be a string: {path!r}")
    text = path.replace("\\", "/")
    if not text.strip():
        raise ValueError("path must not be empty")
    if text.startswith("/") or re.match(r"^[A-Za-z]:", text):
        raise ValueError(f"path must be repository-relative: {path!r}")
    parts = [part for part in text.split("/") if part not in ("", ".")]
    if not parts:
        raise ValueError(f"path must name a file: {path!r}")
    if ".." in parts:
        raise ValueError(f"path must stay inside the repository: {path!r}")
    return "/".join(parts)


def parse_codeowners(content: str) -> tuple[OwnerRule, ...]:
    """Parse CODEOWNERS ``content`` into rules in file order.

    Blank lines and comment lines are skipped; a token starting with ``#``
    ends the line, and ``\\#`` escapes a pattern that starts with ``#``.
    Owner tokens are kept verbatim so invalid ones can be reported.
    Raises ``ValueError`` when ``content`` is not a string.
    """
    if not isinstance(content, str):
        raise ValueError("CODEOWNERS content must be a string")
    rules = []
    for number, raw in enumerate(content.splitlines(), start=1):
        tokens = raw.split()
        if not tokens or tokens[0].startswith("#"):
            continue
        pattern, *rest = tokens
        owners = []
        for token in rest:
            if token.startswith("#"):
                break
            owners.append(token)
        rules.append(OwnerRule(number, pattern, tuple(owners)))
    return tuple(rules)


def match_pattern(pattern: str, path: str) -> bool:
    """Return ``True`` when CODEOWNERS ``pattern`` matches repository ``path``.

    ``path`` is normalized with :func:`normalize_path` first.  A pattern
    matches the path itself or any directory containing it, so ``docs``
    matches ``docs/a.md``, while ``docs/*`` only matches direct children.
    """
    path = normalize_path(path)
    body = pattern
    if body.startswith("\\#"):
        body = body[1:]
    dir_only = body.endswith("/")
    body = body.strip("/") if dir_only else body.lstrip("/")
    if not body:
        return False
    anchored = pattern.startswith("/") or "/" in body
    regex = _compile(body, anchored)

    parts = path.split("/")
    candidates = ["/".join(parts[:end]) for end in range(1, len(parts))]
    if not dir_only:
        if body == "*" or body.endswith("/*"):
            candidates = []
        candidates.append(path)
    return any(regex.fullmatch(candidate) for candidate in candidates)


def _compile(body: str, anchored: bool) -> re.Pattern[str]:
    out = [] if anchored else ["(?:.*/)?"]
    i = 0
    while i < len(body):
        if body.startswith("**/", i) and (i == 0 or body[i - 1] == "/"):
            out.append("(?:.*/)?")
            i += 3
        elif body.startswith("**", i) and i + 2 == len(body) and i > 0 and body[i - 1] == "/":
            out.append(".*")
            i += 2
        elif body[i] == "*":
            out.append("[^/]*")
            i += 1
        elif body[i] == "?":
            out.append("[^/]")
            i += 1
        else:
            out.append(re.escape(body[i]))
            i += 1
    return re.compile("".join(out))


def _winning_rule(rules: tuple[OwnerRule, ...], path: str) -> OwnerRule | None:
    """Return the last valid rule matching ``path`` (last match wins)."""
    for rule in reversed(rules):
        if rule.valid and match_pattern(rule.pattern, path):
            return rule
    return None


def resolve_owners(rules: Iterable[OwnerRule], path: str) -> tuple[str, ...]:
    """Return the owners of ``path`` from the last matching valid rule.

    Returns ``()`` when no valid rule matches or the winning rule has no owners.
    """
    rule = _winning_rule(tuple(rules), normalize_path(path))
    return rule.owners if rule else ()


def audit_ownership(content: str, files: Iterable[str]) -> OwnershipAudit:
    """Audit CODEOWNERS ``content`` against repository ``files``.

    Paths are normalized and de-duplicated.  See the module docstring for the
    meaning of each field of the returned :class:`OwnershipAudit`.
    Raises ``ValueError`` for malformed paths or non-string content.
    """
    rules = parse_codeowners(content)
    paths = tuple(sorted({normalize_path(p) for p in files}))

    owners: dict[str, tuple[str, ...]] = {}
    winners: dict[str, OwnerRule] = {}
    unowned: list[str] = []
    per_owner: dict[str, int] = {}
    for path in paths:
        rule = _winning_rule(rules, path)
        if rule is not None:
            winners[path] = rule
        owners[path] = rule.owners if rule is not None else ()
        if not owners[path]:
            unowned.append(path)
        for owner in owners[path]:
            per_owner[owner] = per_owner.get(owner, 0) + 1

    invalid = tuple(
        (rule.line, owner) for rule in rules for owner in rule.invalid_owners
    )

    dead: list[DeadRule] = []
    for rule in rules:
        if not rule.valid:
            continue
        matched = [path for path in paths if match_pattern(rule.pattern, path)]
        if not matched:
            dead.append(DeadRule(rule.line, rule.pattern, "no-match"))
        elif all(winners.get(path) is not rule for path in matched):
            dead.append(DeadRule(rule.line, rule.pattern, "shadowed"))

    owned_count = len(paths) - len(unowned)
    coverage = round(100.0 * owned_count / len(paths), 2) if paths else 100.0
    return OwnershipAudit(
        files=paths,
        owners=owners,
        unowned=tuple(unowned),
        invalid_owners=invalid,
        dead_rules=tuple(dead),
        per_owner={owner: per_owner[owner] for owner in sorted(per_owner)},
        coverage_percent=coverage,
    )
