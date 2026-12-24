"""Parse GitHub ``CODEOWNERS`` files and audit ownership coverage.

``parse_codeowners`` turns the file text into ordered :class:`OwnerRule`
entries, ``effective_owners`` resolves one path with GitHub's *last match wins*
precedence, and ``audit_ownership`` reports unowned files, dead (shadowed or
unmatched) rules, invalid owner handles, per-owner file counts and coverage.

Pattern semantics follow the gitignore subset GitHub supports:

- a pattern with a ``/`` at the start or in the middle is anchored at the
  repository root; otherwise it matches at any depth;
- a trailing ``/`` matches directories only, i.e. everything beneath them;
- a pattern naming a directory also owns everything beneath it, except that a
  final ``*`` segment (``docs/*``) only matches direct children;
- ``*`` and ``?`` never cross ``/``; ``**`` spans any number of directories.

As on GitHub, a rule with an invalid owner handle is ignored when resolving,
and a rule with no owners makes the paths it matches unowned.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass, field

_USER_RE = re.compile(r"^@[A-Za-z0-9](?:-?[A-Za-z0-9]){0,38}$")
_TEAM_RE = re.compile(r"^@[A-Za-z0-9](?:-?[A-Za-z0-9])*/[A-Za-z0-9][A-Za-z0-9_.-]*$")
_EMAIL_RE = re.compile(r"^[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+$")
_INLINE_COMMENT_RE = re.compile(r"\s+#.*$")


def is_valid_owner(owner: str) -> bool:
    """Return ``True`` for ``@user``, ``@org/team`` or an email address."""
    return bool(_USER_RE.match(owner) or _TEAM_RE.match(owner) or _EMAIL_RE.match(owner))


def _normalize_path(path: str) -> str:
    path = path.replace("\\", "/")
    while path.startswith("./"):
        path = path[2:]
    return path.strip("/")


def _translate_glob(glob: str) -> str:
    """Translate a glob with no leading or trailing ``/`` into a regex fragment."""
    out: list[str] = []
    i = 0
    while i < len(glob):
        if glob.startswith("**/", i):
            out.append("(?:.*/)?")
            i += 3
        elif glob.startswith("**", i):
            out.append(".*")
            i += 2
        elif glob[i] == "*":
            out.append("[^/]*")
            i += 1
        elif glob[i] == "?":
            out.append("[^/]")
            i += 1
        else:
            out.append(re.escape(glob[i]))
            i += 1
    return "".join(out)


def compile_pattern(pattern: str) -> re.Pattern[str]:
    """Compile a CODEOWNERS pattern into a regex matching repository paths."""
    directory_only = pattern.endswith("/")
    body = pattern.strip("/")
    anchored = pattern.startswith("/") or "/" in body
    prefix = "^" if anchored else "^(?:.*/)?"
    if directory_only:
        suffix = "/.*$"
    elif body == "*" or body.endswith("/*"):
        suffix = "$"
    else:
        suffix = "(?:/.*)?$"
    return re.compile(prefix + _translate_glob(body) + suffix)


@dataclass(frozen=True)
class OwnerRule:
    """One ``pattern owner...`` line; ``line`` is its 1-based line number."""

    line: int
    pattern: str
    owners: tuple[str, ...]
    regex: re.Pattern[str] = field(compare=False, repr=False)

    @property
    def invalid_owners(self) -> tuple[str, ...]:
        """Return owner tokens that are not a valid user, team, or email."""
        return tuple(owner for owner in self.owners if not is_valid_owner(owner))

    def matches(self, path: str) -> bool:
        """Return ``True`` when this rule's pattern matches ``path``."""
        return bool(self.regex.match(_normalize_path(path)))


def parse_codeowners(text: str) -> list[OwnerRule]:
    """Parse CODEOWNERS ``text`` into rules, in file order."""
    rules: list[OwnerRule] = []
    for number, raw in enumerate(text.splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        tokens = _INLINE_COMMENT_RE.sub("", line).split()
        pattern, owners = tokens[0], tuple(tokens[1:])
        rules.append(OwnerRule(number, pattern, owners, compile_pattern(pattern)))
    return rules


def _winning_rule(rules: list[OwnerRule], path: str) -> OwnerRule | None:
    for rule in reversed(rules):
        if not rule.invalid_owners and rule.matches(path):
            return rule
    return None


def effective_owners(rules: list[OwnerRule], path: str) -> tuple[str, ...]:
    """Return the owners of ``path``; the last matching valid rule wins."""
    rule = _winning_rule(rules, path)
    return rule.owners if rule else ()


@dataclass(frozen=True)
class InvalidOwner:
    """An owner handle that is not a valid user, team, or email."""

    line: int
    owner: str


@dataclass(frozen=True)
class OwnershipReport:
    """Result of :func:`audit_ownership`; all collections are sorted."""

    owners_by_file: dict[str, tuple[str, ...]]
    unowned: tuple[str, ...]
    shadowed_rules: tuple[OwnerRule, ...]
    unmatched_rules: tuple[OwnerRule, ...]
    invalid_owners: tuple[InvalidOwner, ...]
    owner_file_counts: dict[str, int]
    coverage_percent: float

    @property
    def dead_rules(self) -> tuple[OwnerRule, ...]:
        """Rules that never decide ownership of any audited file."""
        return tuple(sorted(self.shadowed_rules + self.unmatched_rules, key=lambda r: r.line))


def audit_ownership(rules: list[OwnerRule], files: Iterable[str]) -> OwnershipReport:
    """Resolve ownership for ``files`` and report coverage problems.

    A rule is *shadowed* when it matches files but a later rule wins for every
    one of them, and *unmatched* when it matches none; rules with invalid
    owners are reported only under ``invalid_owners``. Coverage is the share of
    files with at least one owner, rounded to two decimals (100.0 when empty).
    """
    paths = sorted({_normalize_path(path) for path in files})
    owners_by_file: dict[str, tuple[str, ...]] = {}
    winners: set[int] = set()
    for path in paths:
        rule = _winning_rule(rules, path)
        if rule:
            winners.add(rule.line)
        owners_by_file[path] = rule.owners if rule else ()

    shadowed: list[OwnerRule] = []
    unmatched: list[OwnerRule] = []
    for rule in rules:
        if rule.line in winners or rule.invalid_owners:
            continue
        if any(rule.matches(path) for path in paths):
            shadowed.append(rule)
        else:
            unmatched.append(rule)

    counts: dict[str, int] = {}
    for owners in owners_by_file.values():
        for owner in set(owners):
            counts[owner] = counts.get(owner, 0) + 1

    unowned = tuple(path for path, owners in owners_by_file.items() if not owners)
    coverage = 100.0 if not paths else round(100 * (len(paths) - len(unowned)) / len(paths), 2)
    return OwnershipReport(
        owners_by_file=owners_by_file,
        unowned=unowned,
        shadowed_rules=tuple(shadowed),
        unmatched_rules=tuple(unmatched),
        invalid_owners=tuple(
            InvalidOwner(rule.line, owner) for rule in rules for owner in rule.invalid_owners
        ),
        owner_file_counts=dict(sorted(counts.items())),
        coverage_percent=coverage,
    )
