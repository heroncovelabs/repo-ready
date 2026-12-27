"""Parse GitHub ``CODEOWNERS`` files and audit ownership coverage.

``parse_codeowners`` turns the file into ordered :class:`Rule` entries,
``effective_rule`` applies GitHub's *last match wins* precedence to one
repository path, and ``audit`` resolves a whole file list into owned and
unowned paths, dead rules, invalid owner handles, per-owner counts, and a
coverage percentage.

Pattern semantics (the gitignore subset GitHub supports):

- blank lines and lines starting with ``#`` are ignored; a token starting
  with ``#`` ends the line (inline comment);
- a pattern with a leading or inner ``/`` is anchored at the repository root,
  otherwise it matches at any depth;
- a trailing ``/`` matches a directory and everything beneath it; a pattern
  without one matches a file of that name or a directory and its contents;
- a final ``*`` segment (``docs/*``) only matches direct children;
- ``*`` and ``?`` never cross ``/``; ``**`` spans any number of directories.

As on GitHub, a rule with an invalid owner handle is skipped when resolving,
and a rule without owners makes the paths it matches unowned.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field

_USER_RE = re.compile(r"^@[A-Za-z0-9](?:-?[A-Za-z0-9]){0,38}$")
_TEAM_RE = re.compile(r"^@[A-Za-z0-9](?:-?[A-Za-z0-9])*/[A-Za-z0-9][A-Za-z0-9_.-]*$")
_EMAIL_RE = re.compile(r"^[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+$")


def is_valid_owner(owner: str) -> bool:
    """Return ``True`` for a ``@user``, ``@org/team``, or email owner handle."""
    return bool(_USER_RE.match(owner) or _TEAM_RE.match(owner) or _EMAIL_RE.match(owner))


def _translate_glob(glob: str) -> str:
    """Translate a slash-free-at-the-ends glob into a regular expression body."""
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
    prefix = "" if anchored else "(?:.*/)?"
    if directory_only:
        suffix = "/.*"
    elif body.split("/")[-1] == "*" or body.endswith("**"):
        suffix = ""
    else:
        suffix = "(?:/.*)?"
    return re.compile(f"^{prefix}{_translate_glob(body)}{suffix}$")


def normalize_path(path: str) -> str:
    """Return ``path`` as a forward-slash, repository-relative path."""
    path = path.replace("\\", "/")
    while path.startswith("./"):
        path = path[2:]
    return path.strip("/")


@dataclass(frozen=True)
class Rule:
    """One ``pattern owner...`` line; ``line`` is its 1-based line number."""

    line: int
    pattern: str
    owners: tuple[str, ...]
    _regex: re.Pattern[str] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "_regex", compile_pattern(self.pattern))

    @property
    def invalid_owners(self) -> tuple[str, ...]:
        """Return the owner tokens that are not valid handles."""
        return tuple(owner for owner in self.owners if not is_valid_owner(owner))

    def matches(self, path: str) -> bool:
        """Return ``True`` when the pattern matches repository ``path``."""
        return bool(self._regex.match(normalize_path(path)))


def parse_codeowners(text: str) -> tuple[Rule, ...]:
    """Parse CODEOWNERS ``text`` into rules in file order."""
    rules: list[Rule] = []
    for number, raw in enumerate(text.splitlines(), start=1):
        tokens: list[str] = []
        for token in raw.split():
            if token.startswith("#"):
                break
            tokens.append(token)
        if tokens:
            rules.append(Rule(line=number, pattern=tokens[0], owners=tuple(tokens[1:])))
    return tuple(rules)


def effective_rule(rules: Sequence[Rule], path: str) -> Rule | None:
    """Return the last valid rule matching ``path``, or ``None``."""
    for rule in reversed(rules):
        if not rule.invalid_owners and rule.matches(path):
            return rule
    return None


@dataclass(frozen=True)
class DeadRule:
    """A rule that never decides ownership.

    ``reason`` is ``"shadowed"`` when every path it matches is claimed by a
    later rule, or ``"no-match"`` when it matches no path at all.
    """

    rule: Rule
    reason: str


@dataclass(frozen=True)
class InvalidOwner:
    """An owner handle that is not a user, team, or email."""

    line: int
    owner: str


@dataclass(frozen=True)
class AuditReport:
    """Result of :func:`audit`; every collection is deterministically ordered.

    ``owners`` maps each de-duplicated path (sorted) to its effective owners;
    ``owner_counts`` is sorted by descending count, then owner handle.
    """

    owners: tuple[tuple[str, tuple[str, ...]], ...]
    unowned: tuple[str, ...]
    dead_rules: tuple[DeadRule, ...]
    invalid_owners: tuple[InvalidOwner, ...]
    owner_counts: tuple[tuple[str, int], ...]
    coverage_percent: float


def audit(codeowners: str | Sequence[Rule], files: Iterable[str]) -> AuditReport:
    """Resolve ownership of ``files`` and report coverage problems.

    ``codeowners`` is CODEOWNERS text or already-parsed rules. Coverage is the
    share of paths with at least one owner, rounded to two decimals, and
    ``100.0`` when ``files`` is empty.
    """
    rules = parse_codeowners(codeowners) if isinstance(codeowners, str) else tuple(codeowners)
    paths = sorted({normalize_path(path) for path in files} - {""})

    owners: list[tuple[str, tuple[str, ...]]] = []
    unowned: list[str] = []
    winners: set[int] = set()
    counts: Counter[str] = Counter()
    for path in paths:
        rule = effective_rule(rules, path)
        if rule is not None:
            winners.add(rule.line)
        resolved = rule.owners if rule is not None else ()
        owners.append((path, resolved))
        if resolved:
            counts.update(set(resolved))
        else:
            unowned.append(path)

    dead_rules = tuple(
        DeadRule(rule, "shadowed" if any(rule.matches(path) for path in paths) else "no-match")
        for rule in rules
        if not rule.invalid_owners and rule.line not in winners
    )
    invalid_owners = tuple(
        InvalidOwner(rule.line, owner) for rule in rules for owner in rule.invalid_owners
    )
    owned_count = len(paths) - len(unowned)
    coverage = round(100.0 * owned_count / len(paths), 2) if paths else 100.0
    return AuditReport(
        owners=tuple(owners),
        unowned=tuple(unowned),
        dead_rules=dead_rules,
        invalid_owners=invalid_owners,
        owner_counts=tuple(sorted(counts.items(), key=lambda item: (-item[1], item[0]))),
        coverage_percent=coverage,
    )
