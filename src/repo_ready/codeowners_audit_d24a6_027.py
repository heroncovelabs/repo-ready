"""Parse GitHub ``CODEOWNERS`` files and audit ownership coverage.

``parse_codeowners`` turns the file into ordered :class:`CodeownersRule`
entries; ``resolve_owners`` applies *last match wins* precedence to one
repository path; ``audit_codeowners`` resolves a whole file list and reports
unowned paths, dead rules, invalid owner handles, per-owner file counts, and
the coverage percentage.

Patterns follow the gitignore-style subset GitHub supports:

- a pattern containing a ``/`` (other than a trailing one) is anchored at the
  repository root, otherwise it matches at any depth;
- a trailing ``/`` matches directories only, i.e. everything beneath them;
- a pattern naming a directory also owns everything beneath it, except that a
  final ``*`` segment (``docs/*``) only matches direct children;
- ``*`` and ``?`` never cross ``/``; ``**`` spans any number of directories.

As on GitHub, a rule with an invalid owner handle is ignored when resolving,
and a rule with no owners leaves matching paths unowned.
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
    """Return ``True`` for an ``@user``, ``@org/team``, or email owner handle."""
    return bool(_USER_RE.match(owner) or _TEAM_RE.match(owner) or _EMAIL_RE.match(owner))


def _translate(body: str) -> str:
    """Translate a pattern body (no leading/trailing ``/``) into a regex."""
    out: list[str] = []
    i = 0
    while i < len(body):
        if body.startswith("**/", i):
            out.append("(?:.*/)?")
            i += 3
        elif body.startswith("**", i):
            out.append(".*")
            i += 2
        elif body[i] == "*":
            out.append("[^/]*")
            i += 1
        elif body[i] == "?":
            out.append("[^/]")
            i += 1
        elif body[i] == "\\" and i + 1 < len(body):
            out.append(re.escape(body[i + 1]))
            i += 2
        else:
            out.append(re.escape(body[i]))
            i += 1
    return "".join(out)


def compile_pattern(pattern: str) -> re.Pattern[str]:
    """Compile a CODEOWNERS ``pattern`` into a regex for full-path matching."""
    directory_only = pattern.endswith("/")
    body = pattern.removeprefix("/").removesuffix("/")
    anchored = pattern.startswith("/") or "/" in body
    if body.endswith("/**"):
        body = body[: -len("/**")]
        tail = "/.*"
    elif directory_only:
        tail = "/.*"
    elif body == "*" or body.endswith("/*"):
        tail = ""
    else:
        tail = "(?:/.*)?"
    prefix = "" if anchored else "(?:.*/)?"
    return re.compile(prefix + _translate(body) + tail)


@dataclass(frozen=True)
class CodeownersRule:
    """One ``pattern owner...`` line; ``line`` is its 1-based line number."""

    line: int
    pattern: str
    owners: tuple[str, ...]
    _regex: re.Pattern[str] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "_regex", compile_pattern(self.pattern))

    @property
    def invalid_owners(self) -> tuple[str, ...]:
        """Return the owner handles that are not a user, team, or email."""
        return tuple(owner for owner in self.owners if not is_valid_owner(owner))

    def matches(self, path: str) -> bool:
        """Return ``True`` when the rule's pattern matches repository ``path``."""
        return self._regex.fullmatch(_normalize(path)) is not None


def _normalize(path: str) -> str:
    return path.removeprefix("./").lstrip("/")


def parse_codeowners(text: str) -> tuple[CodeownersRule, ...]:
    """Parse CODEOWNERS ``text``, skipping blank lines and ``#`` comments.

    A ``#`` starting a token begins a comment; ``\\#`` escapes a literal one.
    """
    rules: list[CodeownersRule] = []
    for number, line in enumerate(text.splitlines(), start=1):
        tokens: list[str] = []
        for token in line.split():
            if token.startswith("#"):
                break
            tokens.append(token)
        if tokens:
            rules.append(CodeownersRule(number, tokens[0], tuple(tokens[1:])))
    return tuple(rules)


def _active(rules: Iterable[CodeownersRule]) -> list[CodeownersRule]:
    return [rule for rule in rules if not rule.invalid_owners]


def effective_rule(rules: Sequence[CodeownersRule], path: str) -> CodeownersRule | None:
    """Return the last valid rule matching ``path``, or ``None``."""
    for rule in reversed(_active(rules)):
        if rule.matches(path):
            return rule
    return None


def resolve_owners(rules: Sequence[CodeownersRule], path: str) -> tuple[str, ...]:
    """Return the owners of ``path``; an empty tuple means it is unowned."""
    rule = effective_rule(rules, path)
    return rule.owners if rule else ()


@dataclass(frozen=True)
class DeadRule:
    """A valid rule that never decides ownership.

    ``reason`` is ``"no-match"`` when it matches no file, or ``"shadowed"``
    when every file it matches is claimed by a later rule.
    """

    rule: CodeownersRule
    reason: str


@dataclass(frozen=True)
class InvalidOwner:
    """An owner handle on line ``line`` that is not a user, team, or email."""

    line: int
    owner: str


@dataclass(frozen=True)
class CodeownersAudit:
    """Result of :func:`audit_codeowners`; all collections are sorted."""

    owners_by_path: dict[str, tuple[str, ...]]
    unowned: tuple[str, ...]
    dead_rules: tuple[DeadRule, ...]
    invalid_owners: tuple[InvalidOwner, ...]
    owner_file_counts: dict[str, int]
    coverage_percent: float


def audit_codeowners(rules: Sequence[CodeownersRule], paths: Iterable[str]) -> CodeownersAudit:
    """Resolve owners for ``paths`` and report coverage gaps and rule problems.

    Coverage is the percentage of owned paths, rounded to two decimals; an
    empty path list counts as fully covered.
    """
    files = sorted({_normalize(path) for path in paths})
    active = _active(rules)
    owners_by_path: dict[str, tuple[str, ...]] = {}
    matched: set[int] = set()
    effective: set[int] = set()
    for path in files:
        hits = [index for index, rule in enumerate(active) if rule.matches(path)]
        matched.update(hits)
        if hits:
            effective.add(hits[-1])
        owners_by_path[path] = active[hits[-1]].owners if hits else ()

    dead_rules = tuple(
        DeadRule(rule, "shadowed" if index in matched else "no-match")
        for index, rule in enumerate(active)
        if index not in effective
    )
    invalid_owners = tuple(
        InvalidOwner(rule.line, owner) for rule in rules for owner in rule.invalid_owners
    )
    unowned = tuple(path for path, owners in owners_by_path.items() if not owners)
    counts = Counter(owner for owners in owners_by_path.values() for owner in set(owners))
    coverage = 100.0 if not files else round(100 * (len(files) - len(unowned)) / len(files), 2)
    return CodeownersAudit(
        owners_by_path=owners_by_path,
        unowned=unowned,
        dead_rules=dead_rules,
        invalid_owners=invalid_owners,
        owner_file_counts=dict(sorted(counts.items())),
        coverage_percent=coverage,
    )
