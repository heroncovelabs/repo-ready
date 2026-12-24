"""Deterministic PEP 440-style version parsing, constraint evaluation and resolution.

Pure standard library. Main entry points:

- ``parse_version(text)``: parse a release version such as ``1.2``, ``1.2.3``,
  ``2.0.0rc1``, ``1.0.post2`` or ``1.0.dev3`` into a ``Version``.
  Epochs (``1!2.0``) and local labels (``+abc``) are accepted and kept.
- ``Version``: comparable value object following PEP 440 ordering for the
  supported forms (dev < pre < final < post).
- ``parse_constraint(text)``: parse a comma-separated specifier set such as
  ``>=1.0,<2.0`` or ``~=1.4.2`` into a ``Constraint``.
- ``resolve(root, index)``: backtracking resolver. ``root`` maps package names
  to constraint strings (the direct requirements). ``index`` maps each package
  name to a mapping ``{version_text: {dependency_name: constraint_text}}``.
  It selects the highest version compatible with every constraint seen so far,
  backtracking to lower versions when a transitive dependency conflicts.
  Unsatisfiable input raises ``ResolutionError`` with a conflict explanation.

Malformed input raises ``ValueError`` (``InvalidVersionError`` for versions,
``InvalidConstraintError`` for specifiers).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Mapping

__all__ = [
    "Constraint",
    "InvalidConstraintError",
    "InvalidVersionError",
    "ResolutionError",
    "Specifier",
    "Version",
    "parse_constraint",
    "parse_version",
    "resolve",
]

_VERSION_RE = re.compile(
    r"""
    ^
    (?:(?P<epoch>[0-9]+)!)?
    (?P<release>[0-9]+(?:\.[0-9]+)*)
    (?:[-_.]?(?P<pre_l>a|b|rc|alpha|beta|c|pre|preview)[-_.]?(?P<pre_n>[0-9]+)?)?
    (?:(?:-(?P<post_n1>[0-9]+))|(?:[-_.]?(?P<post_l>post|rev|r)[-_.]?(?P<post_n2>[0-9]+)?))?
    (?:[-_.]?(?P<dev_l>dev)[-_.]?(?P<dev_n>[0-9]+)?)?
    (?:\+(?P<local>[a-z0-9]+(?:[-_.][a-z0-9]+)*))?
    $
    """,
    re.VERBOSE | re.IGNORECASE,
)

_PRE_CANON = {"a": "a", "alpha": "a", "b": "b", "beta": "b", "c": "rc", "rc": "rc", "pre": "rc", "preview": "rc"}

_SPEC_RE = re.compile(r"^\s*(~=|===|==|!=|<=|>=|<|>)\s*([^\s,]+)\s*$")
_WILDCARD_OPS = ("==", "!=")

# Sentinel ordering keys: dev-only releases sort before pre-releases of the same
# base, and post-releases sort after the final release.
_NO_PRE = (2, 0)  # final release (no pre segment)


class InvalidVersionError(ValueError):
    """Raised when a version string is not a valid PEP 440-style version."""


class InvalidConstraintError(ValueError):
    """Raised when a constraint or specifier string is malformed."""


class ResolutionError(Exception):
    """Raised when no assignment satisfies all constraints; ``explanation`` says why."""

    def __init__(self, explanation: str) -> None:
        super().__init__(explanation)
        self.explanation = explanation


def _strip_trailing_zeros(release: tuple[int, ...]) -> tuple[int, ...]:
    """Drop trailing zeros so ``1.0`` and ``1`` compare equal."""
    parts = list(release)
    while len(parts) > 1 and parts[-1] == 0:
        parts.pop()
    return tuple(parts)


@dataclass(frozen=True)
class Version:
    """A parsed PEP 440-style version with a total, deterministic ordering."""

    epoch: int
    release: tuple[int, ...]
    pre: tuple[str, int] | None
    post: int | None
    dev: int | None
    local: str | None

    @property
    def base(self) -> tuple[int, ...]:
        """Release segment without trailing zeros, used for equality and ordering."""
        return _strip_trailing_zeros(self.release)

    def _key(self) -> tuple:
        # Orders: dev-only (x.devN) < pre (aN/bN/rcN) < final < post; a dev
        # suffix on a pre or post release sorts just below that release.
        if self.pre is None and self.post is None and self.dev is not None:
            pre_key: tuple = (-1, 0)
        elif self.pre is None:
            pre_key = (2, 0)
        else:
            pre_key = (0, ("a", "b", "rc").index(self.pre[0]) * 1_000_000_000 + self.pre[1])
        post_key = (-1, 0) if self.post is None else (0, self.post)
        if self.dev is None:
            dev_key = (1, 0)
        else:
            dev_key = (0, self.dev)
        # A version without a local label sorts before any version with one.
        if self.local is None:
            local_key: tuple = (0,)
        else:
            parts = tuple(
                (1, int(p), "") if p.isdigit() else (0, 0, p) for p in re.split(r"[-_.]", self.local)
            )
            local_key = (1, parts)
        return (self.epoch, self.base, pre_key, post_key, dev_key, local_key)

    def __lt__(self, other: object) -> bool:
        if not isinstance(other, Version):
            return NotImplemented
        return self._key() < other._key()

    def __le__(self, other: object) -> bool:
        if not isinstance(other, Version):
            return NotImplemented
        return self._key() <= other._key()

    def __gt__(self, other: object) -> bool:
        if not isinstance(other, Version):
            return NotImplemented
        return self._key() > other._key()

    def __ge__(self, other: object) -> bool:
        if not isinstance(other, Version):
            return NotImplemented
        return self._key() >= other._key()

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Version):
            return NotImplemented
        return self._key() == other._key()

    def __hash__(self) -> int:
        return hash(self._key())

    def public(self) -> "Version":
        """Return this version without its local label."""
        return Version(self.epoch, self.release, self.pre, self.post, self.dev, None)

    def __str__(self) -> str:
        text = ""
        if self.epoch:
            text += f"{self.epoch}!"
        text += ".".join(str(p) for p in self.release)
        if self.pre is not None:
            text += f"{self.pre[0]}{self.pre[1]}"
        if self.post is not None:
            text += f".post{self.post}"
        if self.dev is not None:
            text += f".dev{self.dev}"
        if self.local is not None:
            text += f"+{self.local}"
        return text


def parse_version(text: object) -> Version:
    """Parse a PEP 440-style version string into a ``Version``.

    Raises ``InvalidVersionError`` for non-strings, empty or malformed text.
    """
    if not isinstance(text, str):
        raise InvalidVersionError(f"version must be a string, got {type(text).__name__}")
    stripped = text.strip()
    if not stripped:
        raise InvalidVersionError("version must not be empty")
    match = _VERSION_RE.match(stripped)
    if match is None:
        raise InvalidVersionError(f"invalid version: {text!r}")
    epoch = int(match.group("epoch") or 0)
    release = tuple(int(p) for p in match.group("release").split("."))
    pre = None
    if match.group("pre_l"):
        pre = (_PRE_CANON[match.group("pre_l").lower()], int(match.group("pre_n") or 0))
    post = None
    if match.group("post_n1") is not None:
        post = int(match.group("post_n1"))
    elif match.group("post_l"):
        post = int(match.group("post_n2") or 0)
    dev = None
    if match.group("dev_l"):
        dev = int(match.group("dev_n") or 0)
    local = match.group("local")
    if local is not None:
        local = local.lower()
    return Version(epoch, release, pre, post, dev, local)


@dataclass(frozen=True)
class Specifier:
    """One clause such as ``>=1.0``; ``spec`` is the operator, ``version`` the operand."""

    op: str
    version: Version
    raw: str

    def matches(self, candidate: Version) -> bool:
        """Return whether ``candidate`` satisfies this single clause."""
        op = self.op
        target = self.version
        if op == "==":
            return _wildcard_match(candidate, self.raw) if self.raw.endswith(".*") else candidate == target
        if op == "!=":
            return not (_wildcard_match(candidate, self.raw) if self.raw.endswith(".*") else candidate == target)
        if op == "===":
            return str(candidate) == self.raw
        if op == ">=":
            return candidate >= target
        if op == "<=":
            return candidate <= target
        if op == ">":
            return candidate > target
        if op == "<":
            return candidate < target
        if op == "~=":
            return candidate >= target and _wildcard_match(candidate, _compatible_prefix(self.raw))
        raise InvalidConstraintError(f"unknown operator {op!r}")  # pragma: no cover


def _wildcard_match(candidate: Version, raw: str) -> bool:
    """Match ``candidate`` against a ``X.Y.*`` prefix pattern."""
    prefix = raw[:-2]
    try:
        wanted = parse_version(prefix)
    except InvalidVersionError as exc:
        raise InvalidConstraintError(f"invalid wildcard version: {raw!r}") from exc
    n = len(wanted.release)
    if candidate.epoch != wanted.epoch:
        return False
    padded = list(candidate.release) + [0] * max(0, n - len(candidate.release))
    return tuple(padded[:n]) == wanted.release


def _compatible_prefix(raw: str) -> str:
    """Turn ``~=2.2.1`` into the prefix ``2.2.*`` used for the upper bound."""
    version = parse_version(raw)
    if len(version.release) < 2:
        raise InvalidConstraintError(f"~= needs at least two release components: {raw!r}")
    kept = version.release[:-1]
    return ".".join(str(p) for p in kept) + ".*"


@dataclass(frozen=True)
class Constraint:
    """A conjunction of specifiers, e.g. ``>=1.0,<2.0``. An empty set allows everything."""

    specifiers: tuple[Specifier, ...] = field(default_factory=tuple)

    def allows(self, candidate: Version | str) -> bool:
        """Return whether ``candidate`` satisfies every clause (pre-releases included)."""
        version = parse_version(candidate) if isinstance(candidate, str) else candidate
        return all(spec.matches(version) for spec in self.specifiers)

    def __str__(self) -> str:
        return ",".join(spec.raw for spec in self.specifiers)


def parse_constraint(text: object) -> Constraint:
    """Parse a comma-separated specifier set.

    An empty or whitespace-only string yields a constraint that allows any version.
    Raises ``InvalidConstraintError`` for non-strings and malformed clauses.
    """
    if not isinstance(text, str):
        raise InvalidConstraintError(f"constraint must be a string, got {type(text).__name__}")
    if not text.strip():
        return Constraint()
    specs: list[Specifier] = []
    for clause in text.split(","):
        match = _SPEC_RE.match(clause)
        if match is None:
            raise InvalidConstraintError(f"invalid specifier: {clause.strip()!r}")
        op, operand = match.group(1), match.group(2)
        if operand.endswith(".*") and op not in _WILDCARD_OPS:
            raise InvalidConstraintError(f"wildcard only allowed with == or !=: {clause.strip()!r}")
        if op == "===":
            # Arbitrary equality compares the literal text, so no parsing is needed.
            specs.append(Specifier(op, Version(0, (0,), None, None, None, None), operand))
            continue
        if operand.endswith(".*"):
            try:
                version = parse_version(operand[:-2])
            except InvalidVersionError as exc:
                raise InvalidConstraintError(f"invalid wildcard version: {clause.strip()!r}") from exc
        else:
            try:
                version = parse_version(operand)
            except InvalidVersionError as exc:
                raise InvalidConstraintError(f"invalid version in specifier {clause.strip()!r}") from exc
        if op == "~=" and len(version.release) < 2:
            raise InvalidConstraintError(f"~= needs at least two release components: {clause.strip()!r}")
        specs.append(Specifier(op, version, operand))
    return Constraint(tuple(specs))


# ---------------------------------------------------------------------------
# Resolution
# ---------------------------------------------------------------------------

Index = Mapping[str, Mapping[str, Mapping[str, str]]]


def _candidates(index: Index, name: str) -> list[tuple[Version, str]]:
    """Return ``(Version, version_text)`` pairs for ``name``, highest first, stable."""
    versions = index.get(name, {})
    pairs: list[tuple[Version, str]] = []
    for text in versions:
        try:
            pairs.append((parse_version(text), text))
        except InvalidVersionError as exc:
            raise InvalidVersionError(f"index entry for {name} has invalid version {text!r}") from exc
    pairs.sort(key=lambda p: (p[0], p[1]), reverse=True)
    return pairs


def resolve(root: Mapping[str, str], index: Index) -> dict[str, str]:
    """Backtracking resolver returning ``{package: version_text}`` for the root requirements.

    Each package gets the highest candidate version that satisfies every
    constraint collected so far. When a choice leads to a dead end, the search
    backtracks and tries the next lower candidate. Every index version is a
    candidate, pre-releases included, so the highest satisfying version wins.

    Raises ``ResolutionError`` with a conflict explanation when unsatisfiable.
    Raises ``InvalidConstraintError`` for malformed constraint text.
    """
    if not isinstance(root, Mapping):
        raise TypeError("root must be a mapping of package name to constraint text")
    root_constraints: dict[str, Constraint] = {}
    for name in sorted(root):
        _check_name(name)
        root_constraints[name] = parse_constraint(root[name])

    last_conflict: list[str] = []

    def conflict(message: str) -> None:
        last_conflict.append(message)

    def search(
        assignment: dict[str, str],
        constraints: dict[str, list[tuple[str, Constraint]]],
        pending: list[str],
    ) -> dict[str, str] | None:
        if not pending:
            return dict(assignment)
        name = pending[0]
        rest = pending[1:]
        if name in assignment:
            # Already fixed: the new constraints must hold for the chosen version.
            chosen = parse_version(assignment[name])
            for source, cons in constraints.get(name, []):
                if not cons.allows(chosen):
                    conflict(f"{source} requires {name} {cons}, but {name} {assignment[name]} was selected")
                    return None
            return search(assignment, constraints, rest)

        cons_list = constraints.get(name, [])
        if not cons_list:
            return None  # pragma: no cover
        for version, text in _candidates(index, name):
            if not all(cons.allows(version) for _, cons in cons_list):
                failed = next(src for src, cons in cons_list if not cons.allows(version))
                conflict(f"{failed} rejects {name} {text}")
                continue
            new_assignment = dict(assignment)
            new_assignment[name] = text
            new_constraints = {k: list(v) for k, v in constraints.items()}
            new_pending = list(rest)
            deps = index.get(name, {}).get(text, {})
            dead_end = False
            for dep_name in sorted(deps):
                _check_name(dep_name)
                dep_cons = parse_constraint(deps[dep_name])
                source = f"{name} {text}"
                new_constraints.setdefault(dep_name, []).append((source, dep_cons))
                if dep_name in new_assignment:
                    # Already fixed earlier: the new clause must hold for that version.
                    fixed = parse_version(new_assignment[dep_name])
                    if not dep_cons.allows(fixed):
                        conflict(f"{source} requires {dep_name} {dep_cons}, but {dep_name} {new_assignment[dep_name]} was selected")
                        dead_end = True
                        break
                elif dep_name not in new_pending:
                    new_pending.append(dep_name)
            if dead_end:
                continue
            result = search(new_assignment, new_constraints, new_pending)
            if result is not None:
                return result
        return None

    constraints: dict[str, list[tuple[str, Constraint]]] = {}
    pending: list[str] = []
    for name in sorted(root_constraints):
        constraints.setdefault(name, []).append(("root requirement", root_constraints[name]))
        pending.append(name)

    for name in sorted(root_constraints):
        if not _candidates(index, name):
            raise ResolutionError(f"no versions of {name} are available in the index")

    result = search({}, constraints, pending)
    if result is None:
        detail = last_conflict[-1] if last_conflict else "no compatible assignment exists"
        raise ResolutionError(f"unsatisfiable constraints: {detail}")
    return result


_NAME_CHECK_RE = re.compile(r"^[A-Za-z0-9](?:[A-Za-z0-9._-]*[A-Za-z0-9])?$")


def _check_name(name: object) -> None:
    """Reject package names that are not strings or not valid distribution names."""
    if not isinstance(name, str) or not _NAME_CHECK_RE.match(name):
        raise ValueError(f"invalid package name: {name!r}")
