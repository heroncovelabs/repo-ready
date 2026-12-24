"""Deterministic PEP 440-style version constraint solver.

Pure standard library. This module implements:

- ``Version``: a comparable parsed representation of a dotted release
  version, e.g. ``1.2.3`` or ``1.2.3rc1`` (a tiny, strict subset of PEP 440:
  a release segment of one or more non-negative integers, optionally
  followed by a pre-release segment ``a|b|rc<N>`` and/or a post-release
  segment ``.postN`` and/or a dev-release segment ``.devN``). This covers the
  ordering rules needed for dependency resolution without pulling in a
  third-party ``packaging`` dependency.
- ``parse_constraint`` / ``Constraint``: parses one comparator clause such as
  ``>=1.2,<2.0`` (comma-separated, ANDed) using the operators ``==``, ``!=``,
  ``>=``, ``<=``, ``>``, ``<`` and ``~=`` (compatible release).
- ``PackageSpec``: one package's available versions plus, per version, its
  dependencies (name -> constraint string).
- ``solve``: a deterministic backtracking resolver that, given root
  requirements and a universe of ``PackageSpec``, picks the highest
  compatible version of every transitively required package, or raises
  ``ResolutionError`` with a clear explanation of the conflict.

Determinism: version candidates are always tried from highest to lowest, and
packages are processed in a stable, sorted order, so the same input always
produces the same resolution (or the same conflict report).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

__all__ = [
    "Version",
    "InvalidVersionError",
    "Constraint",
    "InvalidConstraintError",
    "parse_constraint",
    "PackageSpec",
    "ResolutionError",
    "solve",
]


class InvalidVersionError(ValueError):
    """Raised when a version string cannot be parsed."""


class InvalidConstraintError(ValueError):
    """Raised when a constraint string cannot be parsed."""


_PRE_ORDER = {"a": 0, "b": 1, "rc": 2}

# release: dotted integers, e.g. "1.2.3" or "1"
# optional pre-release: a|b|rc followed by digits, e.g. "a1", "rc2"
# optional post-release: ".postN"
# optional dev-release: ".devN"
_VERSION_RE = re.compile(
    r"""^
    (?P<release>[0-9]+(?:\.[0-9]+)*)
    (?:(?P<pre_l>a|b|rc)(?P<pre_n>[0-9]+))?
    (?:\.post(?P<post_n>[0-9]+))?
    (?:\.dev(?P<dev_n>[0-9]+))?
    $""",
    re.VERBOSE,
)


@dataclass(frozen=True, order=False)
class Version:
    """A parsed, comparable release version.

    ``release`` is the dotted numeric tuple with no trailing zero padding
    requirement (``1.2`` and ``1.2.0`` compare equal because tuples are
    padded with zeros during comparison). ``pre`` is ``None`` for a final
    release or ``(stage, number)`` with stage one of ``"a"``, ``"b"``,
    ``"rc"``. ``post`` and ``dev`` are ``None`` or a non-negative integer.

    Ordering follows PEP 440: pre-releases sort before the final release,
    dev-releases sort before everything else for the same release+pre+post,
    and post-releases sort after the final release.
    """

    release: Tuple[int, ...]
    pre: Optional[Tuple[str, int]] = None
    post: Optional[int] = None
    dev: Optional[int] = None
    original: str = field(default="", compare=False)

    def _release_key(self, other: "Version") -> Tuple[Tuple[int, ...], Tuple[int, ...]]:
        length = max(len(self.release), len(other.release))
        a = self.release + (0,) * (length - len(self.release))
        b = other.release + (0,) * (length - len(other.release))
        return a, b

    def _sort_key(self) -> Tuple:
        # Pre-release sorts below final; dev sorts below its own non-dev
        # counterpart; post sorts above the final release.
        if self.dev is not None:
            dev_key = (0, self.dev)
        else:
            dev_key = (1, 0)
        if self.pre is not None:
            pre_key = (0, _PRE_ORDER[self.pre[0]], self.pre[1])
        else:
            pre_key = (1, 0, 0)
        post_key = (0,) if self.post is None else (1, self.post)
        return (pre_key, dev_key, post_key)

    def _normalized_release(self) -> Tuple[int, ...]:
        """Release tuple with trailing zeros stripped, so ``1.0`` and ``1.0.0`` match."""
        release = self.release
        while len(release) > 1 and release[-1] == 0:
            release = release[:-1]
        return release

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Version):
            return NotImplemented
        a, b = self._release_key(other)
        return a == b and self._sort_key() == other._sort_key()

    def __hash__(self) -> int:
        return hash((self._normalized_release(), self.pre, self.post, self.dev))

    def __lt__(self, other: "Version") -> bool:
        if not isinstance(other, Version):
            return NotImplemented
        a, b = self._release_key(other)
        if a != b:
            return a < b
        return self._sort_key() < other._sort_key()

    def __le__(self, other: "Version") -> bool:
        return self == other or self < other

    def __gt__(self, other: "Version") -> bool:
        return not self <= other

    def __ge__(self, other: "Version") -> bool:
        return not self < other

    def __str__(self) -> str:
        return self.original or _render(self)

    @classmethod
    def parse(cls, text: object) -> "Version":
        """Parse a strict release[+pre][+post][+dev] version string.

        Raises ``InvalidVersionError`` for non-strings, empty strings,
        surrounding whitespace, leading-zero numeric components (other than
        a lone ``0``), or any syntax outside the supported grammar.
        """
        if not isinstance(text, str) or not text:
            raise InvalidVersionError(f"version must be a non-empty string, got {text!r}")
        if text != text.strip():
            raise InvalidVersionError(f"version must not have surrounding whitespace: {text!r}")
        match = _VERSION_RE.match(text)
        if match is None:
            raise InvalidVersionError(f"malformed version: {text!r}")
        release_parts = match.group("release").split(".")
        for part in release_parts:
            if len(part) > 1 and part[0] == "0":
                raise InvalidVersionError(f"version component has a leading zero: {text!r}")
        release = tuple(int(part) for part in release_parts)
        pre = None
        if match.group("pre_l") is not None:
            pre_n = match.group("pre_n")
            if len(pre_n) > 1 and pre_n[0] == "0":
                raise InvalidVersionError(f"pre-release number has a leading zero: {text!r}")
            pre = (match.group("pre_l"), int(pre_n))
        post = None
        if match.group("post_n") is not None:
            post_n = match.group("post_n")
            if len(post_n) > 1 and post_n[0] == "0":
                raise InvalidVersionError(f"post-release number has a leading zero: {text!r}")
            post = int(post_n)
        dev = None
        if match.group("dev_n") is not None:
            dev_n = match.group("dev_n")
            if len(dev_n) > 1 and dev_n[0] == "0":
                raise InvalidVersionError(f"dev-release number has a leading zero: {text!r}")
            dev = int(dev_n)
        return cls(release=release, pre=pre, post=post, dev=dev, original=text)


def _render(version: Version) -> str:
    text = ".".join(str(part) for part in version.release)
    if version.pre is not None:
        text += f"{version.pre[0]}{version.pre[1]}"
    if version.post is not None:
        text += f".post{version.post}"
    if version.dev is not None:
        text += f".dev{version.dev}"
    return text


_OPERATORS = ("==", "!=", ">=", "<=", "~=", ">", "<")
_CLAUSE_RE = re.compile(r"^(==|!=|>=|<=|~=|>|<)\s*(.+)$")


def _compatible_release(version: Version, target: Version) -> bool:
    """Return whether ``version`` satisfies the ``~=`` compatible-release clause for ``target``.

    ``~=V.N`` means ``>=V.N, ==V.*`` and ``~=V.N.M`` means ``>=V.N.M, ==V.N.*``:
    the version must be no lower than the target and must share every
    release component except the last one.
    """
    if version < target:
        return False
    prefix_len = len(target.release) - 1
    upper_prefix = list(target.release[:prefix_len])
    upper_prefix[-1] += 1
    upper_prefix = tuple(upper_prefix)
    candidate_prefix = version.release[:prefix_len]
    if len(candidate_prefix) < prefix_len:
        candidate_prefix = candidate_prefix + (0,) * (prefix_len - len(candidate_prefix))
    return candidate_prefix < upper_prefix


def _matches_clause(op: str, target: Version, version: Version) -> bool:
    if op == "==":
        return version == target
    if op == "!=":
        return version != target
    if op == ">=":
        return version >= target
    if op == "<=":
        return version <= target
    if op == ">":
        return version > target
    if op == "<":
        return version < target
    if op == "~=":
        return _compatible_release(version, target)
    raise InvalidConstraintError(f"unknown operator: {op!r}")  # pragma: no cover - guarded by parse_constraint


@dataclass(frozen=True)
class Constraint:
    """One or more comma-separated, ANDed PEP 440-style comparator clauses."""

    clauses: Tuple[Tuple[str, Version, str], ...]
    text: str

    def matches(self, version: Version) -> bool:
        """Return whether ``version`` satisfies every clause of this constraint."""
        return all(_matches_clause(op, target, version) for op, target, _ in self.clauses)

    def __str__(self) -> str:
        return self.text


def parse_constraint(text: object) -> Constraint:
    """Parse a comma-separated constraint string into a :class:`Constraint`.

    Each comma-separated clause must be one of the operators ``==``, ``!=``,
    ``>=``, ``<=``, ``>``, ``<``, ``~=`` immediately followed by a version
    (whitespace around the version is trimmed). Raises
    ``InvalidConstraintError`` for non-strings, empty/blank text, empty
    clauses (e.g. a trailing comma), unknown operators, malformed versions,
    or a ``~=`` clause whose version has fewer than two release components.
    """
    if not isinstance(text, str) or not text.strip():
        raise InvalidConstraintError(f"constraint must be a non-empty string, got {text!r}")
    raw_parts = text.split(",")
    clauses: List[Tuple[str, Version, str]] = []
    for raw in raw_parts:
        part = raw.strip()
        if not part:
            raise InvalidConstraintError(f"empty constraint clause in {text!r}")
        match = _CLAUSE_RE.match(part)
        if match is None:
            raise InvalidConstraintError(f"malformed constraint clause: {part!r}")
        op, ver_text = match.group(1), match.group(2).strip()
        try:
            target = Version.parse(ver_text)
        except InvalidVersionError as exc:
            raise InvalidConstraintError(f"malformed version in clause {part!r}: {exc}") from exc
        if op == "~=" and len(target.release) < 2:
            raise InvalidConstraintError(f"~= requires at least two release components: {part!r}")
        clauses.append((op, target, part))
    return Constraint(clauses=tuple(clauses), text=text)


@dataclass(frozen=True)
class PackageSpec:
    """One package's available versions and, per version, its dependencies.

    ``versions`` lists every available version string (order does not
    matter; duplicates are rejected). ``dependencies`` maps a version
    string that appears in ``versions`` to a list of ``(dep_name,
    constraint_text)`` pairs declared by that version.
    """

    name: str
    versions: Tuple[str, ...]
    dependencies: Mapping[str, Tuple[Tuple[str, str], ...]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError(f"package name must be a non-empty string, got {self.name!r}")
        if not self.versions:
            raise ValueError(f"package {self.name!r} must declare at least one version")
        seen: set = set()
        parsed: Dict[str, Version] = {}
        for raw in self.versions:
            version = Version.parse(raw)  # raises InvalidVersionError on malformed text
            if version in seen:
                raise ValueError(f"package {self.name!r} declares duplicate version {raw!r}")
            seen.add(version)
            parsed[raw] = version
        object.__setattr__(self, "_parsed_versions", parsed)
        for version_key, deps in self.dependencies.items():
            if version_key not in self.versions:
                raise ValueError(
                    f"package {self.name!r} declares dependencies for unknown version {version_key!r}"
                )
            for dep_name, dep_constraint in deps:
                if not isinstance(dep_name, str) or not dep_name.strip():
                    raise ValueError(f"package {self.name!r} version {version_key!r} has a blank dependency name")
                parse_constraint(dep_constraint)  # validated eagerly; raises InvalidConstraintError

    def sorted_versions(self) -> List[str]:
        """Return this package's version strings sorted highest-first."""
        parsed: Dict[str, Version] = self._parsed_versions  # type: ignore[attr-defined]
        return sorted(self.versions, key=lambda raw: parsed[raw], reverse=True)

    def version_of(self, raw: str) -> Version:
        """Return the parsed :class:`Version` for one of this package's version strings."""
        return self._parsed_versions[raw]  # type: ignore[attr-defined]


class ResolutionError(Exception):
    """Raised by :func:`solve` when no assignment satisfies every constraint."""



def _normalize_requirements(
    requirements: object,
) -> List[Tuple[str, str, str]]:
    """Normalize root requirements into a sorted ``(name, constraint, source)`` list.

    Accepts either a mapping of ``name -> constraint`` text or an iterable of
    ``(name, constraint)`` pairs. Sorting by ``(name, constraint)`` makes the
    resolution order -- and therefore any conflict reported -- independent of
    the order requirements happened to be supplied in.
    """
    pairs: List[Tuple[str, str]] = []
    if isinstance(requirements, Mapping):
        items: Iterable[Tuple[str, str]] = requirements.items()
    elif isinstance(requirements, Iterable) and not isinstance(requirements, (str, bytes)):
        items = requirements  # type: ignore[assignment]
    else:
        raise ValueError(f"root requirements must be a mapping or an iterable of pairs, got {requirements!r}")
    for item in items:
        if not (isinstance(item, tuple) and len(item) == 2):
            raise ValueError(f"each root requirement must be a (name, constraint) pair, got {item!r}")
        name, constraint_text = item
        if not isinstance(name, str) or not name.strip():
            raise ValueError(f"root requirement name must be a non-empty string, got {name!r}")
        pairs.append((name, constraint_text))
    pairs.sort(key=lambda pair: (pair[0], str(pair[1])))
    return [(name, constraint_text, "root") for name, constraint_text in pairs]


def solve(
    root_requirements: object,
    universe: Mapping[str, PackageSpec],
) -> Dict[str, str]:
    """Resolve a dependency graph to one concrete version per package.

    ``root_requirements`` is a mapping of ``name -> constraint text`` (or an
    iterable of ``(name, constraint)`` pairs) describing the top-level
    packages to install. ``universe`` maps every package name that may be
    needed, transitively, to its :class:`PackageSpec`.

    Returns a dict mapping package name to the chosen version string. The
    resolver always prefers the highest version compatible with every
    constraint collected so far and backtracks (trying the next-highest
    version) when a later constraint, discovered through a transitive
    dependency, rules out an earlier choice -- the classic "diamond
    dependency" situation.

    Raises ``ResolutionError`` with a human-readable explanation when no
    assignment of versions satisfies every constraint, or when a required
    package is absent from ``universe``.
    """
    if not isinstance(universe, Mapping):
        raise ValueError(f"universe must be a mapping of name to PackageSpec, got {universe!r}")
    for name, spec in universe.items():
        if not isinstance(spec, PackageSpec):
            raise ValueError(f"universe[{name!r}] must be a PackageSpec, got {spec!r}")
        if spec.name != name:
            raise ValueError(f"universe key {name!r} does not match PackageSpec.name {spec.name!r}")

    queue = _normalize_requirements(root_requirements)
    for name, constraint_text, source in queue:
        if name not in universe:
            raise ResolutionError(f"package {name!r} is required by {source} but is absent from the universe")

    conflicts: List[str] = []
    result = _backtrack(queue, {}, universe, conflicts)
    if result is None:
        if conflicts:
            detail = "; ".join(sorted(set(conflicts)))
        else:
            detail = "no candidate assignment satisfies every constraint"
        raise ResolutionError(f"unsatisfiable dependency constraints: {detail}")
    return result


def _backtrack(
    queue: Sequence[Tuple[str, str, str]],
    assignment: Dict[str, str],
    universe: Mapping[str, PackageSpec],
    conflicts: List[str],
) -> Optional[Dict[str, str]]:
    """Depth-first search assigning one version per package, highest-first.

    Returns the completed assignment on success, or ``None`` if this branch
    (and every branch reachable from it) cannot satisfy all constraints.
    Failure reasons are appended to ``conflicts`` so the caller can build a
    clear explanation if every branch fails.
    """
    if not queue:
        return dict(assignment)

    name, constraint_text, source = queue[0]
    rest = queue[1:]
    try:
        constraint = parse_constraint(constraint_text)
    except InvalidConstraintError as exc:
        raise ResolutionError(f"malformed constraint {constraint_text!r} from {source}: {exc}") from exc

    spec = universe[name]

    if name in assignment:
        version_str = assignment[name]
        version = spec.version_of(version_str)
        if constraint.matches(version):
            return _backtrack(rest, assignment, universe, conflicts)
        conflicts.append(
            f"'{name}' was pinned to {version_str} but {source} requires '{constraint_text}'"
        )
        return None

    tried_any = False
    for version_str in spec.sorted_versions():
        version = spec.version_of(version_str)
        if not constraint.matches(version):
            continue
        tried_any = True
        new_assignment = dict(assignment)
        new_assignment[name] = version_str
        deps = spec.dependencies.get(version_str, ())
        new_requirements: List[Tuple[str, str, str]] = []
        for dep_name, dep_constraint in deps:
            if dep_name not in universe:
                raise ResolutionError(
                    f"package {dep_name!r} is required by {name}=={version_str} but is absent from the universe"
                )
            new_requirements.append((dep_name, dep_constraint, f"{name}=={version_str}"))
        new_queue = list(rest) + new_requirements
        result = _backtrack(new_queue, new_assignment, universe, conflicts)
        if result is not None:
            return result

    if not tried_any:
        conflicts.append(f"no version of '{name}' satisfies '{constraint_text}' required by {source}")
    return None
