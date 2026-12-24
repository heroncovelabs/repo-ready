"""Deterministic PEP 440 version parsing, constraint evaluation and resolution.

Three layers are provided, all built on the standard library only:

* :class:`Version` parses a PEP 440 version (epoch, release, pre-, post- and
  dev-release segments plus a local label) and orders versions exactly as
  PEP 440 prescribes, so ``1.0.dev1 < 1.0a1 < 1.0 < 1.0.post1``.
* :class:`Specifier` and :class:`SpecifierSet` evaluate the comparison
  operators ``==``, ``!=``, ``>=``, ``<=``, ``>``, ``<`` and the compatible
  release operator ``~=``.  ``==`` and ``!=`` also accept a trailing ``.*``
  prefix match.  Pre-releases are excluded unless a clause names one or the
  caller passes ``prereleases=True``.
* :func:`resolve` performs a backtracking resolution over an in-memory
  package index, always trying the highest compatible version of each package
  first.  When no assignment satisfies every constraint a
  :class:`ResolutionError` is raised whose message names each conflicting
  package, the constraints imposed on it and who imposed them.

The index passed to :func:`resolve` maps each package name to its available
versions, and each version to its own dependency constraints::

    {
        "app": {"1.0": {"lib": ">=2.0"}},
        "lib": {"2.0": {}, "2.1": {}},
    }

Package names are normalised per PEP 503, and packages are visited in
normalised-name order, so results never depend on dict iteration order.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from functools import total_ordering

__all__ = [
    "Conflict",
    "InvalidSpecifier",
    "InvalidVersion",
    "Resolution",
    "ResolutionError",
    "Specifier",
    "SpecifierSet",
    "Version",
    "normalize_name",
    "resolve",
]

_VERSION_RE = re.compile(
    r"""
    ^\s*v?
    (?:(?P<epoch>\d+)!)?
    (?P<release>\d+(?:\.\d+)*)
    (?:[-_.]?(?P<pre_l>alpha|beta|preview|pre|a|b|c|rc)[-_.]?(?P<pre_n>\d+)?)?
    (?:
        (?:-(?P<post_n1>\d+))
        |
        (?:[-_.]?(?P<post_l>post|rev|r)[-_.]?(?P<post_n2>\d+)?)
    )?
    (?:[-_.]?(?P<dev_l>dev)[-_.]?(?P<dev_n>\d+)?)?
    (?:\+(?P<local>[a-z0-9]+(?:[-_.][a-z0-9]+)*))?
    \s*$
    """,
    re.VERBOSE | re.IGNORECASE,
)
_PRE_ALIASES = {"alpha": "a", "beta": "b", "c": "rc", "pre": "rc", "preview": "rc"}
_CLAUSE_RE = re.compile(r"^\s*(?P<op>~=|===|==|!=|<=|>=|<|>)\s*(?P<version>[^\s,;]+)\s*$")
_NAME_SEPARATOR_RE = re.compile(r"[-_.]+")


class InvalidVersion(ValueError):
    """Raised when a string is not a valid PEP 440 version."""


class InvalidSpecifier(ValueError):
    """Raised when a constraint clause cannot be parsed."""


def normalize_name(name: str) -> str:
    """Return the PEP 503 normalised form of a project name."""
    return _NAME_SEPARATOR_RE.sub("-", name.strip()).lower()


class _Infinity:
    """Sorts above every other value; used to build PEP 440 sort keys."""

    def __lt__(self, other: object) -> bool:
        return False

    def __gt__(self, other: object) -> bool:
        return not isinstance(other, _Infinity)

    def __eq__(self, other: object) -> bool:
        return isinstance(other, _Infinity)

    def __hash__(self) -> int:
        return hash("_Infinity")


class _NegativeInfinity:
    """Sorts below every other value; used to build PEP 440 sort keys."""

    def __lt__(self, other: object) -> bool:
        return not isinstance(other, _NegativeInfinity)

    def __gt__(self, other: object) -> bool:
        return False

    def __eq__(self, other: object) -> bool:
        return isinstance(other, _NegativeInfinity)

    def __hash__(self) -> int:
        return hash("_NegativeInfinity")


_INF = _Infinity()
_NEG_INF = _NegativeInfinity()


@total_ordering
class Version:
    """A parsed PEP 440 version with PEP 440 ordering and equality."""

    __slots__ = ("epoch", "release", "pre", "post", "dev", "local", "_key")

    def __init__(self, text: str) -> None:
        match = _VERSION_RE.match(text)
        if match is None:
            raise InvalidVersion(f"invalid version: {text!r}")
        self.epoch: int = int(match.group("epoch") or 0)
        self.release: tuple[int, ...] = tuple(int(part) for part in match.group("release").split("."))
        pre_l = match.group("pre_l")
        self.pre: tuple[str, int] | None = None
        if pre_l is not None:
            label = pre_l.lower()
            self.pre = (_PRE_ALIASES.get(label, label), int(match.group("pre_n") or 0))
        self.post: int | None = None
        if match.group("post_n1") is not None:
            self.post = int(match.group("post_n1"))
        elif match.group("post_l") is not None:
            self.post = int(match.group("post_n2") or 0)
        self.dev: int | None = None
        if match.group("dev_l") is not None:
            self.dev = int(match.group("dev_n") or 0)
        local = match.group("local")
        self.local: str | None = None
        if local is not None:
            self.local = ".".join(_NAME_SEPARATOR_RE.split(local.lower()))
        self._key = self._build_key()

    def _build_key(self) -> tuple[object, ...]:
        release = list(self.release)
        while len(release) > 1 and release[-1] == 0:
            release.pop()
        pre: object
        if self.pre is None and self.post is None and self.dev is not None:
            pre = _NEG_INF  # 1.0.dev0 sorts before 1.0a0
        elif self.pre is None:
            pre = _INF
        else:
            pre = self.pre
        post: object = _NEG_INF if self.post is None else self.post
        dev: object = _INF if self.dev is None else self.dev
        local: object
        if self.local is None:
            local = _NEG_INF
        else:
            local = tuple(
                (int(part), "") if part.isdigit() else (_NEG_INF, part) for part in self.local.split(".")
            )
        return (self.epoch, tuple(release), pre, post, dev, local)

    @property
    def is_prerelease(self) -> bool:
        """True for alpha, beta, release-candidate and dev releases."""
        return self.pre is not None or self.dev is not None

    @property
    def public(self) -> str:
        """The normalised version string without its local label."""
        return str(self).split("+", 1)[0]

    @property
    def base_version(self) -> str:
        """Epoch and release segments only, e.g. ``1!2.0`` for ``1!2.0rc1``."""
        prefix = f"{self.epoch}!" if self.epoch else ""
        return prefix + ".".join(str(part) for part in self.release)

    def __str__(self) -> str:
        text = self.base_version
        if self.pre is not None:
            text += f"{self.pre[0]}{self.pre[1]}"
        if self.post is not None:
            text += f".post{self.post}"
        if self.dev is not None:
            text += f".dev{self.dev}"
        if self.local is not None:
            text += f"+{self.local}"
        return text

    def __repr__(self) -> str:
        return f"Version({str(self)!r})"

    def __hash__(self) -> int:
        return hash(self._key)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Version):
            return NotImplemented
        return self._key == other._key

    def __lt__(self, other: object) -> bool:
        if not isinstance(other, Version):
            return NotImplemented
        return self._key < other._key  # type: ignore[operator]


def _as_version(value: Version | str) -> Version:
    return value if isinstance(value, Version) else Version(value)


def _pad(release: tuple[int, ...], length: int) -> tuple[int, ...]:
    return release + (0,) * (length - len(release))


@dataclass(frozen=True)
class Specifier:
    """A single ``<op><version>`` constraint clause such as ``~=1.4.2``."""

    operator: str
    version: str

    @classmethod
    def parse(cls, text: str) -> Specifier:
        match = _CLAUSE_RE.match(text)
        if match is None:
            raise InvalidSpecifier(f"invalid constraint clause: {text!r}")
        op, version = match.group("op"), match.group("version")
        if version.endswith(".*"):
            if op not in ("==", "!="):
                raise InvalidSpecifier(f"prefix match is only allowed with == and !=: {text!r}")
            _check_version(version[:-2], text)
        elif op != "===":
            parsed = _check_version(version, text)
            if op == "~=" and len(parsed.release) < 2:
                raise InvalidSpecifier(f"~= needs at least two release segments: {text!r}")
            if parsed.local is not None and op not in ("==", "!="):
                raise InvalidSpecifier(f"local versions are only allowed with == and !=: {text!r}")
        return cls(op, version)

    @property
    def names_prerelease(self) -> bool:
        """True when the clause itself mentions a pre-release version."""
        if self.op_is_arbitrary or self.version.endswith(".*"):
            return False
        return Version(self.version).is_prerelease

    @property
    def op_is_arbitrary(self) -> bool:
        return self.operator == "==="

    def contains(self, candidate: Version | str) -> bool:
        """Return True when ``candidate`` satisfies this clause."""
        if self.op_is_arbitrary:
            return str(candidate).strip().lower() == self.version.lower()
        version = _as_version(candidate)
        op = self.operator
        if self.version.endswith(".*"):
            matched = self._prefix_match(version)
            return matched if op == "==" else not matched
        spec = Version(self.version)
        if op == "==":
            return self._equal(version, spec)
        if op == "!=":
            return not self._equal(version, spec)
        public = Version(version.public)
        if op == "<=":
            return public <= spec
        if op == ">=":
            return public >= spec
        if op == "<":
            # PEP 440: <V excludes pre-releases of V unless V is a pre-release.
            if not public < spec:
                return False
            if not spec.is_prerelease and public.is_prerelease:
                return Version(public.base_version) != Version(spec.base_version)
            return True
        if op == ">":
            # PEP 440: >V excludes post-releases and local versions of V.
            if not public > spec:
                return False
            if spec.post is None and public.post is not None:
                return Version(public.base_version) != Version(spec.base_version)
            return True
        # Compatible release: ~=X.Y.Z is >=X.Y.Z, ==X.Y.*
        if public < spec:
            return False
        prefix = spec.release[:-1]
        return version.epoch == spec.epoch and _pad(version.release, len(prefix))[: len(prefix)] == prefix

    def _equal(self, version: Version, spec: Version) -> bool:
        if spec.local is None:
            return Version(version.public) == spec
        return version == spec

    def _prefix_match(self, version: Version) -> bool:
        prefix = Version(self.version[:-2])
        if prefix.epoch != version.epoch:
            return False
        length = len(prefix.release)
        if _pad(version.release, length)[:length] != prefix.release:
            return False
        # A prefix like ``1.0rc1.*`` also pins the pre-release segment.
        if prefix.pre is not None and version.pre != prefix.pre:
            return False
        return True

    def __str__(self) -> str:
        return f"{self.operator}{self.version}"


def _check_version(text: str, clause: str) -> Version:
    try:
        return Version(text)
    except InvalidVersion as exc:
        raise InvalidSpecifier(f"invalid version in constraint {clause!r}") from exc


@dataclass(frozen=True)
class SpecifierSet:
    """A comma separated conjunction of :class:`Specifier` clauses.

    An empty set (``""`` or ``"*"``) accepts every final release.
    """

    clauses: tuple[Specifier, ...] = ()
    prereleases: bool | None = None

    @classmethod
    def parse(cls, text: str, *, prereleases: bool | None = None) -> SpecifierSet:
        text = text.split(";", 1)[0].strip()
        if text in ("", "*"):
            return cls((), prereleases)
        clauses = tuple(Specifier.parse(part) for part in text.split(","))
        return cls(clauses, prereleases)

    def _allows_prereleases(self) -> bool:
        if self.prereleases is not None:
            return self.prereleases
        return any(clause.names_prerelease for clause in self.clauses)

    def contains(self, candidate: Version | str, *, prereleases: bool | None = None) -> bool:
        """Return True when ``candidate`` satisfies every clause."""
        allow = self._allows_prereleases() if prereleases is None else prereleases
        if not any(clause.op_is_arbitrary for clause in self.clauses):
            version = _as_version(candidate)
            if version.is_prerelease and not allow:
                return False
        return all(clause.contains(candidate) for clause in self.clauses)

    def __and__(self, other: SpecifierSet) -> SpecifierSet:
        prereleases = self.prereleases if other.prereleases is None else other.prereleases
        return SpecifierSet(self.clauses + other.clauses, prereleases)

    def __contains__(self, candidate: object) -> bool:
        if not isinstance(candidate, (Version, str)):
            return False
        return self.contains(candidate)

    def filter(self, versions: Iterable[Version | str]) -> list[Version]:
        """Return the satisfying versions, highest first."""
        parsed = sorted({_as_version(v) for v in versions}, reverse=True)
        return [v for v in parsed if self.contains(v)]

    def __str__(self) -> str:
        return ",".join(str(clause) for clause in self.clauses)


def _coerce_spec(value: SpecifierSet | str) -> SpecifierSet:
    return value if isinstance(value, SpecifierSet) else SpecifierSet.parse(value)


@dataclass(frozen=True)
class Conflict:
    """Why no version of ``package`` could be chosen.

    ``constraints`` pairs each requirer (``"<root>"`` or ``"name==version"``)
    with the constraint it imposed, sorted for deterministic output.
    """

    package: str
    constraints: tuple[tuple[str, str], ...]
    available: tuple[str, ...]

    def explain(self) -> str:
        required = ", ".join(f"{spec or '*'} (from {source})" for source, spec in self.constraints)
        if not self.available:
            return f"{self.package}: not found in index; required by {required}"
        return (
            f"{self.package}: no version satisfies {required}; "
            f"available: {', '.join(self.available)}"
        )


class ResolutionError(Exception):
    """Raised by :func:`resolve` when the constraints are unsatisfiable."""

    def __init__(self, conflicts: tuple[Conflict, ...]) -> None:
        self.conflicts = conflicts
        lines = ["unable to resolve dependencies:"]
        lines.extend(f"  - {conflict.explain()}" for conflict in conflicts)
        super().__init__("\n".join(lines))


@dataclass(frozen=True)
class Resolution:
    """A successful resolution: one pinned version per reachable package."""

    pins: Mapping[str, Version]
    attempts: int = 0
    edges: Mapping[str, tuple[str, ...]] = field(default_factory=dict)

    def as_dict(self) -> dict[str, str]:
        return {name: str(self.pins[name]) for name in sorted(self.pins)}


ROOT = "<root>"
_Constraints = dict[str, tuple[tuple[str, SpecifierSet], ...]]


def resolve(
    requirements: Mapping[str, SpecifierSet | str],
    index: Mapping[str, Mapping[str, Mapping[str, SpecifierSet | str]]],
    *,
    prereleases: bool = False,
    max_attempts: int = 100_000,
) -> Resolution:
    """Resolve ``requirements`` against ``index`` with backtracking.

    Each package receives the highest version satisfying every constraint
    imposed on it by the root requirements and by the chosen versions of its
    dependents.  When a choice leads to a dead end the solver backtracks and
    tries the next lower version.  ``max_attempts`` bounds the number of
    candidate versions tried; exceeding it raises :class:`ResolutionError`.
    """
    catalog: dict[str, dict[Version, dict[str, SpecifierSet]]] = {}
    for raw_name, versions in index.items():
        entry = catalog.setdefault(normalize_name(raw_name), {})
        for raw_version, deps in versions.items():
            entry[Version(raw_version)] = {
                normalize_name(dep): _coerce_spec(spec) for dep, spec in deps.items()
            }

    constraints: _Constraints = {}
    for raw_name, spec in requirements.items():
        name = normalize_name(raw_name)
        constraints[name] = constraints.get(name, ()) + ((ROOT, _coerce_spec(spec)),)

    solver = _Solver(catalog, prereleases, max_attempts)
    pins = solver.solve({}, constraints)
    if pins is None:
        raise ResolutionError(solver.conflicts())
    edges = {
        name: tuple(sorted(catalog[name][version])) for name, version in sorted(pins.items())
    }
    return Resolution(dict(sorted(pins.items())), solver.attempts, edges)


class _Solver:
    def __init__(
        self,
        catalog: dict[str, dict[Version, dict[str, SpecifierSet]]],
        prereleases: bool,
        max_attempts: int,
    ) -> None:
        self.catalog = catalog
        self.prereleases = prereleases
        self.max_attempts = max_attempts
        self.attempts = 0
        self._conflicts: dict[str, Conflict] = {}

    def conflicts(self) -> tuple[Conflict, ...]:
        return tuple(self._conflicts[name] for name in sorted(self._conflicts))

    def _record(self, name: str, constraints: tuple[tuple[str, SpecifierSet], ...]) -> None:
        available = tuple(str(v) for v in sorted(self.catalog.get(name, {})))
        pairs = tuple(sorted({(source, str(spec)) for source, spec in constraints}))
        self._conflicts.setdefault(name, Conflict(name, pairs, available))

    def _candidates(self, name: str, constraints: tuple[tuple[str, SpecifierSet], ...]) -> list[Version]:
        versions = sorted(self.catalog.get(name, {}), reverse=True)
        allow = self.prereleases or any(spec._allows_prereleases() for _, spec in constraints)
        return [
            v for v in versions if all(spec.contains(v, prereleases=allow) for _, spec in constraints)
        ]

    def solve(self, pins: dict[str, Version], constraints: _Constraints) -> dict[str, Version] | None:
        pending = sorted(name for name in constraints if name not in pins)
        if not pending:
            return pins
        # Most constrained first (fewest candidates), ties broken by name.
        options = {name: self._candidates(name, constraints[name]) for name in pending}
        name = min(pending, key=lambda n: (len(options[n]), n))
        if not options[name]:
            self._record(name, constraints[name])
            return None
        source_label = name
        for version in options[name]:
            self.attempts += 1
            if self.attempts > self.max_attempts:
                self._conflicts.setdefault(
                    name,
                    Conflict(name, (("<solver>", f"gave up after {self.max_attempts} attempts"),), ()),
                )
                return None
            source = f"{source_label}=={version}"
            new_constraints = dict(constraints)
            viable = True
            for dep, spec in sorted(self.catalog[name][version].items()):
                new_constraints[dep] = new_constraints.get(dep, ()) + ((source, spec),)
                pinned = pins.get(dep)
                if pinned is not None and not self._accepts(new_constraints[dep], pinned):
                    self._record(dep, new_constraints[dep])
                    viable = False
                    break
            if not viable:
                continue
            result = self.solve({**pins, name: version}, new_constraints)
            if result is not None:
                return result
            if self.attempts > self.max_attempts:
                return None
        return None

    def _accepts(self, constraints: tuple[tuple[str, SpecifierSet], ...], version: Version) -> bool:
        allow = self.prereleases or any(spec._allows_prereleases() for _, spec in constraints)
        return all(spec.contains(version, prereleases=allow) for _, spec in constraints)
