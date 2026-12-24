"""PEP 440 version parsing, constraint evaluation and dependency resolution.

Only the Python standard library is used.  The module provides:

* :class:`Version`: a parsed PEP 440 version (epoch, release, pre-, post-,
  dev-release and local segments) with PEP 440 ordering;
* :class:`Specifier` / :class:`SpecifierSet`: version constraints using the
  ``==``, ``!=``, ``>=``, ``<=``, ``>``, ``<`` and ``~=`` operators;
* :func:`resolve`: a deterministic backtracking resolver that selects the
  highest compatible version of every package in a transitive dependency
  graph, raising :class:`ResolutionError` with a human readable explanation
  when the constraints cannot be satisfied.

The package index passed to :func:`resolve` maps each package name to its
available versions, and each version to the requirement strings it depends
on, e.g. ``{"app": {"1.0": ["lib>=2,<3"]}, "lib": {"2.1": []}}``.
"""

from __future__ import annotations

import functools
import re
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass

__all__ = [
    "Conflict",
    "Requirement",
    "ResolutionError",
    "Specifier",
    "SpecifierSet",
    "Version",
    "canonicalize_name",
    "parse_requirement",
    "resolve",
]

Index = Mapping[str, Mapping[str, Iterable[str]]]

_VERSION_RE = re.compile(
    r"""
    ^\s*v?
    (?:(?P<epoch>\d+)!)?
    (?P<release>\d+(?:\.\d+)*)
    (?:[-_.]?(?P<pre_l>alpha|beta|preview|pre|rc|a|b|c)[-_.]?(?P<pre_n>\d+)?)?
    (?:-(?P<post_n1>\d+)|[-_.]?(?P<post_l>post|rev|r)[-_.]?(?P<post_n2>\d+)?)?
    (?:[-_.]?(?P<dev_l>dev)[-_.]?(?P<dev_n>\d+)?)?
    (?:\+(?P<local>[a-z0-9]+(?:[-_.][a-z0-9]+)*))?
    \s*$
    """,
    re.VERBOSE | re.IGNORECASE,
)
_PRE_ALIASES = {"alpha": "a", "beta": "b", "c": "rc", "pre": "rc", "preview": "rc"}
_SPECIFIER_RE = re.compile(r"^\s*(?P<op>~=|==|!=|<=|>=|<|>)\s*(?P<version>[^\s,;]+)\s*$")
_REQUIREMENT_RE = re.compile(
    r"^\s*(?P<name>[A-Za-z0-9](?:[A-Za-z0-9._-]*[A-Za-z0-9])?)\s*"
    r"(?:\[[^\]]*\])?\s*(?P<spec>[^;]*?)\s*(?:;.*)?$"
)
_NAME_SEPARATOR_RE = re.compile(r"[-_.]+")


def canonicalize_name(name: str) -> str:
    """Normalise a project name per PEP 503 (``Foo_Bar`` -> ``foo-bar``)."""
    return _NAME_SEPARATOR_RE.sub("-", name.strip()).lower()


@functools.total_ordering
class Version:
    """A PEP 440 version, comparable and hashable by PEP 440 semantics."""

    __slots__ = ("epoch", "release", "pre", "post", "dev", "local", "_key")

    def __init__(self, text: str) -> None:
        match = _VERSION_RE.match(text)
        if match is None:
            raise ValueError(f"invalid PEP 440 version: {text!r}")
        self.epoch = int(match["epoch"] or 0)
        self.release = tuple(int(part) for part in match["release"].split("."))
        self.pre: tuple[str, int] | None = None
        if match["pre_l"]:
            label = match["pre_l"].lower()
            self.pre = (_PRE_ALIASES.get(label, label), int(match["pre_n"] or 0))
        self.post: int | None = None
        if match["post_n1"] is not None:
            self.post = int(match["post_n1"])
        elif match["post_l"]:
            self.post = int(match["post_n2"] or 0)
        self.dev = int(match["dev_n"] or 0) if match["dev_l"] else None
        self.local = match["local"].lower().replace("-", ".").replace("_", ".") if match["local"] else None
        self._key = self._sort_key()

    def _sort_key(self) -> tuple[object, ...]:
        release = list(self.release)
        while len(release) > 1 and release[-1] == 0:
            release.pop()
        if self.pre is None and self.post is None and self.dev is not None:
            pre: tuple[object, ...] = (-1,)  # 1.0.dev0 sorts before 1.0a0
        elif self.pre is None:
            pre = (1,)
        else:
            pre = (0, *self.pre)
        post = (-1,) if self.post is None else (0, self.post)
        dev = (1,) if self.dev is None else (0, self.dev)
        local: tuple[object, ...] = ()
        if self.local is not None:
            local = tuple((1, int(part), "") if part.isdigit() else (0, 0, part) for part in self.local.split("."))
        return (self.epoch, tuple(release), pre, post, dev, local)

    @property
    def is_prerelease(self) -> bool:
        return self.pre is not None or self.dev is not None

    @property
    def base_version(self) -> Version:
        """The version without pre-, post-, dev-release or local segments."""
        epoch = f"{self.epoch}!" if self.epoch else ""
        return Version(epoch + ".".join(map(str, self.release)))

    @property
    def public(self) -> Version:
        """The version without its local segment."""
        return Version(str(self).split("+", 1)[0])

    def __str__(self) -> str:
        text = f"{self.epoch}!" if self.epoch else ""
        text += ".".join(map(str, self.release))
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
        return self._key < other._key


@dataclass(frozen=True)
class Specifier:
    """A single version clause such as ``>=1.2`` or ``~=2.0.3``."""

    operator: str
    version: Version

    @classmethod
    def parse(cls, text: str) -> Specifier:
        match = _SPECIFIER_RE.match(text)
        if match is None:
            raise ValueError(f"invalid version specifier: {text!r}")
        specifier = cls(match["op"], Version(match["version"]))
        if specifier.operator == "~=" and len(specifier.version.release) < 2:
            raise ValueError(f"'~=' needs at least two release segments: {text!r}")
        return specifier

    def contains(self, candidate: Version) -> bool:
        spec = self.version
        if self.operator in ("==", "!="):
            # A specifier without a local segment ignores the candidate's one.
            compared = candidate if spec.local is not None else candidate.public
            return (compared == spec) == (self.operator == "==")
        if self.operator == ">=":
            return candidate >= spec
        if self.operator == "<=":
            return candidate <= spec
        same_base = candidate.base_version == spec.base_version
        if self.operator == ">":
            # ``>1.0`` excludes local versions of 1.0 and, unless 1.0 is itself
            # a post-release, its post-releases.
            if candidate.post is not None and spec.post is None and same_base:
                return False
            return candidate > spec and not (candidate.local is not None and same_base)
        if self.operator == "<":
            # ``<2.0`` excludes pre-releases of 2.0 unless 2.0 is itself one.
            if candidate.is_prerelease and not spec.is_prerelease and same_base:
                return False
            return candidate < spec
        # ``~=X.Y.Z`` means ``>=X.Y.Z, ==X.Y.*``.
        prefix = spec.release[:-1]
        padded = candidate.release + (0,) * max(0, len(prefix) - len(candidate.release))
        return candidate >= spec and candidate.epoch == spec.epoch and padded[: len(prefix)] == prefix

    def __str__(self) -> str:
        return f"{self.operator}{self.version}"


@dataclass(frozen=True)
class SpecifierSet:
    """A comma separated conjunction of :class:`Specifier` clauses."""

    specifiers: tuple[Specifier, ...] = ()

    @classmethod
    def parse(cls, text: str) -> SpecifierSet:
        clauses = [clause for clause in text.split(",") if clause.strip()]
        return cls(tuple(Specifier.parse(clause) for clause in clauses))

    @property
    def mentions_prerelease(self) -> bool:
        return any(spec.version.is_prerelease for spec in self.specifiers)

    def contains(self, candidate: Version) -> bool:
        return all(spec.contains(candidate) for spec in self.specifiers)

    def __str__(self) -> str:
        return ",".join(map(str, self.specifiers))


@dataclass(frozen=True)
class Requirement:
    """A canonical package name with the versions it accepts."""

    name: str
    specifier: SpecifierSet

    def __str__(self) -> str:
        return f"{self.name}{self.specifier}"


def parse_requirement(text: str) -> Requirement:
    """Parse ``name[extras] specifiers ; markers`` (extras and markers are ignored)."""
    match = _REQUIREMENT_RE.match(text)
    if match is None:
        raise ValueError(f"invalid requirement: {text!r}")
    return Requirement(canonicalize_name(match["name"]), SpecifierSet.parse(match["spec"]))


@dataclass(frozen=True)
class Conflict:
    """Why no version of ``package`` could be selected.

    ``constraints`` pairs each requirement on the package with its origin
    (``"root"`` or the ``name==version`` that declared it).
    """

    package: str
    constraints: tuple[tuple[str, str], ...]
    available: tuple[str, ...]

    def explain(self) -> str:
        required = ", ".join(f"{self.package}{spec} (required by {origin})" for origin, spec in self.constraints)
        available = ", ".join(self.available) or "none"
        return (
            f"Cannot resolve {self.package!r}: no version satisfies {required}. "
            f"Available versions: {available}."
        )


class ResolutionError(Exception):
    """Raised by :func:`resolve` when the constraints are unsatisfiable."""

    def __init__(self, conflict: Conflict) -> None:
        super().__init__(conflict.explain())
        self.conflict = conflict


_Constraints = dict[str, tuple[tuple[str, SpecifierSet], ...]]


class _Resolver:
    def __init__(self, index: Index, allow_prereleases: bool) -> None:
        self._allow_prereleases = allow_prereleases
        self._releases: dict[str, list[tuple[Version, tuple[Requirement, ...]]]] = {}
        for name, versions in index.items():
            releases = [
                (Version(version), tuple(parse_requirement(dep) for dep in deps))
                for version, deps in versions.items()
            ]
            self._releases[canonicalize_name(name)] = sorted(releases, key=lambda item: item[0], reverse=True)
        self.conflict: Conflict | None = None

    def _candidates(
        self, name: str, constraints: tuple[tuple[str, SpecifierSet], ...]
    ) -> Iterator[tuple[Version, tuple[Requirement, ...]]]:
        allow_pre = self._allow_prereleases or any(spec.mentions_prerelease for _, spec in constraints)
        for version, deps in self._releases.get(name, []):
            if version.is_prerelease and not allow_pre:
                continue
            if all(spec.contains(version) for _, spec in constraints):
                yield version, deps

    def _record(self, name: str, constraints: tuple[tuple[str, SpecifierSet], ...]) -> None:
        # The first dead end met while trying the highest versions is kept,
        # as it is the most natural explanation of the failure.
        if self.conflict is None:
            self.conflict = Conflict(
                package=name,
                constraints=tuple((origin, str(spec)) for origin, spec in constraints),
                available=tuple(str(version) for version, _ in reversed(self._releases.get(name, []))),
            )

    def search(self, pins: dict[str, Version], constraints: _Constraints) -> dict[str, Version] | None:
        pending = sorted(name for name in constraints if name not in pins)
        if not pending:
            return pins
        name = pending[0]
        found_candidate = False
        for version, deps in self._candidates(name, constraints[name]):
            found_candidate = True
            origin = f"{name}=={version}"
            child_pins = {**pins, name: version}
            child_constraints = dict(constraints)
            clash = None
            for dep in deps:
                child_constraints[dep.name] = child_constraints.get(dep.name, ()) + ((origin, dep.specifier),)
                pinned = child_pins.get(dep.name)
                if pinned is not None and not dep.specifier.contains(pinned):
                    clash = dep.name
                    break
            if clash is not None:
                self._record(clash, child_constraints[clash])
                continue
            result = self.search(child_pins, child_constraints)
            if result is not None:
                return result
        if not found_candidate:
            self._record(name, constraints[name])
        return None


def resolve(
    requirements: Iterable[str], index: Index, *, allow_prereleases: bool = False
) -> dict[str, Version]:
    """Pin every package reachable from ``requirements`` to its highest compatible version.

    Packages are decided in name order and candidates are tried from the
    highest version down, backtracking on conflicts, so the result is
    deterministic.  Pre-releases are only considered when
    ``allow_prereleases`` is set or a constraint names a pre-release.

    Returns a mapping of canonical package name to selected version, sorted by
    name.  Raises :class:`ResolutionError` when no assignment exists.
    """
    constraints: _Constraints = {}
    for text in requirements:
        requirement = parse_requirement(text)
        constraints[requirement.name] = constraints.get(requirement.name, ()) + (("root", requirement.specifier),)
    resolver = _Resolver(index, allow_prereleases)
    result = resolver.search({}, constraints)
    if result is None:
        assert resolver.conflict is not None
        raise ResolutionError(resolver.conflict)
    return dict(sorted(result.items()))
