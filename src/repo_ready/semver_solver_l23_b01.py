"""Deterministic PEP 440 version constraints and backtracking resolution.

The module is stdlib only and provides three layers:

* :class:`Version` parses and totally orders PEP 440 versions (epochs,
  pre/post/dev releases and local labels, with the usual spelling aliases).
* :class:`Specifier` and :class:`SpecifierSet` evaluate the comparison
  operators ``==``, ``!=``, ``>=``, ``<=``, ``>``, ``<`` and ``~=``.
* :func:`resolve` picks the highest compatible version of every package
  reachable from a set of root requirements, backtracking through earlier
  choices when a transitive constraint cannot be met.  When no solution
  exists it raises :class:`ResolutionError` listing every conflict seen.

The package index is a plain mapping ``{name: {version: [requirement, ...]}}``
so resolution is a pure function of its inputs.  Package names are compared
after PEP 503 normalisation.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field

__all__ = [
    "Conflict",
    "Requirement",
    "ResolutionError",
    "Specifier",
    "SpecifierSet",
    "Version",
    "normalize_name",
    "parse_requirement",
    "resolve",
]

ROOT = "<root>"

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
_SPECIFIER_RE = re.compile(r"^\s*(?P<op>~=|==|!=|<=|>=|<|>)\s*(?P<version>[^\s,]+)\s*$")
_REQUIREMENT_RE = re.compile(r"^\s*(?P<name>[A-Za-z0-9](?:[A-Za-z0-9._-]*[A-Za-z0-9])?)\s*(?P<spec>.*)$")
_NAME_SEPARATOR_RE = re.compile(r"[-_.]+")


def normalize_name(name: str) -> str:
    """Return the PEP 503 normalised form of a package name."""
    return _NAME_SEPARATOR_RE.sub("-", name).lower()


@dataclass(frozen=True, eq=False)
class Version:
    """A parsed PEP 440 version; instances compare by PEP 440 ordering."""

    epoch: int
    release: tuple[int, ...]
    pre: tuple[str, int] | None = None
    post: int | None = None
    dev: int | None = None
    local: tuple[int | str, ...] = ()
    _key: tuple = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "_key", self._sort_key())

    @classmethod
    def parse(cls, text: str) -> Version:
        match = _VERSION_RE.match(text)
        if match is None:
            raise ValueError(f"invalid PEP 440 version: {text!r}")
        pre = None
        if match["pre_l"]:
            letter = match["pre_l"].lower()
            pre = (_PRE_ALIASES.get(letter, letter), int(match["pre_n"] or 0))
        post = None
        if match["post_n1"]:
            post = int(match["post_n1"])
        elif match["post_l"]:
            post = int(match["post_n2"] or 0)
        dev = int(match["dev_n"] or 0) if match["dev_l"] else None
        local: tuple[int | str, ...] = ()
        if match["local"]:
            local = tuple(
                int(part) if part.isdigit() else part.lower()
                for part in re.split(r"[-_.]", match["local"])
            )
        return cls(
            epoch=int(match["epoch"] or 0),
            release=tuple(int(part) for part in match["release"].split(".")),
            pre=pre,
            post=post,
            dev=dev,
            local=local,
        )

    @property
    def is_prerelease(self) -> bool:
        return self.pre is not None or self.dev is not None

    @property
    def public(self) -> Version:
        """This version without its local label."""
        return Version(self.epoch, self.release, self.pre, self.post, self.dev)

    @property
    def base(self) -> Version:
        """The epoch and release segments only (no pre, post, dev or local)."""
        return Version(self.epoch, self.release)

    def _sort_key(self) -> tuple:
        release = list(self.release)
        while len(release) > 1 and release[-1] == 0:
            release.pop()
        if self.pre is not None:
            pre_key: tuple = (1, *self.pre)
        elif self.post is None and self.dev is not None:
            pre_key = (0, "", 0)  # X.devN sorts before X.aN
        else:
            pre_key = (2, "", 0)
        post_key = (0, 0) if self.post is None else (1, self.post)
        dev_key = (1, 0) if self.dev is None else (0, self.dev)
        local_key = tuple((1, part, "") if isinstance(part, int) else (0, 0, part) for part in self.local)
        return (self.epoch, tuple(release), pre_key, post_key, dev_key, local_key)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Version):
            return NotImplemented
        return self._key == other._key

    def __hash__(self) -> int:
        return hash(self._key)

    def __lt__(self, other: Version) -> bool:
        return self._key < other._key

    def __le__(self, other: Version) -> bool:
        return self._key <= other._key

    def __gt__(self, other: Version) -> bool:
        return self._key > other._key

    def __ge__(self, other: Version) -> bool:
        return self._key >= other._key

    def __str__(self) -> str:
        text = ".".join(str(part) for part in self.release)
        if self.epoch:
            text = f"{self.epoch}!{text}"
        if self.pre is not None:
            text += f"{self.pre[0]}{self.pre[1]}"
        if self.post is not None:
            text += f".post{self.post}"
        if self.dev is not None:
            text += f".dev{self.dev}"
        if self.local:
            text += "+" + ".".join(str(part) for part in self.local)
        return text


@dataclass(frozen=True)
class Specifier:
    """A single ``<operator><version>`` clause such as ``~=1.4.2``."""

    operator: str
    version: Version

    @classmethod
    def parse(cls, text: str) -> Specifier:
        match = _SPECIFIER_RE.match(text)
        if match is None:
            raise ValueError(f"invalid version specifier: {text!r}")
        specifier = cls(match["op"], Version.parse(match["version"]))
        if specifier.operator == "~=" and len(specifier.version.release) < 2:
            raise ValueError(f"'~=' needs at least two release segments: {text!r}")
        return specifier

    def contains(self, candidate: Version) -> bool:
        spec = self.version
        if self.operator in ("==", "!="):
            # A specifier without a local label matches any local variant.
            subject = candidate if spec.local else candidate.public
            return (subject == spec) == (self.operator == "==")
        candidate = candidate.public
        if self.operator == ">=":
            return candidate >= spec
        if self.operator == "<=":
            return candidate <= spec
        if self.operator == ">":
            # ">V" excludes post-releases of V unless V is itself a post-release.
            if spec.post is None and candidate.post is not None and candidate.base == spec.base:
                return False
            return candidate > spec
        if self.operator == "<":
            # "<V" excludes pre-releases of V unless V is itself a pre-release.
            if not spec.is_prerelease and candidate.is_prerelease and candidate.base == spec.base:
                return False
            return candidate < spec
        # "~=X.Y.Z" means ">=X.Y.Z, ==X.Y.*" (compatible release).
        prefix = spec.release[:-1]
        padded = candidate.release + (0,) * max(0, len(prefix) - len(candidate.release))
        return candidate >= spec and candidate.epoch == spec.epoch and padded[: len(prefix)] == prefix

    def __str__(self) -> str:
        return f"{self.operator}{self.version}"


@dataclass(frozen=True)
class SpecifierSet:
    """A comma separated conjunction of specifiers; empty matches everything."""

    specifiers: tuple[Specifier, ...] = ()

    @classmethod
    def parse(cls, text: str) -> SpecifierSet:
        clauses = [clause for clause in text.split(",") if clause.strip()]
        return cls(tuple(Specifier.parse(clause) for clause in clauses))

    def contains(self, candidate: Version) -> bool:
        return all(spec.contains(candidate) for spec in self.specifiers)

    def __str__(self) -> str:
        return ",".join(str(spec) for spec in self.specifiers)


@dataclass(frozen=True)
class Requirement:
    """A package name with the version constraint placed on it."""

    name: str
    specifier: SpecifierSet = SpecifierSet()

    def __str__(self) -> str:
        return f"{self.name}{self.specifier}"


def parse_requirement(text: str) -> Requirement:
    """Parse ``"name>=1.0,<2"`` into a :class:`Requirement` with a normalised name."""
    match = _REQUIREMENT_RE.match(text)
    if match is None:
        raise ValueError(f"invalid requirement: {text!r}")
    return Requirement(normalize_name(match["name"]), SpecifierSet.parse(match["spec"]))


@dataclass(frozen=True)
class Conflict:
    """A package for which no available version met every constraint."""

    package: str
    constraints: tuple[tuple[str, str], ...]  # (requirement, required by)
    available: tuple[str, ...]

    def explain(self) -> str:
        if not self.available:
            reason = "it is not in the package index"
        else:
            reason = "no version satisfies all constraints"
        demands = "; ".join(f"{req} (required by {origin})" for req, origin in self.constraints)
        available = ", ".join(self.available) or "none"
        return f"cannot select {self.package}: {reason}: {demands} [available: {available}]"


class ResolutionError(Exception):
    """Raised when the requirements cannot be satisfied together."""

    def __init__(self, conflicts: Sequence[Conflict]) -> None:
        self.conflicts = tuple(conflicts)
        lines = ["dependency resolution failed:"]
        lines.extend(f"  - {conflict.explain()}" for conflict in self.conflicts)
        super().__init__("\n".join(lines))


_Constraint = tuple[Requirement, str]  # (requirement, origin)


class _Resolver:
    def __init__(
        self, index: Mapping[str, Mapping[str, Iterable[str]]], allow_prereleases: bool
    ) -> None:
        self._versions: dict[str, list[tuple[Version, str]]] = {}
        self._dependencies: dict[tuple[str, Version], list[Requirement]] = {}
        for raw_name, releases in index.items():
            name = normalize_name(raw_name)
            for raw_version, requirements in releases.items():
                version = Version.parse(raw_version)
                if version.is_prerelease and not allow_prereleases:
                    continue
                self._versions.setdefault(name, []).append((version, raw_version))
                self._dependencies[(name, version)] = [parse_requirement(req) for req in requirements]
        for candidates in self._versions.values():
            candidates.sort(reverse=True)
        self.conflicts: dict[Conflict, None] = {}

    def solve(self, pinned: dict[str, Version], constraints: list[_Constraint]) -> dict[str, Version] | None:
        for name in sorted({req.name for req, _ in constraints if req.name in pinned}):
            if not self._accepts(name, pinned[name], constraints):
                self._record_conflict(name, constraints)
                return None
        pending = sorted({req.name for req, _ in constraints} - pinned.keys())
        if not pending:
            return pinned
        name = pending[0]
        candidates = [
            version for version, _ in self._versions.get(name, []) if self._accepts(name, version, constraints)
        ]
        if not candidates:
            self._record_conflict(name, constraints)
            return None
        for version in candidates:
            origin = f"{name}=={version}"
            added = [(req, origin) for req in self._dependencies[(name, version)]]
            result = self.solve({**pinned, name: version}, constraints + added)
            if result is not None:
                return result
        return None

    @staticmethod
    def _accepts(name: str, version: Version, constraints: list[_Constraint]) -> bool:
        return all(req.specifier.contains(version) for req, _ in constraints if req.name == name)

    def _record_conflict(self, name: str, constraints: list[_Constraint]) -> None:
        demands = sorted({(str(req), origin) for req, origin in constraints if req.name == name})
        available = tuple(raw for _, raw in sorted(self._versions.get(name, [])))
        self.conflicts[Conflict(name, tuple(demands), available)] = None


def resolve(
    requirements: Iterable[str],
    index: Mapping[str, Mapping[str, Iterable[str]]],
    *,
    allow_prereleases: bool = False,
) -> dict[str, Version]:
    """Select the highest compatible version of every reachable package.

    ``index`` maps each package name to its available versions, and each
    version to the requirement strings it depends on.  Packages are decided
    in name order and newest versions are tried first, so the result is
    deterministic.  Pre-releases are ignored unless ``allow_prereleases``.

    Returns a mapping of normalised package name to the selected version,
    sorted by name, or raises :class:`ResolutionError` explaining each
    conflict encountered while backtracking.
    """
    resolver = _Resolver(index, allow_prereleases)
    roots = [(parse_requirement(req), ROOT) for req in requirements]
    solution = resolver.solve({}, roots)
    if solution is None:
        conflicts = sorted(resolver.conflicts, key=lambda c: (c.package, c.constraints))
        raise ResolutionError(conflicts)
    return dict(sorted(solution.items()))
