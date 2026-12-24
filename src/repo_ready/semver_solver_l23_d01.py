"""Deterministic PEP 440 version constraint solver (stdlib only).

Three layers are provided:

* :class:`Version` parses and orders PEP 440 versions (epochs, release
  segments, ``a``/``b``/``rc`` pre-releases, ``.post`` and ``.dev`` releases
  and ``+local`` labels).
* :class:`Specifier` and :class:`SpecifierSet` evaluate comma separated
  constraints using ``==``, ``!=``, ``>=``, ``<=``, ``>``, ``<`` and ``~=``
  (``==``/``!=`` also accept ``.*`` prefix wildcards).
* :func:`resolve` performs backtracking resolution over a package index,
  always trying the highest compatible version first.  When no assignment
  exists a :class:`ResolutionError` explains which requirements collided.

The package index is a plain mapping ``{name: {version: {dep: specifier}}}``.
Package names are normalised per PEP 503, and both the search order and the
reported conflict depend only on the inputs, never on dict ordering.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass, replace

__all__ = [
    "Conflict",
    "InvalidSpecifier",
    "InvalidVersion",
    "PackageIndex",
    "Requirement",
    "ResolutionError",
    "Specifier",
    "SpecifierSet",
    "Version",
    "canonicalize_name",
    "resolve",
]

PackageIndex = Mapping[str, Mapping[str, Mapping[str, str]]]

ROOT = "<root>"

_VERSION_RE = re.compile(
    r"""
    v?
    (?:(?P<epoch>\d+)!)?
    (?P<release>\d+(?:\.\d+)*)
    (?:[-_.]?(?P<pre_l>alpha|beta|preview|pre|rc|a|b|c)[-_.]?(?P<pre_n>\d+)?)?
    (?:-(?P<post_n1>\d+)|[-_.]?(?P<post_l>post|rev|r)[-_.]?(?P<post_n2>\d+)?)?
    (?:[-_.]?(?P<dev>dev)[-_.]?(?P<dev_n>\d+)?)?
    (?:\+(?P<local>[a-z0-9]+(?:[-_.][a-z0-9]+)*))?
    """,
    re.VERBOSE,
)
_PRE_ALIASES = {"alpha": "a", "beta": "b", "c": "rc", "pre": "rc", "preview": "rc"}
_PRE_RANK = {"a": 0, "b": 1, "rc": 2}
_SPECIFIER_RE = re.compile(r"\s*(?P<op>~=|==|!=|<=|>=|<|>)\s*(?P<version>[^\s,]+)\s*")
_NAME_SEPARATOR_RE = re.compile(r"[-_.]+")


class InvalidVersion(ValueError):
    """Raised when a string is not a valid PEP 440 version."""


class InvalidSpecifier(ValueError):
    """Raised when a version constraint cannot be parsed."""


def canonicalize_name(name: str) -> str:
    """Normalise a distribution name per PEP 503."""
    return _NAME_SEPARATOR_RE.sub("-", name.strip()).lower()


@dataclass(frozen=True, eq=False)
class Version:
    """A parsed PEP 440 version; instances are totally ordered and hashable."""

    epoch: int
    release: tuple[int, ...]
    pre: tuple[str, int] | None = None
    post: int | None = None
    dev: int | None = None
    local: tuple[int | str, ...] | None = None

    @classmethod
    def parse(cls, text: str) -> Version:
        match = _VERSION_RE.fullmatch(text.strip().lower())
        if match is None:
            raise InvalidVersion(f"invalid version: {text!r}")
        pre = None
        if match["pre_l"]:
            label = _PRE_ALIASES.get(match["pre_l"], match["pre_l"])
            pre = (label, int(match["pre_n"] or 0))
        has_post = match["post_n1"] is not None or match["post_l"] is not None
        local = None
        if match["local"]:
            local = tuple(
                int(part) if part.isdigit() else part
                for part in _NAME_SEPARATOR_RE.split(match["local"])
            )
        return cls(
            epoch=int(match["epoch"] or 0),
            release=tuple(int(part) for part in match["release"].split(".")),
            pre=pre,
            post=int(match["post_n1"] or match["post_n2"] or 0) if has_post else None,
            dev=int(match["dev_n"] or 0) if match["dev"] else None,
            local=local,
        )

    @property
    def public(self) -> Version:
        """This version without its local label."""
        return replace(self, local=None)

    @property
    def is_prerelease(self) -> bool:
        return self.pre is not None or self.dev is not None

    def _key(self) -> tuple[object, ...]:
        release = list(self.release)
        while len(release) > 1 and release[-1] == 0:
            release.pop()
        if self.pre is None and self.post is None and self.dev is not None:
            pre_key: tuple[int, ...] = (-1,)  # X.devN sorts before X.aN
        elif self.pre is None:
            pre_key = (1,)
        else:
            pre_key = (0, _PRE_RANK[self.pre[0]], self.pre[1])
        post_key = (-1,) if self.post is None else (0, self.post)
        dev_key = (1,) if self.dev is None else (0, self.dev)
        local_key = () if self.local is None else tuple(
            (1, part, "") if isinstance(part, int) else (0, 0, part) for part in self.local
        )
        return (self.epoch, tuple(release), pre_key, post_key, dev_key, local_key)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Version):
            return NotImplemented
        return self._key() == other._key()

    def __lt__(self, other: Version) -> bool:
        return self._key() < other._key()

    def __le__(self, other: Version) -> bool:
        return self._key() <= other._key()

    def __gt__(self, other: Version) -> bool:
        return self._key() > other._key()

    def __ge__(self, other: Version) -> bool:
        return self._key() >= other._key()

    def __hash__(self) -> int:
        return hash(self._key())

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
        if self.local is not None:
            text += "+" + ".".join(str(part) for part in self.local)
        return text


def _release_prefix_matches(candidate: Version, prefix: Version) -> bool:
    if candidate.epoch != prefix.epoch:
        return False
    size = len(prefix.release)
    padded = candidate.release + (0,) * max(0, size - len(candidate.release))
    return padded[:size] == prefix.release


@dataclass(frozen=True)
class Specifier:
    """A single ``<operator><version>`` clause such as ``>=1.2`` or ``~=2.0``."""

    operator: str
    version: Version
    wildcard: bool = False

    @classmethod
    def parse(cls, text: str) -> Specifier:
        match = _SPECIFIER_RE.fullmatch(text)
        if match is None:
            raise InvalidSpecifier(f"invalid specifier: {text!r}")
        operator, raw = match["op"], match["version"]
        wildcard = raw.endswith(".*")
        if wildcard and operator not in ("==", "!="):
            raise InvalidSpecifier(f"wildcard only allowed with == or !=: {text!r}")
        try:
            version = Version.parse(raw[:-2] if wildcard else raw)
        except InvalidVersion as exc:
            raise InvalidSpecifier(f"invalid specifier: {text!r}") from exc
        if operator == "~=" and len(version.release) < 2:
            raise InvalidSpecifier(f"~= needs at least two release segments: {text!r}")
        return cls(operator, version, wildcard)

    def contains(self, candidate: Version) -> bool:
        spec = self.version
        if self.operator in ("==", "!="):
            if self.wildcard:
                matched = _release_prefix_matches(candidate.public, spec)
            elif spec.local is None:
                matched = candidate.public == spec
            else:
                matched = candidate == spec
            return matched if self.operator == "==" else not matched
        public = candidate.public
        if self.operator == ">=":
            return public >= spec
        if self.operator == "<=":
            return public <= spec
        if self.operator == ">":
            # ">1.7" excludes post-releases of 1.7 unless the bound is one itself.
            same_base = public.release == spec.release and public.epoch == spec.epoch
            return public > spec and not (public.post is not None and spec.post is None and same_base)
        if self.operator == "<":
            # "<1.7" excludes pre-releases of 1.7 unless the bound is one itself.
            same_base = public.release == spec.release and public.epoch == spec.epoch
            return public < spec and not (public.is_prerelease and not spec.is_prerelease and same_base)
        # "~=X.Y.Z" means ">=X.Y.Z, ==X.Y.*".
        prefix = replace(spec, release=spec.release[:-1], pre=None, post=None, dev=None)
        return public >= spec and _release_prefix_matches(public, prefix)

    def __str__(self) -> str:
        return f"{self.operator}{self.version}{'.*' if self.wildcard else ''}"


@dataclass(frozen=True)
class SpecifierSet:
    """A conjunction of :class:`Specifier` clauses; empty matches every version."""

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
    """A constraint on a package together with whoever imposed it."""

    specifiers: SpecifierSet
    required_by: str


@dataclass(frozen=True)
class Conflict:
    """The set of requirements on ``package`` that no available version meets."""

    package: str
    requirements: tuple[Requirement, ...]
    available: tuple[Version, ...]

    def explain(self) -> str:
        lines = [f"cannot satisfy requirements on {self.package!r}:"]
        for requirement in self.requirements:
            constraint = str(requirement.specifiers) or "any version"
            lines.append(f"  - {constraint} (required by {requirement.required_by})")
        versions = ", ".join(str(version) for version in self.available) or "none"
        lines.append(f"  available versions: {versions}")
        return "\n".join(lines)


class ResolutionError(Exception):
    """Raised by :func:`resolve` when the constraints are unsatisfiable."""

    def __init__(self, conflict: Conflict) -> None:
        super().__init__(conflict.explain())
        self.conflict = conflict


_Candidate = tuple[Version, dict[str, SpecifierSet]]
_Constraints = dict[str, tuple[Requirement, ...]]


class _Search:
    """Depth-first backtracking search remembering the deepest conflict seen."""

    def __init__(self, catalog: dict[str, list[_Candidate]]) -> None:
        self._catalog = catalog
        self.conflict: Conflict | None = None
        self._conflict_depth = -1

    def solve(self, pinned: dict[str, Version], constraints: _Constraints) -> dict[str, Version] | None:
        open_names = sorted(name for name in constraints if name not in pinned)
        if not open_names:
            return pinned
        options = {name: self._candidates(name, constraints[name]) for name in open_names}
        # Most-constrained first keeps the search small; the name breaks ties.
        name = min(open_names, key=lambda item: (len(options[item]), item))
        if not options[name]:
            self._record(name, constraints[name], len(pinned))
            return None
        for version, deps in options[name]:
            label = f"{name}=={version}"
            merged = dict(constraints)
            for dep, specifiers in sorted(deps.items()):
                merged[dep] = merged.get(dep, ()) + (Requirement(specifiers, label),)
            broken = [
                dep
                for dep in sorted(deps)
                if dep in pinned and not all(req.specifiers.contains(pinned[dep]) for req in merged[dep])
            ]
            if broken:
                self._record(broken[0], merged[broken[0]], len(pinned) + 1)
                continue
            result = self.solve({**pinned, name: version}, merged)
            if result is not None:
                return result
        return None

    def _candidates(self, name: str, requirements: tuple[Requirement, ...]) -> list[_Candidate]:
        return [
            (version, deps)
            for version, deps in self._catalog.get(name, [])
            if all(req.specifiers.contains(version) for req in requirements)
        ]

    def _record(self, name: str, requirements: tuple[Requirement, ...], depth: int) -> None:
        if depth > self._conflict_depth:
            available = tuple(version for version, _ in self._catalog.get(name, []))
            self.conflict = Conflict(name, requirements, available)
            self._conflict_depth = depth


def _build_catalog(index: PackageIndex) -> dict[str, list[_Candidate]]:
    catalog: dict[str, list[_Candidate]] = {}
    for name, releases in index.items():
        entries = catalog.setdefault(canonicalize_name(name), [])
        for version, deps in releases.items():
            parsed_deps = {canonicalize_name(dep): SpecifierSet.parse(spec) for dep, spec in deps.items()}
            entries.append((Version.parse(version), parsed_deps))
    for entries in catalog.values():
        entries.sort(key=lambda entry: entry[0], reverse=True)
    return catalog


def resolve(requirements: Mapping[str, str], index: PackageIndex) -> dict[str, Version]:
    """Pick the highest compatible version of every transitively required package.

    ``requirements`` maps root package names to specifier strings (``""`` for
    any version).  Returns ``{canonical name: version}`` sorted by name, or
    raises :class:`ResolutionError` describing the deepest conflict found.
    """
    constraints: _Constraints = {}
    for name, spec in sorted(requirements.items()):
        key = canonicalize_name(name)
        constraints[key] = constraints.get(key, ()) + (Requirement(SpecifierSet.parse(spec), ROOT),)
    search = _Search(_build_catalog(index))
    result = search.solve({}, constraints)
    if result is None:
        assert search.conflict is not None
        raise ResolutionError(search.conflict)
    return dict(sorted(result.items()))
