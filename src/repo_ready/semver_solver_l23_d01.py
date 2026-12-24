"""PEP 440 version parsing, specifier matching and backtracking dependency resolution.

``Version.parse`` accepts PEP 440 versions (epoch, release, pre-, post- and
dev-releases, local labels) including the usual spelling variants and orders
them as PEP 440 prescribes.  ``Specifier`` evaluates one clause (``==``,
``!=``, ``>=``, ``<=``, ``>``, ``<``, ``~=``; ``==``/``!=`` also accept a
trailing ``.*``) and ``SpecifierSet`` a comma-separated conjunction of them.
Pre-releases only match when a specifier opts in by naming one, or when
explicitly allowed.

``resolve`` selects the highest compatible version of every package reachable
from the root requirements in an in-memory index, backtracking over earlier
choices when a later package cannot be satisfied.  Packages are visited in
name order, so the result depends only on the inputs.  When no assignment
exists a ``ResolutionError`` names the package, every constraint on it with
the package that imposed it, and the versions that were available.

Only the standard library is used.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass, replace
from functools import total_ordering

ROOT = "<root>"

_VERSION_RE = re.compile(
    r"""
    ^\s*v?
    (?:(?P<epoch>[0-9]+)!)?
    (?P<release>[0-9]+(?:\.[0-9]+)*)
    (?P<pre>[-_.]?(?P<pre_l>alpha|a|beta|b|preview|pre|c|rc)[-_.]?(?P<pre_n>[0-9]+)?)?
    (?P<post>-(?P<post_n1>[0-9]+)|[-_.]?(?P<post_l>post|rev|r)[-_.]?(?P<post_n2>[0-9]+)?)?
    (?P<dev>[-_.]?dev[-_.]?(?P<dev_n>[0-9]+)?)?
    (?:\+(?P<local>[a-z0-9]+(?:[-_.][a-z0-9]+)*))?
    \s*$
    """,
    re.VERBOSE | re.IGNORECASE | re.ASCII,
)
_PRE_ALIASES = {"a": "a", "alpha": "a", "b": "b", "beta": "b", "c": "rc", "pre": "rc", "preview": "rc", "rc": "rc"}
_PRE_RANK = {"a": 0, "b": 1, "rc": 2}

_SPECIFIER_RE = re.compile(r"^\s*(~=|==|!=|<=|>=|<|>)\s*([^\s,;]+)\s*$")
# Operators whose pre-release version opts the whole set into pre-releases.
_PRERELEASE_OPT_IN = frozenset({"==", ">=", "<=", ">", "<", "~="})


def canonicalize_name(name: str) -> str:
    """Return the PEP 503 normalised form of a project name."""
    return re.sub(r"[-_.]+", "-", name.strip()).lower()


@total_ordering
@dataclass(frozen=True, eq=False)
class Version:
    """A parsed PEP 440 version; equality and ordering follow PEP 440."""

    epoch: int
    release: tuple[int, ...]
    pre: tuple[str, int] | None = None
    post: int | None = None
    dev: int | None = None
    local: tuple[str, ...] = ()

    @classmethod
    def parse(cls, text: str) -> Version:
        """Parse ``text``; raises ``ValueError`` if it is not a PEP 440 version."""
        match = _VERSION_RE.match(text)
        if match is None:
            raise ValueError(f"invalid version: {text!r}")
        pre = None
        if match["pre_l"]:
            pre = (_PRE_ALIASES[match["pre_l"].lower()], int(match["pre_n"] or 0))
        post = None
        if match["post"]:
            post = int(match["post_n1"] or match["post_n2"] or 0)
        dev = int(match["dev_n"] or 0) if match["dev"] else None
        local = tuple(re.split(r"[-_.]", match["local"].lower())) if match["local"] else ()
        release = tuple(int(part) for part in match["release"].split("."))
        return cls(int(match["epoch"] or 0), release, pre, post, dev, local)

    @property
    def is_prerelease(self) -> bool:
        return self.pre is not None or self.dev is not None

    @property
    def is_postrelease(self) -> bool:
        return self.post is not None

    @property
    def public(self) -> Version:
        """This version without its local label."""
        return replace(self, local=())

    @property
    def base(self) -> Version:
        """The epoch and release segments only."""
        return Version(self.epoch, self.release)

    @property
    def _key(self) -> tuple:
        release = list(self.release)
        while release and release[-1] == 0:
            release.pop()
        if self.pre is not None:
            pre_key: tuple = (1, _PRE_RANK[self.pre[0]], self.pre[1])
        elif self.post is None and self.dev is not None:
            pre_key = (0,)  # 1.0.dev0 sorts before 1.0a0
        else:
            pre_key = (2,)
        post_key = (0,) if self.post is None else (1, self.post)
        dev_key = (1,) if self.dev is None else (0, self.dev)
        local_key = tuple((1, int(part), "") if part.isdigit() else (0, 0, part) for part in self.local)
        return (self.epoch, tuple(release), pre_key, post_key, dev_key, local_key)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Version):
            return NotImplemented
        return self._key == other._key

    def __lt__(self, other: Version) -> bool:
        if not isinstance(other, Version):
            return NotImplemented
        return self._key < other._key

    def __hash__(self) -> int:
        return hash(self._key)

    def __str__(self) -> str:
        parts = [f"{self.epoch}!" if self.epoch else "", ".".join(map(str, self.release))]
        if self.pre is not None:
            parts.append(f"{self.pre[0]}{self.pre[1]}")
        if self.post is not None:
            parts.append(f".post{self.post}")
        if self.dev is not None:
            parts.append(f".dev{self.dev}")
        if self.local:
            parts.append("+" + ".".join(self.local))
        return "".join(parts)


def _has_release_prefix(version: Version, epoch: int, prefix: tuple[int, ...]) -> bool:
    release = version.release + (0,) * (len(prefix) - len(version.release))
    return version.epoch == epoch and release[: len(prefix)] == prefix


@dataclass(frozen=True)
class Specifier:
    """A single version clause such as ``>=1.2`` or ``==1.4.*``."""

    operator: str
    target: Version
    wildcard: bool = False

    @classmethod
    def parse(cls, text: str) -> Specifier:
        """Parse one clause; raises ``ValueError`` for malformed or disallowed forms."""
        match = _SPECIFIER_RE.match(text)
        if match is None:
            raise ValueError(f"invalid specifier: {text!r}")
        operator, raw = match.groups()
        wildcard = raw.endswith(".*")
        target = Version.parse(raw[:-2] if wildcard else raw)
        if wildcard and (operator not in ("==", "!=") or target != target.base or target.local):
            raise ValueError(f"wildcard needs == or != and a release prefix: {text!r}")
        if target.local and operator not in ("==", "!="):
            raise ValueError(f"local versions are only allowed with == and !=: {text!r}")
        if operator == "~=" and len(target.release) < 2:
            raise ValueError(f"~= needs at least two release segments: {text!r}")
        return cls(operator, target, wildcard)

    def contains(self, version: Version) -> bool:
        """Return whether ``version`` satisfies this clause (pre-release policy aside)."""
        operator, target = self.operator, self.target
        if operator == "==":
            return self._matches(version)
        if operator == "!=":
            return not self._matches(version)
        public = version.public
        if operator == ">=":
            return public >= target
        if operator == "<=":
            return public <= target
        if operator == ">":
            # >V excludes post-releases of V unless V is itself a post-release.
            post_of_target = version.is_postrelease and not target.is_postrelease and version.base == target.base
            return public > target and not post_of_target
        if operator == "<":
            # <V excludes pre-releases of V unless V is itself a pre-release.
            pre_of_target = version.is_prerelease and not target.is_prerelease and version.base == target.base
            return public < target and not pre_of_target
        # ~=X.Y.Z means >=X.Y.Z together with ==X.Y.*
        return public >= target and _has_release_prefix(version, target.epoch, target.release[:-1])

    def _matches(self, version: Version) -> bool:
        if self.wildcard:
            return _has_release_prefix(version, self.target.epoch, self.target.release)
        if self.target.local:
            return version == self.target
        return version.public == self.target

    def __str__(self) -> str:
        return f"{self.operator}{self.target}{'.*' if self.wildcard else ''}"


@dataclass(frozen=True)
class SpecifierSet:
    """A conjunction of specifiers; the empty set matches every final release."""

    specifiers: tuple[Specifier, ...] = ()

    @classmethod
    def parse(cls, text: str) -> SpecifierSet:
        """Parse a comma-separated list of clauses such as ``>=1.0,!=1.3,<2``."""
        if not text.strip():
            return cls()
        return cls(tuple(Specifier.parse(clause) for clause in text.split(",")))

    def contains(self, version: Version, *, prereleases: bool | None = None) -> bool:
        """Return whether ``version`` satisfies every clause.

        Pre-releases are rejected unless ``prereleases`` is true or, when it is
        ``None``, some clause other than ``!=`` names a pre-release version.
        """
        if prereleases is None:
            prereleases = any(
                spec.operator in _PRERELEASE_OPT_IN and spec.target.is_prerelease for spec in self.specifiers
            )
        if version.is_prerelease and not prereleases:
            return False
        return all(spec.contains(version) for spec in self.specifiers)

    def __and__(self, other: SpecifierSet) -> SpecifierSet:
        return SpecifierSet(self.specifiers + other.specifiers)

    def __str__(self) -> str:
        return ",".join(str(spec) for spec in self.specifiers)


Constraint = tuple[str, SpecifierSet]  # (required by, specifier set)
Index = Mapping[str, Mapping[str, Mapping[str, str]]]


class ResolutionError(Exception):
    """Raised when no assignment of versions satisfies every constraint."""

    def __init__(
        self,
        package: str,
        constraints: tuple[Constraint, ...],
        available: tuple[Version, ...],
        selected: Version | None = None,
    ) -> None:
        self.package = package
        self.constraints = tuple((source, str(spec)) for source, spec in constraints)
        self.available = tuple(str(version) for version in available)
        self.selected = None if selected is None else str(selected)
        if selected is None:
            headline = f"cannot resolve {package!r}: no version satisfies all constraints"
        else:
            headline = f"cannot resolve {package!r}: selected version {selected} violates a constraint"
        lines = [headline]
        for source, spec in self.constraints:
            lines.append(f"  {package}{spec or ' (any version)'} required by {source}")
        lines.append(f"  available versions: {', '.join(self.available) or 'none'}")
        super().__init__("\n".join(lines))


Release = tuple[Version, tuple[tuple[str, SpecifierSet], ...]]


def _build_catalog(index: Index) -> dict[str, tuple[Release, ...]]:
    catalog: dict[str, tuple[Release, ...]] = {}
    for name, releases in index.items():
        parsed: dict[Version, tuple[tuple[str, SpecifierSet], ...]] = {}
        for raw_version, dependencies in releases.items():
            version = Version.parse(raw_version)
            if version in parsed:
                raise ValueError(f"duplicate version {raw_version!r} for package {name!r}")
            parsed[version] = tuple(
                sorted((canonicalize_name(dep), SpecifierSet.parse(spec)) for dep, spec in dependencies.items())
            )
        key = canonicalize_name(name)
        if key in catalog:
            raise ValueError(f"duplicate package {name!r} in index")
        catalog[key] = tuple(sorted(parsed.items(), reverse=True))
    return catalog


class _Resolver:
    def __init__(self, catalog: dict[str, tuple[Release, ...]], prereleases: bool | None) -> None:
        self.catalog = catalog
        self.prereleases = prereleases
        self.conflict: ResolutionError | None = None

    def satisfies(self, version: Version, constraints: tuple[Constraint, ...]) -> bool:
        combined = SpecifierSet()
        for _, spec in constraints:
            combined &= spec
        return combined.contains(version, prereleases=self.prereleases)

    def record(self, conflict: ResolutionError) -> None:
        if self.conflict is None:
            self.conflict = conflict

    def available(self, name: str) -> tuple[Version, ...]:
        return tuple(version for version, _ in self.catalog.get(name, ()))

    def solve(
        self, pinned: dict[str, Version], constraints: dict[str, tuple[Constraint, ...]]
    ) -> dict[str, Version] | None:
        pending = sorted(name for name in constraints if name not in pinned)
        if not pending:
            return pinned
        name = pending[0]
        candidates = [
            (version, deps)
            for version, deps in self.catalog.get(name, ())
            if self.satisfies(version, constraints[name])
        ]
        if not candidates:
            self.record(ResolutionError(name, constraints[name], self.available(name)))
        for version, deps in candidates:
            chosen = {**pinned, name: version}
            extended = dict(constraints)
            for dep, spec in deps:
                extended[dep] = extended.get(dep, ()) + ((f"{name}=={version}", spec),)
            clash = next(
                (dep for dep, _ in deps if dep in chosen and not self.satisfies(chosen[dep], extended[dep])),
                None,
            )
            if clash is not None:
                self.record(ResolutionError(clash, extended[clash], self.available(clash), chosen[clash]))
                continue
            result = self.solve(chosen, extended)
            if result is not None:
                return result
        return None


def resolve(requirements: Mapping[str, str], index: Index, *, allow_prereleases: bool = False) -> dict[str, Version]:
    """Resolve ``requirements`` against ``index`` and return the selected versions.

    ``requirements`` maps project names to specifier strings (``""`` for any
    version).  ``index`` maps each project name to its available versions and,
    for each version, the specifier strings of its own dependencies::

        {"app": {"1.0": {"lib": ">=2"}}, "lib": {"2.0": {}, "2.1": {}}}

    The highest version satisfying every accumulated constraint is tried first;
    when that leads to a dead end the next lower candidate is tried.  Returns
    a mapping from canonical name to ``Version`` sorted by name.  Raises
    ``ResolutionError`` describing the first conflict met when nothing works
    and ``ValueError`` for malformed versions or specifiers.
    """
    catalog = _build_catalog(index)
    constraints: dict[str, tuple[Constraint, ...]] = {}
    for name, spec in sorted(requirements.items()):
        key = canonicalize_name(name)
        constraints[key] = constraints.get(key, ()) + ((ROOT, SpecifierSet.parse(spec)),)
    resolver = _Resolver(catalog, True if allow_prereleases else None)
    result = resolver.solve({}, constraints)
    if result is None:
        assert resolver.conflict is not None
        raise resolver.conflict
    return dict(sorted(result.items()))
