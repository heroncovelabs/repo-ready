"""PEP 440 version parsing, constraint evaluation and backtracking resolution.

Only the Python standard library is used.  The module provides three layers:

* :class:`Version` parses and totally orders PEP 440 versions (epoch, release,
  pre-, post- and dev-releases and local labels).
* :class:`Specifier` and :class:`SpecifierSet` evaluate the ``==``, ``!=``,
  ``>=``, ``<=``, ``>``, ``<`` and ``~=`` operators, including ``==X.*``
  prefix matching.  Pre-releases are excluded unless a clause names one.
* :func:`resolve` selects the highest compatible version of every package
  reachable from the root requirements, backtracking when a choice leads to a
  dead end, and raises :class:`ResolutionError` explaining the conflict when
  no assignment exists.

Package names are normalised per PEP 503 throughout.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from functools import total_ordering

__all__ = [
    "Conflict",
    "InvalidSpecifier",
    "InvalidVersion",
    "PackageIndex",
    "ResolutionError",
    "Specifier",
    "SpecifierSet",
    "Version",
    "normalize_name",
    "parse_requirement",
    "resolve",
]

PackageIndex = Mapping[str, Mapping[str, Mapping[str, str]]]
"""``{package: {version: {dependency: specifier}}}`` describing available releases."""

_VERSION_RE = re.compile(
    r"""
    v?
    (?:(?P<epoch>\d+)!)?
    (?P<release>\d+(?:\.\d+)*)
    (?:[-_.]?(?P<pre_tag>alpha|beta|preview|pre|rc|a|b|c)[-_.]?(?P<pre_num>\d*))?
    (?:-(?P<post_implicit>\d+)|[-_.]?(?:post|rev|r)[-_.]?(?P<post_num>\d*))?
    (?:[-_.]?dev[-_.]?(?P<dev_num>\d*))?
    (?:\+(?P<local>[a-z0-9]+(?:[-_.][a-z0-9]+)*))?
    """,
    re.VERBOSE,
)
_PRE_TAGS = {"a": "a", "alpha": "a", "b": "b", "beta": "b", "rc": "rc", "c": "rc", "pre": "rc", "preview": "rc"}
_PRE_ORDER = {"a": 0, "b": 1, "rc": 2}
_SPECIFIER_RE = re.compile(r"(?P<op>~=|==|!=|<=|>=|<|>)\s*(?P<version>[^\s,]+)")
_REQUIREMENT_RE = re.compile(r"(?P<name>[A-Za-z0-9](?:[A-Za-z0-9._-]*[A-Za-z0-9])?)\s*(?P<spec>.*)")
_NAME_SEPARATOR_RE = re.compile(r"[-_.]+")


class InvalidVersion(ValueError):
    """Raised when a string is not a valid PEP 440 version."""


class InvalidSpecifier(ValueError):
    """Raised when a version constraint cannot be parsed."""


def normalize_name(name: str) -> str:
    """Return the PEP 503 normalised form of a project name."""
    return _NAME_SEPARATOR_RE.sub("-", name.strip()).lower()


@total_ordering
@dataclass(frozen=True, eq=False)
class Version:
    """A parsed PEP 440 version with PEP 440 ordering and equality."""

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
        if match["pre_tag"]:
            pre = (_PRE_TAGS[match["pre_tag"]], int(match["pre_num"] or 0))
        post = None
        if match["post_implicit"]:
            post = int(match["post_implicit"])
        elif match["post_num"] is not None:
            post = int(match["post_num"] or 0)
        dev = int(match["dev_num"] or 0) if match["dev_num"] is not None else None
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
        """The epoch and release segments only."""
        return Version(self.epoch, self.release)

    def _key(self) -> tuple:
        release = list(self.release)
        while len(release) > 1 and release[-1] == 0:
            release.pop()
        if self.pre is not None:
            pre_key = (_PRE_ORDER[self.pre[0]], self.pre[1])
        elif self.post is None and self.dev is not None:
            pre_key = (-1, 0)  # X.devN sorts before X.aN
        else:
            pre_key = (len(_PRE_ORDER), 0)
        post_key = -1 if self.post is None else self.post
        dev_key = (1, 0) if self.dev is None else (0, self.dev)
        if self.local is None:
            local_key: tuple = ()
        else:
            # Numeric local segments sort after alphanumeric ones.
            local_key = tuple((1, part, "") if isinstance(part, int) else (0, 0, part) for part in self.local)
        return (self.epoch, tuple(release), pre_key, post_key, dev_key, local_key)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Version):
            return NotImplemented
        return self._key() == other._key()

    def __lt__(self, other: Version) -> bool:
        if not isinstance(other, Version):
            return NotImplemented
        return self._key() < other._key()

    def __hash__(self) -> int:
        return hash(self._key())

    def __str__(self) -> str:
        text = f"{self.epoch}!" if self.epoch else ""
        text += ".".join(str(part) for part in self.release)
        if self.pre is not None:
            text += f"{self.pre[0]}{self.pre[1]}"
        if self.post is not None:
            text += f".post{self.post}"
        if self.dev is not None:
            text += f".dev{self.dev}"
        if self.local is not None:
            text += "+" + ".".join(str(part) for part in self.local)
        return text


def _release_prefix_matches(version: Version, prefix: Version) -> bool:
    """Whether ``version`` matches the ``==prefix.*`` wildcard."""
    if version.epoch != prefix.epoch:
        return False
    width = len(prefix.release)
    padded = version.release + (0,) * max(0, width - len(version.release))
    return padded[:width] == prefix.release


@dataclass(frozen=True)
class Specifier:
    """A single ``<operator><version>`` clause such as ``~=1.4.2``."""

    operator: str
    version: Version
    wildcard: bool = False

    @classmethod
    def parse(cls, text: str) -> Specifier:
        match = _SPECIFIER_RE.fullmatch(text.strip())
        if match is None:
            raise InvalidSpecifier(f"invalid specifier: {text!r}")
        operator, raw_version = match["op"], match["version"]
        wildcard = raw_version.endswith(".*")
        if wildcard:
            if operator not in ("==", "!="):
                raise InvalidSpecifier(f"wildcard only allowed with == or !=: {text!r}")
            raw_version = raw_version[:-2]
        try:
            version = Version.parse(raw_version)
        except InvalidVersion as exc:
            raise InvalidSpecifier(f"invalid specifier: {text!r}") from exc
        if operator == "~=" and len(version.release) < 2:
            raise InvalidSpecifier(f"~= requires at least two release segments: {text!r}")
        if version.local is not None and operator not in ("==", "!="):
            raise InvalidSpecifier(f"local versions only allowed with == or !=: {text!r}")
        return cls(operator, version, wildcard)

    def contains(self, version: Version) -> bool:
        """Evaluate this clause against ``version`` (ignoring pre-release policy)."""
        spec = self.version
        if self.operator == "==":
            return self._equals(version)
        if self.operator == "!=":
            return not self._equals(version)
        if self.operator == "~=":
            prefix = Version(spec.epoch, spec.release[:-1])
            return version >= spec and _release_prefix_matches(version, prefix)
        if self.operator == ">=":
            return version.public >= spec
        if self.operator == "<=":
            return version.public <= spec
        if self.operator == ">":
            if version.public <= spec:
                return False
            # >1.7 excludes 1.7.post1 unless the clause itself is a post-release.
            return spec.post is not None or version.base != spec.base or version.post is None
        # "<": <1.7 excludes 1.7rc1 unless the clause itself is a pre-release.
        if version.public >= spec:
            return False
        return spec.is_prerelease or version.base != spec.base or not version.is_prerelease

    def _equals(self, version: Version) -> bool:
        if self.wildcard:
            return _release_prefix_matches(version, self.version)
        if self.version.local is None:
            return version.public == self.version
        return version == self.version

    def __str__(self) -> str:
        return f"{self.operator}{self.version}{'.*' if self.wildcard else ''}"


@dataclass(frozen=True)
class SpecifierSet:
    """A comma separated conjunction of :class:`Specifier` clauses."""

    specifiers: tuple[Specifier, ...] = ()

    @classmethod
    def parse(cls, text: str) -> SpecifierSet:
        parts = [part for part in (chunk.strip() for chunk in text.split(",")) if part]
        return cls(tuple(Specifier.parse(part) for part in parts))

    @property
    def allows_prereleases(self) -> bool:
        return any(spec.version.is_prerelease for spec in self.specifiers)

    def contains(self, version: Version, prereleases: bool | None = None) -> bool:
        """Whether ``version`` satisfies every clause.

        Pre-releases are rejected unless ``prereleases`` is true or, when it is
        ``None``, one of the clauses names a pre-release.
        """
        allow_pre = self.allows_prereleases if prereleases is None else prereleases
        if version.is_prerelease and not allow_pre:
            return False
        return all(spec.contains(version) for spec in self.specifiers)

    def __str__(self) -> str:
        return ",".join(str(spec) for spec in self.specifiers)


def parse_requirement(text: str) -> tuple[str, SpecifierSet]:
    """Split ``"name<specifiers>"`` into a normalised name and its constraints."""
    match = _REQUIREMENT_RE.fullmatch(text.strip())
    if match is None:
        raise InvalidSpecifier(f"invalid requirement: {text!r}")
    return normalize_name(match["name"]), SpecifierSet.parse(match["spec"])


@dataclass(frozen=True)
class _Constraint:
    specifiers: SpecifierSet
    required_by: str  # "<root>" or "name version"

    def describe(self, package: str) -> str:
        return f"{self.required_by} requires {package}{str(self.specifiers) or ' (any version)'}"


@dataclass(frozen=True)
class Conflict:
    """The constraints on ``package`` that no available version satisfies."""

    package: str
    constraints: tuple[str, ...]
    available: tuple[str, ...]
    pinned: str | None = None

    def explain(self) -> str:
        lines = [f"cannot resolve {self.package!r}: no version satisfies all constraints"]
        lines += [f"  - {constraint}" for constraint in self.constraints]
        if self.pinned is not None:
            lines.append(f"  already selected: {self.package} {self.pinned}")
        lines.append(f"  available versions: {', '.join(self.available) or 'none'}")
        return "\n".join(lines)


class ResolutionError(Exception):
    """Raised by :func:`resolve` when the requirements are unsatisfiable."""

    def __init__(self, conflict: Conflict) -> None:
        super().__init__(conflict.explain())
        self.conflict = conflict


_ROOT = "<root>"


@dataclass
class _Resolver:
    index: dict[str, dict[Version, dict[str, SpecifierSet]]]
    prereleases: bool | None
    first_conflict: Conflict | None = None

    def candidates(self, name: str, constraints: list[_Constraint]) -> list[Version]:
        versions = sorted(self.index.get(name, {}), reverse=True)
        return [
            version
            for version in versions
            if all(c.specifiers.contains(version, self.prereleases) for c in constraints)
        ]

    def record_conflict(self, name: str, constraints: list[_Constraint], pinned: Version | None = None) -> None:
        if self.first_conflict is not None:
            return
        self.first_conflict = Conflict(
            package=name,
            constraints=tuple(sorted(c.describe(name) for c in constraints)),
            available=tuple(str(v) for v in sorted(self.index.get(name, {}))),
            pinned=None if pinned is None else str(pinned),
        )

    def solve(
        self, pins: dict[str, Version], constraints: dict[str, list[_Constraint]]
    ) -> dict[str, Version] | None:
        pending = sorted(name for name in constraints if name not in pins)
        if not pending:
            return pins
        name = pending[0]
        candidates = self.candidates(name, constraints[name])
        if not candidates:
            self.record_conflict(name, constraints[name])
            return None
        for version in candidates:
            extended = self.extend(name, version, pins, constraints)
            if extended is None:
                continue
            result = self.solve({**pins, name: version}, extended)
            if result is not None:
                return result
        return None

    def extend(
        self,
        name: str,
        version: Version,
        pins: dict[str, Version],
        constraints: dict[str, list[_Constraint]],
    ) -> dict[str, list[_Constraint]] | None:
        """Add the dependencies of ``name==version``; ``None`` if they clash with a pin."""
        selected = {**pins, name: version}
        extended = {key: list(value) for key, value in constraints.items()}
        for dep, specifiers in sorted(self.index[name][version].items()):
            extended.setdefault(dep, []).append(_Constraint(specifiers, f"{name} {version}"))
            pinned = selected.get(dep)
            if pinned is not None and not specifiers.contains(pinned, True):
                self.record_conflict(dep, extended[dep], pinned)
                return None
        return extended


def resolve(
    requirements: Mapping[str, str] | list[str],
    index: PackageIndex,
    *,
    prereleases: bool | None = None,
) -> dict[str, Version]:
    """Pick the highest compatible version of every transitively required package.

    ``requirements`` is either ``{name: specifier}`` or a list of requirement
    strings such as ``"requests>=2,<3"``.  ``index`` maps each package to its
    available versions and their dependency specifiers.  Packages are decided
    in name order and versions are tried newest first, so the outcome is
    deterministic.  Returns ``{normalised name: Version}`` sorted by name.

    Raises :class:`ResolutionError` describing the first conflict met when no
    consistent assignment exists.
    """
    parsed_index = {
        normalize_name(name): {
            Version.parse(version): {
                normalize_name(dep): SpecifierSet.parse(spec) for dep, spec in deps.items()
            }
            for version, deps in versions.items()
        }
        for name, versions in index.items()
    }
    if isinstance(requirements, Mapping):
        roots = [(normalize_name(name), SpecifierSet.parse(spec)) for name, spec in requirements.items()]
    else:
        roots = [parse_requirement(text) for text in requirements]
    constraints: dict[str, list[_Constraint]] = {}
    for name, specifiers in roots:
        constraints.setdefault(name, []).append(_Constraint(specifiers, _ROOT))

    resolver = _Resolver(parsed_index, prereleases)
    result = resolver.solve({}, constraints)
    if result is None:
        assert resolver.first_conflict is not None
        raise ResolutionError(resolver.first_conflict)
    return dict(sorted(result.items()))
