"""Deterministic PEP 440 version constraints and backtracking resolution.

The module provides three layers, all built on the standard library:

* :class:`Version` parses and orders PEP 440 versions (epochs, release
  segments, ``a``/``b``/``rc`` pre-releases, post-releases, dev-releases and
  local labels).
* :class:`Specifier` and :class:`SpecifierSet` evaluate the ``==``, ``!=``,
  ``>=``, ``<=``, ``>``, ``<`` and ``~=`` operators, including ``==X.*``
  prefix matches.  Pre-releases only match when allowed explicitly or when a
  clause itself names a pre-release, as PEP 440 requires.
* :func:`resolve` performs a depth-first backtracking search over a package
  index, always trying the highest compatible version first and visiting
  packages in name order so results are reproducible.  When no assignment
  exists it raises :class:`ResolutionError` listing every conflict found.
"""

from __future__ import annotations

import functools
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field

__all__ = [
    "Conflict",
    "InvalidSpecifier",
    "InvalidVersion",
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
    (?:[-_.]?(?P<pre_l>alpha|beta|preview|pre|rc|a|b|c)[-_.]?(?P<pre_n>\d+)?)?
    (?:-(?P<post_n1>\d+)|[-_.]?(?P<post_l>post|rev|r)[-_.]?(?P<post_n2>\d+)?)?
    (?:[-_.]?(?P<dev_l>dev)[-_.]?(?P<dev_n>\d+)?)?
    (?:\+(?P<local>[a-z0-9]+(?:[-_.][a-z0-9]+)*))?
    \s*$
    """,
    re.VERBOSE | re.IGNORECASE,
)
_PRE_ALIASES = {"alpha": "a", "beta": "b", "c": "rc", "pre": "rc", "preview": "rc"}
_PRE_RANK = {"a": 0, "b": 1, "rc": 2}
_SPECIFIER_RE = re.compile(r"^\s*(?P<op>~=|==|!=|<=|>=|<|>)\s*(?P<version>[^\s,;]+)\s*$")
_NAME_SEPARATOR_RE = re.compile(r"[-_.]+")


class InvalidVersion(ValueError):
    """Raised when a string is not a valid PEP 440 version."""


class InvalidSpecifier(ValueError):
    """Raised when a version constraint clause cannot be parsed."""


def normalize_name(name: str) -> str:
    """Return the PEP 503 normalised form of a project name."""
    return _NAME_SEPARATOR_RE.sub("-", name.strip()).lower()


@functools.total_ordering
@dataclass(frozen=True, eq=False)
class Version:
    """A parsed PEP 440 version ordered by the specification's rules."""

    epoch: int
    release: tuple[int, ...]
    pre: tuple[str, int] | None = None
    post: int | None = None
    dev: int | None = None
    local: tuple[int | str, ...] = ()

    @classmethod
    def parse(cls, text: str) -> Version:
        match = _VERSION_RE.match(text)
        if match is None:
            raise InvalidVersion(f"invalid version: {text!r}")
        pre = None
        if match["pre_l"]:
            label = match["pre_l"].lower()
            pre = (_PRE_ALIASES.get(label, label), int(match["pre_n"] or 0))
        post = None
        if match["post_n1"] is not None:
            post = int(match["post_n1"])
        elif match["post_l"]:
            post = int(match["post_n2"] or 0)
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
            dev=int(match["dev_n"] or 0) if match["dev_l"] else None,
            local=local,
        )

    @property
    def is_prerelease(self) -> bool:
        return self.pre is not None or self.dev is not None

    @property
    def public(self) -> Version:
        """The version without its local label."""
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
            pre_key: tuple = (1, _PRE_RANK[self.pre[0]], self.pre[1])
        elif self.post is None and self.dev is not None:
            pre_key = (0,)  # 1.0.dev0 sorts before 1.0a0
        else:
            pre_key = (2,)
        post_key = (0,) if self.post is None else (1, self.post)
        dev_key = (1,) if self.dev is None else (0, self.dev)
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


def _release_prefix_matches(version: Version, prefix: Version) -> bool:
    if version.epoch != prefix.epoch:
        return False
    padded = version.release + (0,) * max(0, len(prefix.release) - len(version.release))
    return padded[: len(prefix.release)] == prefix.release


@dataclass(frozen=True)
class Specifier:
    """A single ``<operator><version>`` clause such as ``~=1.4.2``."""

    operator: str
    version: str

    @classmethod
    def parse(cls, text: str) -> Specifier:
        match = _SPECIFIER_RE.match(text)
        if match is None:
            raise InvalidSpecifier(f"invalid specifier: {text!r}")
        spec = cls(match["op"], match["version"])
        spec._validate()
        return spec

    @property
    def is_wildcard(self) -> bool:
        return self.version.endswith(".*")

    @property
    def target(self) -> Version:
        return Version.parse(self.version[:-2] if self.is_wildcard else self.version)

    def _validate(self) -> None:
        try:
            target = self.target
        except InvalidVersion as exc:
            raise InvalidSpecifier(f"invalid specifier: {self}") from exc
        if self.is_wildcard and self.operator not in ("==", "!="):
            raise InvalidSpecifier(f"wildcards are only allowed with == and !=: {self}")
        if self.operator == "~=" and len(target.release) < 2:
            raise InvalidSpecifier(f"~= needs at least two release segments: {self}")

    def contains(self, version: Version) -> bool:
        target = self.target
        op = self.operator
        if op in ("==", "!="):
            if self.is_wildcard:
                matched = _release_prefix_matches(version, target)
            elif target.local:
                matched = version == target
            else:
                matched = version.public == target
            return matched if op == "==" else not matched
        candidate = version.public
        if op == ">=":
            return candidate >= target
        if op == "<=":
            return candidate <= target
        if op == ">":
            # ``>1.0`` must not admit post-releases of 1.0 itself.
            if candidate <= target:
                return False
            return target.post is not None or candidate.base != target.base
        if op == "<":
            # ``<2.0`` must not admit pre-releases of 2.0 itself.
            if candidate >= target:
                return False
            return target.is_prerelease or not candidate.is_prerelease or candidate.base != target.base
        # Compatible release: ``~=X.Y.Z`` means ``>=X.Y.Z, ==X.Y.*``.
        prefix = Version(target.epoch, target.release[:-1])
        return candidate >= target and _release_prefix_matches(candidate, prefix)

    def __str__(self) -> str:
        return f"{self.operator}{self.version}"


@dataclass(frozen=True)
class SpecifierSet:
    """Comma-separated clauses that must all hold; empty means any version."""

    specifiers: tuple[Specifier, ...] = ()

    @classmethod
    def parse(cls, text: str) -> SpecifierSet:
        clauses = [part for part in text.split(",") if part.strip()]
        return cls(tuple(Specifier.parse(part) for part in clauses))

    def contains(self, version: Version, prereleases: bool = False) -> bool:
        if version.is_prerelease and not prereleases:
            if not any(spec.target.is_prerelease for spec in self.specifiers):
                return False
        return all(spec.contains(version) for spec in self.specifiers)

    def __and__(self, other: SpecifierSet) -> SpecifierSet:
        return SpecifierSet(self.specifiers + other.specifiers)

    def __str__(self) -> str:
        return ",".join(str(spec) for spec in self.specifiers)


@dataclass(frozen=True)
class Conflict:
    """A package whose accumulated requirements no available version meets."""

    package: str
    requirements: tuple[tuple[str, str], ...]
    available: tuple[str, ...]

    def explain(self) -> str:
        wanted = ", ".join(f"{spec or 'any version'} (required by {source})" for source, spec in self.requirements)
        available = ", ".join(self.available) or "none"
        return f"no version of {self.package} satisfies {wanted}; available: {available}"


class ResolutionError(Exception):
    """Raised when the requirements cannot be satisfied together."""

    def __init__(self, conflicts: Iterable[Conflict]) -> None:
        self.conflicts = tuple(conflicts)
        lines = ["unable to resolve dependencies:"]
        lines += [f"  - {conflict.explain()}" for conflict in self.conflicts]
        super().__init__("\n".join(lines))


_ROOT = "<root>"


@dataclass
class _Search:
    index: dict[str, dict[Version, dict[str, SpecifierSet]]]
    prereleases: bool
    conflicts: list[Conflict] = field(default_factory=list)

    def record(self, package: str, requirements: list[tuple[str, SpecifierSet]]) -> None:
        conflict = Conflict(
            package=package,
            requirements=tuple(sorted({(source, str(spec)) for source, spec in requirements})),
            available=tuple(str(v) for v in sorted(self.index.get(package, {}), reverse=True)),
        )
        if conflict not in self.conflicts:
            self.conflicts.append(conflict)

    def solve(
        self,
        requirements: dict[str, list[tuple[str, SpecifierSet]]],
        pins: dict[str, Version],
    ) -> dict[str, Version] | None:
        pending = sorted(name for name in requirements if name not in pins)
        if not pending:
            return pins
        name = pending[0]
        constraints = requirements[name]
        candidates = [
            version
            for version in sorted(self.index.get(name, {}), reverse=True)
            if all(spec.contains(version, self.prereleases) for _, spec in constraints)
        ]
        if not candidates:
            self.record(name, constraints)
            return None
        for version in candidates:
            source = f"{name} {version}"
            extended = {key: list(value) for key, value in requirements.items()}
            consistent = True
            for dep, spec in sorted(self.index[name][version].items()):
                extended.setdefault(dep, []).append((source, spec))
                pinned = pins.get(dep)
                if pinned is not None and not spec.contains(pinned, self.prereleases):
                    self.record(dep, extended[dep] + [(f"pinned {dep}", SpecifierSet.parse(f"=={pinned}"))])
                    consistent = False
            if not consistent:
                continue
            result = self.solve(extended, {**pins, name: version})
            if result is not None:
                return result
        return None


def resolve(
    requirements: Mapping[str, str],
    index: Mapping[str, Mapping[str, Mapping[str, str]]],
    *,
    prereleases: bool = False,
) -> dict[str, Version]:
    """Pick one version per package satisfying all transitive constraints.

    ``requirements`` maps root package names to specifier strings (``""`` for
    any version).  ``index`` maps each package name to its available version
    strings, each mapped to that release's own ``{dependency: specifier}``.
    The highest compatible version is preferred at every step; earlier
    choices are revisited when they lead to a conflict.  The result is
    ordered by normalised package name.
    """
    parsed_index = {
        normalize_name(name): {
            Version.parse(version): {normalize_name(dep): SpecifierSet.parse(spec) for dep, spec in deps.items()}
            for version, deps in versions.items()
        }
        for name, versions in index.items()
    }
    roots: dict[str, list[tuple[str, SpecifierSet]]] = {}
    for name, spec in requirements.items():
        roots.setdefault(normalize_name(name), []).append((_ROOT, SpecifierSet.parse(spec)))
    search = _Search(parsed_index, prereleases)
    result = search.solve(roots, {})
    if result is None:
        raise ResolutionError(search.conflicts)
    return dict(sorted(result.items()))
