"""Deterministic PEP 440 version parsing, constraint evaluation and resolution.

This module is stdlib-only and provides three layers:

* :class:`Version` parses PEP 440 versions (epoch, release, pre-, post-,
  dev-release and local segments) and orders them per the specification;
* :class:`Specifier` / :class:`SpecifierSet` evaluate the ``==``, ``!=``,
  ``>=``, ``<=``, ``>``, ``<`` and ``~=`` operators (including ``==X.*`` and
  ``!=X.*`` prefix matches);
* :func:`resolve` performs a backtracking resolution over a package index,
  always preferring the highest compatible version of each package and
  raising :class:`ResolutionConflict` with a readable explanation when the
  constraints cannot be satisfied.

The index passed to :func:`resolve` maps each package name to its available
versions, and each version to its own dependency constraints::

    {"app": {"1.0": {"lib": ">=2.0"}}, "lib": {"2.0": {}, "2.1": {}}}

Package names are normalised per PEP 503 so ``Foo_Bar`` and ``foo-bar`` refer
to the same project.  Resolution order is fully deterministic: packages are
visited alphabetically and candidates newest first.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from functools import total_ordering

__all__ = [
    "InvalidSpecifier",
    "InvalidVersion",
    "ResolutionConflict",
    "Specifier",
    "SpecifierSet",
    "Version",
    "normalize_name",
    "resolve",
]


class InvalidVersion(ValueError):
    """Raised when a string is not a valid PEP 440 version."""


class InvalidSpecifier(ValueError):
    """Raised when a string is not a valid version specifier."""


_VERSION_RE = re.compile(
    r"""
    ^\s*v?
    (?:(?P<epoch>\d+)!)?
    (?P<release>\d+(?:\.\d+)*)
    (?:[-_.]?(?P<pre_l>alpha|beta|preview|pre|rc|a|b|c)[-_.]?(?P<pre_n>\d+)?)?
    (?:(?:-(?P<post_n1>\d+))|(?:[-_.]?(?P<post_l>post|rev|r)[-_.]?(?P<post_n2>\d+)?))?
    (?:[-_.]?(?P<dev_l>dev)[-_.]?(?P<dev_n>\d+)?)?
    (?:\+(?P<local>[a-z0-9]+(?:[-_.][a-z0-9]+)*))?
    \s*$
    """,
    re.VERBOSE | re.IGNORECASE,
)
_PRE_ALIASES = {"alpha": "a", "beta": "b", "c": "rc", "pre": "rc", "preview": "rc"}
_PRE_ORDER = {"a": 0, "b": 1, "rc": 2}
_NAME_SEPARATOR_RE = re.compile(r"[-_.]+")
_SPEC_RE = re.compile(r"^\s*(?P<op>~=|===|==|!=|<=|>=|<|>)\s*(?P<version>[^\s,;]+)\s*$")


def normalize_name(name: str) -> str:
    """Return the PEP 503 normalised form of a project name."""
    return _NAME_SEPARATOR_RE.sub("-", name.strip()).lower()


def _local_key(local: tuple[str, ...]) -> tuple[tuple[int, int | str], ...]:
    # Numeric local segments sort after alphanumeric ones and compare as ints.
    return tuple((1, int(part)) if part.isdigit() else (0, part) for part in local)


@total_ordering
@dataclass(frozen=True)
class Version:
    """A parsed PEP 440 version."""

    epoch: int
    release: tuple[int, ...]
    pre: tuple[str, int] | None = None
    post: int | None = None
    dev: int | None = None
    local: tuple[str, ...] = ()
    _key: tuple = field(init=False, repr=False, compare=False, hash=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "_key", self._compute_key())

    @classmethod
    def parse(cls, text: str) -> Version:
        match = _VERSION_RE.match(text)
        if match is None:
            raise InvalidVersion(f"invalid version: {text!r}")
        pre = None
        if match.group("pre_l"):
            label = match.group("pre_l").lower()
            pre = (_PRE_ALIASES.get(label, label), int(match.group("pre_n") or 0))
        post = None
        if match.group("post_n1") is not None:
            post = int(match.group("post_n1"))
        elif match.group("post_l"):
            post = int(match.group("post_n2") or 0)
        dev = int(match.group("dev_n") or 0) if match.group("dev_l") else None
        local = ()
        if match.group("local"):
            local = tuple(re.split(r"[-_.]", match.group("local").lower()))
        return cls(
            epoch=int(match.group("epoch") or 0),
            release=tuple(int(part) for part in match.group("release").split(".")),
            pre=pre,
            post=post,
            dev=dev,
            local=local,
        )

    def _compute_key(self) -> tuple:
        release = list(self.release)
        while len(release) > 1 and release[-1] == 0:
            release.pop()
        # A bare dev release (1.0.dev1) sorts before any pre-release of 1.0.
        if self.pre is None and self.post is None and self.dev is not None:
            pre_key: tuple = (-1, 0)
        elif self.pre is None:
            pre_key = (3, 0)
        else:
            pre_key = (_PRE_ORDER[self.pre[0]], self.pre[1])
        post_key = (-1,) if self.post is None else (self.post,)
        dev_key = (float("inf"),) if self.dev is None else (self.dev,)
        return (self.epoch, tuple(release), pre_key, post_key, dev_key, _local_key(self.local))

    @property
    def public(self) -> Version:
        return Version(self.epoch, self.release, self.pre, self.post, self.dev)

    @property
    def is_prerelease(self) -> bool:
        return self.pre is not None or self.dev is not None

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
        text = f"{self.epoch}!" if self.epoch else ""
        text += ".".join(str(part) for part in self.release)
        if self.pre is not None:
            text += f"{self.pre[0]}{self.pre[1]}"
        if self.post is not None:
            text += f".post{self.post}"
        if self.dev is not None:
            text += f".dev{self.dev}"
        if self.local:
            text += "+" + ".".join(self.local)
        return text


def _as_version(value: Version | str) -> Version:
    return value if isinstance(value, Version) else Version.parse(value)


def _pad(release: tuple[int, ...], length: int) -> tuple[int, ...]:
    return release + (0,) * (length - len(release))


@dataclass(frozen=True)
class Specifier:
    """A single ``<op><version>`` clause such as ``~=1.4.2`` or ``==2.*``."""

    operator: str
    version: str

    @classmethod
    def parse(cls, text: str) -> Specifier:
        match = _SPEC_RE.match(text)
        if match is None:
            raise InvalidSpecifier(f"invalid specifier: {text!r}")
        op, version = match.group("op"), match.group("version")
        try:
            if version.endswith(".*"):
                if op not in ("==", "!="):
                    raise InvalidSpecifier(f"wildcard only allowed with == or !=: {text!r}")
                Version.parse(version[:-2])
            elif op != "===":
                parsed = Version.parse(version)
                if op == "~=" and len(parsed.release) < 2:
                    raise InvalidSpecifier(f"~= requires at least two release segments: {text!r}")
        except InvalidVersion as exc:
            raise InvalidSpecifier(f"invalid specifier: {text!r}") from exc
        return cls(op, version)

    def __str__(self) -> str:
        return f"{self.operator}{self.version}"

    @property
    def mentions_prerelease(self) -> bool:
        if self.operator == "===" or self.version.endswith(".*"):
            return False
        return Version.parse(self.version).is_prerelease

    def contains(self, candidate: Version | str) -> bool:
        if self.operator == "===":
            return str(candidate).strip().lower() == self.version.lower()
        version = _as_version(candidate)
        op = self.operator
        if self.version.endswith(".*"):
            prefix = Version.parse(self.version[:-2])
            matched = version.epoch == prefix.epoch and _pad(version.release, len(prefix.release))[
                : len(prefix.release)
            ] == prefix.release
            return matched if op == "==" else not matched
        spec = Version.parse(self.version)
        if op == "==":
            return (version if spec.local else version.public) == spec
        if op == "!=":
            return (version if spec.local else version.public) != spec
        public = version.public
        if op == "~=":
            prefix = spec.release[:-1]
            return public >= spec and public.epoch == spec.epoch and _pad(
                public.release, len(prefix)
            )[: len(prefix)] == prefix
        if op == ">=":
            return public >= spec
        if op == "<=":
            return public <= spec
        if op == ">":
            # >V excludes post-releases of V unless V is itself a post-release.
            if not public > spec:
                return False
            if spec.post is None and public.post is not None and public.release == spec.release:
                return Version(public.epoch, public.release, public.pre) != spec
            return True
        if op == "<":
            # <V excludes pre-releases of V unless V is itself a pre-release.
            if not public < spec:
                return False
            if not spec.is_prerelease and public.is_prerelease:
                return _pad(public.release, len(spec.release)) != _pad(
                    spec.release, len(public.release)
                ) or public.epoch != spec.epoch
            return True
        raise InvalidSpecifier(f"unknown operator: {op!r}")  # pragma: no cover


@dataclass(frozen=True)
class SpecifierSet:
    """A comma separated conjunction of :class:`Specifier` clauses."""

    specifiers: tuple[Specifier, ...] = ()

    @classmethod
    def parse(cls, text: str | None) -> SpecifierSet:
        if text is None:
            return cls()
        text = text.split(";", 1)[0].strip()
        if not text or text == "*":
            return cls()
        return cls(tuple(Specifier.parse(part) for part in text.split(",") if part.strip()))

    def __str__(self) -> str:
        return ",".join(str(spec) for spec in self.specifiers) or "*"

    def __and__(self, other: SpecifierSet) -> SpecifierSet:
        return SpecifierSet(self.specifiers + other.specifiers)

    def contains(self, candidate: Version | str, *, prereleases: bool | None = None) -> bool:
        version = _as_version(candidate)
        if prereleases is None:
            prereleases = any(spec.mentions_prerelease for spec in self.specifiers)
        if version.is_prerelease and not prereleases:
            return False
        return all(spec.contains(version) for spec in self.specifiers)

    def filter(self, candidates: Iterable[Version | str], *, prereleases: bool | None = None) -> list[Version]:
        """Return matching candidates sorted newest first.

        As in pip, pre-releases are only considered when explicitly allowed,
        when a clause names one, or when nothing else matches.
        """
        versions = sorted({_as_version(c) for c in candidates}, reverse=True)
        matched = [v for v in versions if self.contains(v, prereleases=prereleases)]
        if not matched and prereleases is None:
            matched = [v for v in versions if self.contains(v, prereleases=True)]
        return matched


class ResolutionConflict(Exception):
    """Raised when no assignment of versions satisfies every constraint."""

    def __init__(self, package: str, constraints: list[tuple[str, str]], reason: str) -> None:
        self.package = package
        self.constraints = constraints
        self.reason = reason
        lines = [f"cannot resolve {package}: {reason}"]
        for source, spec in constraints:
            lines.append(f"  - {source} requires {package}{'' if spec == '*' else spec}")
        super().__init__("\n".join(lines))


Index = Mapping[str, Mapping[str, Mapping[str, str]]]


def _normalize_index(index: Index) -> dict[str, dict[Version, dict[str, SpecifierSet]]]:
    normalized: dict[str, dict[Version, dict[str, SpecifierSet]]] = {}
    for name, versions in index.items():
        bucket = normalized.setdefault(normalize_name(name), {})
        for version, deps in versions.items():
            bucket[Version.parse(version)] = {
                normalize_name(dep): SpecifierSet.parse(spec) for dep, spec in deps.items()
            }
    return normalized


def resolve(
    requirements: Mapping[str, str],
    index: Index,
    *,
    prereleases: bool = False,
    max_rounds: int = 100_000,
) -> dict[str, Version]:
    """Resolve ``requirements`` against ``index`` and return ``name -> Version``.

    The resolver performs depth-first backtracking: at each step it pins the
    alphabetically first constrained-but-unpinned package to the newest
    version satisfying every constraint gathered so far, then recurses.  When
    a choice leads to a dead end it is undone and the next older candidate is
    tried.  If the search space is exhausted, :class:`ResolutionConflict`
    describes the package whose constraints could not be met.
    """
    packages = _normalize_index(index)
    root = {normalize_name(name): SpecifierSet.parse(spec) for name, spec in requirements.items()}
    allow_pre: bool | None = True if prereleases else None
    rounds = 0
    failure: list[ResolutionConflict] = []

    def explain(name: str, constraints: dict[str, list[tuple[str, SpecifierSet]]], reason: str) -> None:
        conflict = ResolutionConflict(
            name,
            sorted((source, str(spec)) for source, spec in constraints.get(name, [])),
            reason,
        )
        # Keep the explanation from the deepest search frame: it carries the most context.
        if not failure or len(conflict.constraints) >= len(failure[0].constraints):
            failure[:] = [conflict]

    def search(
        pins: dict[str, Version], constraints: dict[str, list[tuple[str, SpecifierSet]]]
    ) -> dict[str, Version] | None:
        nonlocal rounds
        rounds += 1
        if rounds > max_rounds:
            raise ResolutionConflict("<root>", [], f"exceeded {max_rounds} resolution rounds")
        pending = sorted(name for name in constraints if name not in pins)
        if not pending:
            return dict(pins)
        name = pending[0]
        if name not in packages:
            explain(name, constraints, "package not found in index")
            return None
        combined = SpecifierSet()
        for _, spec in constraints[name]:
            combined = combined & spec
        candidates = combined.filter(packages[name], prereleases=allow_pre)
        if not candidates:
            available = ", ".join(str(v) for v in sorted(packages[name])) or "none"
            explain(name, constraints, f"no version satisfies all constraints (available: {available})")
            return None
        for candidate in candidates:
            deps = packages[name][candidate]
            source = f"{name} {candidate}"
            clash = next(
                (dep for dep, spec in sorted(deps.items()) if dep in pins and not spec.contains(pins[dep], prereleases=True)),
                None,
            )
            if clash is not None:
                trial = {k: list(v) for k, v in constraints.items()}
                trial.setdefault(clash, []).append((source, deps[clash]))
                explain(clash, trial, f"pinned {clash} {pins[clash]} is incompatible")
                continue
            next_constraints = {k: list(v) for k, v in constraints.items()}
            for dep, spec in deps.items():
                next_constraints.setdefault(dep, []).append((source, spec))
            result = search({**pins, name: candidate}, next_constraints)
            if result is not None:
                return result
        return None

    initial = {name: [("<root>", spec)] for name, spec in root.items()}
    result = search({}, initial)
    if result is None:
        raise failure[0]
    return dict(sorted(result.items()))
