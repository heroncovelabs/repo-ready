"""PEP 440 version constraints and a deterministic backtracking resolver.

Only the standard library is used.  The module provides three layers:

* :func:`parse_version` turns a PEP 440 version string (epochs, pre-, post-
  and dev-releases, local labels and the usual spelling variants) into a
  totally ordered :class:`Version`;
* :class:`SpecifierSet` evaluates comma separated constraints built from
  ``==``, ``!=``, ``>=``, ``<=``, ``>``, ``<`` and ``~=`` (``==``/``!=``
  also accept a trailing ``.*`` prefix match);
* :func:`resolve` walks a package index and selects the highest compatible
  version of every package reachable from the root requirements,
  backtracking when a choice leads to a conflict.  Unsatisfiable inputs raise
  :class:`ResolutionConflict` naming the package and every constraint on it.

The index maps each package name to its available versions, and each version
to its own dependencies (``{name: specifier}``)::

    {"app": {"1.0": {"lib": ">=2,<3"}}, "lib": {"2.1": {}, "3.0": {}}}

Package names are normalised per PEP 503, so ``Foo_Bar`` and ``foo-bar``
are the same package.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass, field

__all__ = [
    "Constraint",
    "InvalidSpecifier",
    "InvalidVersion",
    "Resolution",
    "ResolutionConflict",
    "Specifier",
    "SpecifierSet",
    "Version",
    "canonicalize_name",
    "parse_version",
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
_NAME_SEPARATOR_RE = re.compile(r"[-_.]+")


class InvalidVersion(ValueError):
    """Raised when a string is not a valid PEP 440 version."""


class InvalidSpecifier(ValueError):
    """Raised when a version constraint cannot be parsed."""


def canonicalize_name(name: str) -> str:
    """Normalise a project name per PEP 503."""
    return _NAME_SEPARATOR_RE.sub("-", name.strip()).lower()


@dataclass(frozen=True)
class Version:
    """A parsed PEP 440 version; instances compare in PEP 440 order."""

    epoch: int
    release: tuple[int, ...]
    pre: tuple[str, int] | None = None
    post: int | None = None
    dev: int | None = None
    local: tuple[int | str, ...] | None = None
    _key: tuple = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "_key", self._sort_key())

    def _sort_key(self) -> tuple:
        release = list(self.release)
        while len(release) > 1 and release[-1] == 0:
            release.pop()
        if self.pre is None and self.post is None and self.dev is not None:
            pre_key: tuple = (0, "", 0)  # 1.0.dev0 sorts before 1.0a0
        elif self.pre is None:
            pre_key = (2, "", 0)
        else:
            pre_key = (1, *self.pre)
        post_key = (0, 0) if self.post is None else (1, self.post)
        dev_key = (1, 0) if self.dev is None else (0, self.dev)
        local_key = () if self.local is None else tuple(
            (1, part, "") if isinstance(part, int) else (0, 0, part) for part in self.local
        )
        return (self.epoch, tuple(release), pre_key, post_key, dev_key, local_key)

    def __eq__(self, other: object) -> bool:
        return isinstance(other, Version) and self._key == other._key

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

    @property
    def is_prerelease(self) -> bool:
        return self.pre is not None or self.dev is not None

    @property
    def is_postrelease(self) -> bool:
        return self.post is not None

    @property
    def public(self) -> Version:
        """This version without its local label."""
        return Version(self.epoch, self.release, self.pre, self.post, self.dev)

    @property
    def base(self) -> Version:
        """The epoch and release segment only (``1.2rc1.post3`` -> ``1.2``)."""
        return Version(self.epoch, self.release)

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


def parse_version(text: str) -> Version:
    """Parse ``text`` as a PEP 440 version, raising :class:`InvalidVersion`."""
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
    dev = int(match["dev_n"] or 0) if match["dev_l"] else None
    local = None
    if match["local"]:
        local = tuple(
            int(part) if part.isdigit() else part.lower()
            for part in re.split(r"[-_.]", match["local"])
        )
    return Version(
        epoch=int(match["epoch"] or 0),
        release=tuple(int(part) for part in match["release"].split(".")),
        pre=pre,
        post=post,
        dev=dev,
        local=local,
    )


@dataclass(frozen=True)
class Specifier:
    """A single ``<operator><version>`` clause such as ``~=1.4.2``."""

    operator: str
    version: Version
    wildcard: bool = False

    @classmethod
    def parse(cls, text: str) -> Specifier:
        match = _SPECIFIER_RE.match(text)
        if match is None:
            raise InvalidSpecifier(f"invalid specifier: {text!r}")
        op, raw = match["op"], match["version"]
        wildcard = raw.endswith(".*")
        if wildcard:
            if op not in ("==", "!="):
                raise InvalidSpecifier(f"'.*' is only allowed with == and !=: {text!r}")
            raw = raw[:-2]
        try:
            version = parse_version(raw)
        except InvalidVersion as exc:
            raise InvalidSpecifier(f"invalid specifier: {text!r}") from exc
        if op == "~=" and len(version.release) < 2:
            raise InvalidSpecifier(f"'~=' needs at least two release segments: {text!r}")
        return cls(op, version, wildcard)

    def contains(self, candidate: Version) -> bool:
        """Return whether ``candidate`` satisfies this clause (ignoring pre-release policy)."""
        spec = self.version
        if self.operator == "~=":
            prefix = Version(spec.epoch, spec.release[:-1])
            return candidate >= spec and _prefix_match(candidate, prefix)
        if self.operator in ("==", "!="):
            if self.wildcard:
                matched = _prefix_match(candidate, spec)
            elif spec.local is None:
                matched = candidate.public == spec
            else:
                matched = candidate == spec
            return matched if self.operator == "==" else not matched
        candidate = candidate.public
        if self.operator == ">=":
            return candidate >= spec
        if self.operator == "<=":
            return candidate <= spec
        if self.operator == "<":
            # ``<1.0`` must not admit ``1.0rc1`` unless the bound is itself a pre-release.
            return candidate < spec and not (
                not spec.is_prerelease and candidate.is_prerelease and candidate.base == spec.base
            )
        # ``>1.0`` must not admit ``1.0.post1`` unless the bound is itself a post-release.
        return candidate > spec and not (
            not spec.is_postrelease and candidate.is_postrelease and candidate.base == spec.base
        )

    def __str__(self) -> str:
        return f"{self.operator}{self.version}{'.*' if self.wildcard else ''}"


def _prefix_match(candidate: Version, prefix: Version) -> bool:
    """Return whether ``candidate`` lies under ``prefix.*`` (release padded with zeros)."""
    if candidate.epoch != prefix.epoch:
        return False
    width = len(prefix.release)
    release = candidate.release + (0,) * max(0, width - len(candidate.release))
    if release[:width] != prefix.release:
        return False
    # A prefix ending in a pre/post/dev segment must match that segment too.
    tail = (prefix.pre, prefix.post, prefix.dev)
    return tail == (None, None, None) or tail == (candidate.pre, candidate.post, candidate.dev)


@dataclass(frozen=True)
class SpecifierSet:
    """A comma separated conjunction of :class:`Specifier` clauses."""

    specifiers: tuple[Specifier, ...] = ()

    @classmethod
    def parse(cls, text: str) -> SpecifierSet:
        parts = [part for part in text.split(",") if part.strip()]
        return cls(tuple(Specifier.parse(part) for part in parts))

    @property
    def mentions_prerelease(self) -> bool:
        """True when a clause names a pre-release, which opts in to pre-releases."""
        return any(spec.version.is_prerelease for spec in self.specifiers)

    def contains(self, candidate: Version, prereleases: bool | None = None) -> bool:
        """Return whether ``candidate`` satisfies every clause.

        Pre-releases are rejected unless ``prereleases`` is true or, when it
        is ``None``, a clause itself names a pre-release.
        """
        allow_pre = self.mentions_prerelease if prereleases is None else prereleases
        if candidate.is_prerelease and not allow_pre:
            return False
        return all(spec.contains(candidate) for spec in self.specifiers)

    def __str__(self) -> str:
        return ",".join(str(spec) for spec in self.specifiers) or "*"


@dataclass(frozen=True)
class Constraint:
    """A specifier set together with whoever imposed it."""

    specifier: SpecifierSet
    required_by: str

    def __str__(self) -> str:
        return f"{self.specifier} (required by {self.required_by})"


class ResolutionConflict(ValueError):
    """Raised when no assignment of versions satisfies every constraint."""

    def __init__(self, package: str, constraints: tuple[Constraint, ...], available: tuple[Version, ...]):
        self.package = package
        self.constraints = constraints
        self.available = available
        lines = [f"cannot resolve {package!r}: no version satisfies all constraints"]
        lines += [f"  - {constraint}" for constraint in constraints]
        if available:
            lines.append("  available: " + ", ".join(str(v) for v in available))
        else:
            lines.append("  available: none (package not in index)")
        super().__init__("\n".join(lines))


@dataclass(frozen=True)
class Resolution:
    """The selected version of every package, keyed by canonical name."""

    pins: Mapping[str, Version]

    def as_strings(self) -> dict[str, str]:
        return {name: str(self.pins[name]) for name in sorted(self.pins)}


Index = Mapping[str, Mapping[str, Mapping[str, str]]]


class _Resolver:
    def __init__(self, index: Index):
        self._versions: dict[str, list[Version]] = {}
        self._deps: dict[tuple[str, Version], dict[str, SpecifierSet]] = {}
        for raw_name, releases in index.items():
            name = canonicalize_name(raw_name)
            for raw_version, deps in releases.items():
                version = parse_version(raw_version)
                self._versions.setdefault(name, []).append(version)
                self._deps[(name, version)] = {
                    canonicalize_name(dep): SpecifierSet.parse(spec) for dep, spec in deps.items()
                }
        for versions in self._versions.values():
            versions.sort(reverse=True)
        self.first_conflict: ResolutionConflict | None = None

    def candidates(self, name: str, constraints: list[Constraint]) -> list[Version]:
        allow_pre = any(c.specifier.mentions_prerelease for c in constraints)
        return [
            version
            for version in self._versions.get(name, [])
            if all(c.specifier.contains(version, prereleases=allow_pre) for c in constraints)
        ]

    def record(self, name: str, constraints: list[Constraint]) -> None:
        if self.first_conflict is None:
            available = tuple(self._versions.get(name, []))
            self.first_conflict = ResolutionConflict(name, tuple(constraints), available)

    def search(
        self, pins: dict[str, Version], constraints: dict[str, list[Constraint]]
    ) -> dict[str, Version] | None:
        pending = sorted(name for name in constraints if name not in pins)
        if not pending:
            return pins
        name = pending[0]
        candidates = self.candidates(name, constraints[name])
        if not candidates:
            self.record(name, constraints[name])
            return None
        for version in candidates:
            requirer = f"{name}=={version}"
            extended = {key: list(value) for key, value in constraints.items()}
            for dep, spec in sorted(self._deps[(name, version)].items()):
                extended.setdefault(dep, []).append(Constraint(spec, requirer))
            clash = next(
                (dep for dep in sorted(pins) if pins[dep] not in self.candidates(dep, extended[dep])),
                None,
            )
            if clash is not None:
                self.record(clash, extended[clash])
                continue
            result = self.search({**pins, name: version}, extended)
            if result is not None:
                return result
        return None


def resolve(requirements: Mapping[str, str], index: Index) -> Resolution:
    """Pick the highest compatible version of every package reachable from ``requirements``.

    ``requirements`` maps root package names to specifier strings (``""``
    accepts any version).  Packages are decided in name order and versions
    are tried from highest to lowest, so the result is deterministic.  If a
    choice makes a later package unsatisfiable the resolver backtracks; if no
    combination works, :class:`ResolutionConflict` describes the first dead
    end met on the preferred search path.
    """
    resolver = _Resolver(index)
    constraints: dict[str, list[Constraint]] = {}
    for raw_name, spec in sorted(requirements.items()):
        constraints.setdefault(canonicalize_name(raw_name), []).append(
            Constraint(SpecifierSet.parse(spec), ROOT)
        )
    pins = resolver.search({}, constraints)
    if pins is None:
        assert resolver.first_conflict is not None
        raise resolver.first_conflict
    return Resolution({name: pins[name] for name in sorted(pins)})
