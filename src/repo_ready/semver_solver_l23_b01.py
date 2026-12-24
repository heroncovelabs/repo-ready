"""Deterministic PEP 440 version constraint solver (stdlib only).

The module provides three layers:

* :class:`Version` parses and orders PEP 440 versions (epochs, release
  segments, pre/post/dev releases and local labels).
* :class:`Specifier` and :class:`SpecifierSet` evaluate the ``==``, ``!=``,
  ``>=``, ``<=``, ``>``, ``<`` and ``~=`` operators (``==``/``!=`` also accept
  ``.*`` prefix wildcards).  Pre-releases only match when allowed explicitly
  or when a specifier itself names a pre-release, as PEP 440 recommends.
* :func:`resolve` performs backtracking resolution over a package index,
  always trying the highest compatible version first and visiting packages in
  normalised-name order so the outcome is fully deterministic.  When no
  assignment exists a :class:`ResolutionConflict` explains which constraints
  clashed.

The package index maps a project name to its available versions and, for
each version, the requirements of that release::

    {"app": {"1.0": {"lib": ">=2,<3"}}, "lib": {"2.1": {}, "3.0": {}}}
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from functools import total_ordering
from typing import Iterable, Mapping

_VERSION_RE = re.compile(
    r"""
    ^\s*v?
    (?:(?P<epoch>[0-9]+)!)?
    (?P<release>[0-9]+(?:\.[0-9]+)*)
    (?:[-_.]?(?P<pre_l>a|b|c|rc|alpha|beta|pre|preview)[-_.]?(?P<pre_n>[0-9]+)?)?
    (?:-(?P<post_n1>[0-9]+)|[-_.]?(?P<post_l>post|rev|r)[-_.]?(?P<post_n2>[0-9]+)?)?
    (?:[-_.]?(?P<dev_l>dev)[-_.]?(?P<dev_n>[0-9]+)?)?
    (?:\+(?P<local>[a-z0-9]+(?:[-_.][a-z0-9]+)*))?
    \s*$
    """,
    re.VERBOSE | re.IGNORECASE,
)

_PRE_ALIASES = {"alpha": "a", "beta": "b", "c": "rc", "pre": "rc", "preview": "rc"}

_REQUIREMENT_RE = re.compile(r"^\s*(?P<name>[A-Za-z0-9][A-Za-z0-9._-]*)\s*(?:\[[^\]]*\])?\s*(?P<spec>[^;]*)")

_SPECIFIER_RE = re.compile(r"^\s*(?P<op>~=|==|!=|<=|>=|<|>)\s*(?P<version>[^\s,]+)\s*$")


class InvalidVersion(ValueError):
    """Raised when a string is not a valid PEP 440 version."""


class InvalidSpecifier(ValueError):
    """Raised when a constraint string cannot be parsed."""


def normalize_name(name: str) -> str:
    """Return the PEP 503 normalised form of a project name."""
    return re.sub(r"[-_.]+", "-", name).lower()


@total_ordering
@dataclass(frozen=True, eq=False)
class Version:
    """A parsed PEP 440 version ordered according to the specification."""

    epoch: int
    release: tuple[int, ...]
    pre: tuple[str, int] | None = None
    post: int | None = None
    dev: int | None = None
    local: tuple[int | str, ...] = ()

    @classmethod
    def parse(cls, text: str) -> "Version":
        match = _VERSION_RE.match(text)
        if not match:
            raise InvalidVersion(f"invalid version: {text!r}")
        pre = None
        if match["pre_l"]:
            label = match["pre_l"].lower()
            pre = (_PRE_ALIASES.get(label, label), int(match["pre_n"] or 0))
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
    def public(self) -> "Version":
        """This version without its local label."""
        return Version(self.epoch, self.release, self.pre, self.post, self.dev)

    @property
    def base(self) -> "Version":
        """The epoch and release segment only (e.g. ``1.2`` for ``1.2rc1.post3``)."""
        return Version(self.epoch, self.release)

    def _key(self) -> tuple:
        release = list(self.release)
        while len(release) > 1 and release[-1] == 0:
            release.pop()
        # Order within a release: X.devN < X.aN < X < X.postN; a bare dev release
        # sorts before every pre-release of the same release.
        if self.pre is None and self.post is None and self.dev is not None:
            pre: tuple = (-1, "", 0)
        elif self.pre is None:
            pre = (1, "", 0)
        else:
            pre = (0, *self.pre)
        post = (-1,) if self.post is None else (0, self.post)
        dev = (1,) if self.dev is None else (0, self.dev)
        # Numeric local segments sort after alphanumeric ones.
        local = tuple((1, part, "") if isinstance(part, int) else (0, 0, part) for part in self.local)
        return (self.epoch, tuple(release), pre, post, dev, local)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Version):
            return NotImplemented
        return self._key() == other._key()

    def __lt__(self, other: "Version") -> bool:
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
        if self.local:
            text += "+" + ".".join(str(part) for part in self.local)
        return text


def _padded(release: tuple[int, ...], length: int) -> tuple[int, ...]:
    return release + (0,) * (length - len(release))


@dataclass(frozen=True)
class Specifier:
    """A single ``<operator><version>`` clause such as ``~=1.4.2`` or ``==2.*``."""

    operator: str
    version: str

    @classmethod
    def parse(cls, text: str) -> "Specifier":
        match = _SPECIFIER_RE.match(text)
        if not match:
            raise InvalidSpecifier(f"invalid specifier: {text!r}")
        spec = cls(match["op"], match["version"])
        if spec.wildcard and spec.operator not in ("==", "!="):
            raise InvalidSpecifier(f"wildcards are only allowed with == and !=: {text!r}")
        target = spec.target
        if spec.operator == "~=" and len(target.release) < 2:
            raise InvalidSpecifier(f"~= needs at least two release segments: {text!r}")
        if target.local and spec.operator not in ("==", "!="):
            raise InvalidSpecifier(f"local versions are only allowed with == and !=: {text!r}")
        return spec

    @property
    def wildcard(self) -> bool:
        return self.version.endswith(".*")

    @property
    def target(self) -> Version:
        return Version.parse(self.version[:-2] if self.wildcard else self.version)

    def contains(self, version: Version) -> bool:
        target = self.target
        if self.operator == "==":
            return self._equals(version, target)
        if self.operator == "!=":
            return not self._equals(version, target)
        if self.operator == "~=":
            prefix = Specifier("==", ".".join(str(p) for p in target.release[:-1]) + ".*")
            if target.epoch:
                prefix = Specifier("==", f"{target.epoch}!{prefix.version}")
            return version.public >= target and prefix.contains(version)
        candidate = version.public
        if self.operator == ">=":
            return candidate >= target
        if self.operator == "<=":
            return candidate <= target
        if self.operator == ">":
            # >V never matches post-releases of V unless V is itself a post-release.
            if target.post is None and candidate.post is not None and candidate.base == target.base:
                return False
            return candidate > target
        # <V never matches pre-releases of V unless V is itself a pre-release.
        if not target.is_prerelease and candidate.is_prerelease and candidate.base == target.base:
            return False
        return candidate < target

    def _equals(self, version: Version, target: Version) -> bool:
        if self.wildcard:
            if version.epoch != target.epoch:
                return False
            size = len(target.release)
            if _padded(version.release, size)[:size] != target.release:
                return False
            # "==1.0rc1.*"-style prefixes also constrain the suffix segments.
            if target.pre is not None and version.pre != target.pre:
                return False
            if target.post is not None and version.post != target.post:
                return False
            return True
        return (version if target.local else version.public) == target

    def __str__(self) -> str:
        return f"{self.operator}{self.version}"


@dataclass(frozen=True)
class SpecifierSet:
    """A comma separated conjunction of :class:`Specifier` clauses."""

    specifiers: tuple[Specifier, ...] = ()

    @classmethod
    def parse(cls, text: str) -> "SpecifierSet":
        parts = [part for part in (p.strip() for p in text.split(",")) if part]
        return cls(tuple(Specifier.parse(part) for part in parts))

    def contains(self, version: Version | str, prereleases: bool = False) -> bool:
        if isinstance(version, str):
            version = Version.parse(version)
        if version.is_prerelease and not prereleases:
            if not any(spec.target.is_prerelease for spec in self.specifiers):
                return False
        return all(spec.contains(version) for spec in self.specifiers)

    def __and__(self, other: "SpecifierSet") -> "SpecifierSet":
        return SpecifierSet(self.specifiers + other.specifiers)

    def __str__(self) -> str:
        return ",".join(str(spec) for spec in self.specifiers) or "*"


def parse_requirement(text: str) -> tuple[str, SpecifierSet]:
    """Split ``"Name[extra]>=1,<2 ; marker"`` into a normalised name and specifiers."""
    match = _REQUIREMENT_RE.match(text)
    if not match:
        raise InvalidSpecifier(f"invalid requirement: {text!r}")
    return normalize_name(match["name"]), SpecifierSet.parse(match["spec"])


@dataclass(frozen=True)
class Constraint:
    """A specifier set together with who imposed it."""

    specifiers: SpecifierSet
    required_by: str

    def __str__(self) -> str:
        return f"{self.specifiers} (required by {self.required_by})"


class ResolutionConflict(Exception):
    """Raised when the requirements cannot be satisfied; ``conflicts`` lists why."""

    def __init__(self, conflicts: Iterable[str]) -> None:
        self.conflicts = tuple(dict.fromkeys(conflicts))
        lines = "\n".join(f"  - {conflict}" for conflict in self.conflicts)
        super().__init__(f"unable to resolve requirements:\n{lines}")


@dataclass
class _Search:
    index: dict[str, dict[Version, dict[str, SpecifierSet]]]
    prereleases: bool
    conflicts: list[str] = field(default_factory=list)

    def solve(
        self, pins: dict[str, Version], constraints: dict[str, tuple[Constraint, ...]]
    ) -> dict[str, Version] | None:
        pending = sorted(name for name in constraints if name not in pins)
        if not pending:
            return pins
        name = pending[0]
        wanted = constraints[name]
        if name not in self.index:
            self.conflicts.append(
                f"{name} is not available in the index (required by "
                + ", ".join(sorted({c.required_by for c in wanted}))
                + ")"
            )
            return None
        candidates = [
            version
            for version in sorted(self.index[name], reverse=True)
            if all(c.specifiers.contains(version, self.prereleases) for c in wanted)
        ]
        if not candidates:
            available = ", ".join(str(v) for v in sorted(self.index[name])) or "none"
            self.conflicts.append(
                f"no version of {name} satisfies "
                + "; ".join(str(c) for c in wanted)
                + f" (available: {available})"
            )
            return None
        for version in candidates:
            merged = self._extend(name, version, pins, constraints)
            if merged is None:
                continue
            result = self.solve({**pins, name: version}, merged)
            if result is not None:
                return result
        return None

    def _extend(
        self,
        name: str,
        version: Version,
        pins: dict[str, Version],
        constraints: dict[str, tuple[Constraint, ...]],
    ) -> dict[str, tuple[Constraint, ...]] | None:
        """Add the requirements of ``name==version``; ``None`` if they break a pin."""
        merged = dict(constraints)
        owner = f"{name}=={version}"
        for dep, specifiers in sorted(self.index[name][version].items()):
            constraint = Constraint(specifiers, owner)
            pinned = pins.get(dep)
            if pinned is not None and not specifiers.contains(pinned, self.prereleases):
                imposed = "; ".join(str(c) for c in constraints[dep])
                self.conflicts.append(
                    f"{owner} requires {dep}{specifiers}, but {dep}=={pinned} "
                    f"was already selected for {imposed}"
                )
                return None
            merged[dep] = merged.get(dep, ()) + (constraint,)
        return merged


def _build_index(
    index: Mapping[str, Mapping[str, Mapping[str, str]]],
) -> dict[str, dict[Version, dict[str, SpecifierSet]]]:
    built: dict[str, dict[Version, dict[str, SpecifierSet]]] = {}
    for project, releases in index.items():
        versions = built.setdefault(normalize_name(project), {})
        for version, deps in releases.items():
            versions[Version.parse(version)] = {
                normalize_name(dep): SpecifierSet.parse(spec) for dep, spec in deps.items()
            }
    return built


def resolve(
    requirements: Iterable[str],
    index: Mapping[str, Mapping[str, Mapping[str, str]]],
    *,
    prereleases: bool = False,
) -> dict[str, Version]:
    """Resolve requirement strings against ``index`` and return ``{name: version}``.

    Packages are pinned in name order and each takes its highest version that
    satisfies every constraint collected so far; when a choice leads to a dead
    end the search backtracks to the next lower candidate.  Raises
    :class:`ResolutionConflict` describing the clashes if nothing fits.
    """
    constraints: dict[str, tuple[Constraint, ...]] = {}
    for requirement in requirements:
        name, specifiers = parse_requirement(requirement)
        constraints[name] = constraints.get(name, ()) + (Constraint(specifiers, "<root>"),)
    search = _Search(_build_index(index), prereleases)
    result = search.solve({}, constraints)
    if result is None:
        raise ResolutionConflict(search.conflicts)
    return dict(sorted(result.items()))
