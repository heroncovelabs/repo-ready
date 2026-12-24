"""Deterministic PEP 440 version constraints and a backtracking resolver.

Versions follow the PEP 440 scheme (epoch, release, pre-, post- and
dev-releases plus local labels) and compare exactly as PEP 440 orders them.
Specifier sets combine comma separated clauses using ``==``, ``!=``, ``>=``,
``<=``, ``>``, ``<`` and ``~=``; ``==`` and ``!=`` also accept a trailing
``.*`` prefix wildcard.

:func:`resolve` walks a package index of the form::

    {"pkg": {"1.0": {"dep": ">=2,<3"}, "1.1": {}}}

choosing the highest compatible version for each package and backtracking
when a later choice turns out to be incompatible.  Packages are decided in
name order and candidates in descending version order, so the result is
fully deterministic.  When no assignment exists a :class:`ResolutionError`
explains which requirements collided.
"""

from __future__ import annotations

import functools
import re
from collections.abc import Mapping
from dataclasses import dataclass

__all__ = [
    "Conflict",
    "ResolutionError",
    "Specifier",
    "SpecifierSet",
    "Version",
    "canonicalize_name",
    "resolve",
]

_VERSION_RE = re.compile(
    r"""
    v?
    (?:(?P<epoch>[0-9]+)!)?
    (?P<release>[0-9]+(?:\.[0-9]+)*)
    (?:[-_.]?(?P<pre_l>alpha|a|beta|b|preview|pre|c|rc)[-_.]?(?P<pre_n>[0-9]+)?)?
    (?:-(?P<post_n1>[0-9]+)|[-_.]?(?P<post_l>post|rev|r)[-_.]?(?P<post_n2>[0-9]+)?)?
    (?:[-_.]?(?P<dev_l>dev)[-_.]?(?P<dev_n>[0-9]+)?)?
    (?:\+(?P<local>[a-z0-9]+(?:[-_.][a-z0-9]+)*))?
    """,
    re.VERBOSE | re.IGNORECASE,
)
_PRE_ALIASES = {"alpha": "a", "beta": "b", "c": "rc", "pre": "rc", "preview": "rc"}
_PRE_RANK = {"a": 0, "b": 1, "rc": 2}
_CLAUSE_RE = re.compile(r"(?P<op>~=|==|!=|<=|>=|<|>)\s*(?P<version>\S+)")
_NAME_SEPARATOR_RE = re.compile(r"[-_.]+")
_ROOT = "<root>"


def canonicalize_name(name: str) -> str:
    """Normalise a project name per PEP 503 (``Foo_Bar`` -> ``foo-bar``)."""
    return _NAME_SEPARATOR_RE.sub("-", name.strip()).lower()


@functools.total_ordering
@dataclass(frozen=True, eq=False)
class Version:
    """A parsed PEP 440 version ordered by PEP 440 precedence."""

    epoch: int
    release: tuple[int, ...]
    pre: tuple[str, int] | None = None
    post: int | None = None
    dev: int | None = None
    local: str | None = None

    @classmethod
    def parse(cls, text: str) -> Version:
        match = _VERSION_RE.fullmatch(text.strip())
        if match is None:
            raise ValueError(f"invalid PEP 440 version: {text!r}")
        pre = None
        if match["pre_l"]:
            label = match["pre_l"].lower()
            pre = (_PRE_ALIASES.get(label, label), int(match["pre_n"] or 0))
        post = None
        if match["post_n1"]:
            post = int(match["post_n1"])
        elif match["post_l"]:
            post = int(match["post_n2"] or 0)
        local = match["local"]
        return cls(
            epoch=int(match["epoch"] or 0),
            release=tuple(int(part) for part in match["release"].split(".")),
            pre=pre,
            post=post,
            dev=int(match["dev_n"] or 0) if match["dev_l"] else None,
            local=_NAME_SEPARATOR_RE.sub(".", local.lower()) if local else None,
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
        """The epoch and release segments only (``1.2rc1.post3`` -> ``1.2``)."""
        return Version(self.epoch, self.release)

    def _key(self) -> tuple[object, ...]:
        release = list(self.release)
        while len(release) > 1 and release[-1] == 0:
            release.pop()
        if self.pre is not None:
            pre_key: tuple[int, int, int] = (0, _PRE_RANK[self.pre[0]], self.pre[1])
        elif self.post is None and self.dev is not None:
            pre_key = (-1, 0, 0)  # 1.0.dev0 sorts before 1.0a0
        else:
            pre_key = (1, 0, 0)
        post_key = -1 if self.post is None else self.post
        dev_key = (1, 0) if self.dev is None else (0, self.dev)
        if self.local is None:
            local_key: tuple[object, ...] = (0, ())
        else:
            segments = tuple(
                (1, int(part), "") if part.isdigit() else (0, 0, part)
                for part in self.local.split(".")
            )
            local_key = (1, segments)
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
            text += f"+{self.local}"
        return text


def _prefix_match(candidate: Version, prefix: Version) -> bool:
    """Return True when ``candidate`` lies under the ``prefix.*`` wildcard."""
    if candidate.epoch != prefix.epoch:
        return False
    size = len(prefix.release)
    padded = candidate.release + (0,) * max(0, size - len(candidate.release))
    return padded[:size] == prefix.release


@dataclass(frozen=True)
class Specifier:
    """A single version clause such as ``>=1.2`` or ``==2.0.*``."""

    operator: str
    version: Version
    wildcard: bool = False

    @classmethod
    def parse(cls, text: str) -> Specifier:
        match = _CLAUSE_RE.fullmatch(text.strip())
        if match is None:
            raise ValueError(f"invalid version specifier: {text!r}")
        op, raw = match["op"], match["version"]
        wildcard = raw.endswith(".*")
        version = Version.parse(raw[:-2] if wildcard else raw)
        if wildcard and (op not in ("==", "!=") or version != version.base):
            raise ValueError(f"wildcard not allowed in specifier: {text!r}")
        if op == "~=" and (len(version.release) < 2 or version.local is not None):
            raise ValueError(f"~= needs at least two release segments: {text!r}")
        if version.local is not None and op not in ("==", "!="):
            raise ValueError(f"local versions only allowed with == and !=: {text!r}")
        return cls(op, version, wildcard)

    def contains(self, candidate: Version) -> bool:
        target = self.version
        if self.operator in ("==", "!="):
            if self.wildcard:
                matched = _prefix_match(candidate, target)
            else:
                matched = (candidate if target.local else candidate.public) == target
            return matched if self.operator == "==" else not matched
        public = candidate.public
        if self.operator == ">=":
            return public >= target
        if self.operator == "<=":
            return public <= target
        if self.operator == ">":
            # ">V" excludes post-releases of V unless V is itself a post-release.
            if target.post is None and public.post is not None and public.base == target.base:
                return False
            return public > target
        if self.operator == "<":
            # "<V" excludes pre-releases of V unless V is itself a pre-release.
            if not target.is_prerelease and public.is_prerelease and public.base == target.base:
                return False
            return public < target
        # ~=X.Y.Z means >=X.Y.Z together with ==X.Y.*
        prefix = Version(target.epoch, target.release[:-1])
        return public >= target and _prefix_match(public, prefix)

    def __str__(self) -> str:
        return f"{self.operator}{self.version}{'.*' if self.wildcard else ''}"


@dataclass(frozen=True)
class SpecifierSet:
    """A comma separated conjunction of :class:`Specifier` clauses."""

    specifiers: tuple[Specifier, ...] = ()

    @classmethod
    def parse(cls, text: str) -> SpecifierSet:
        clauses = [clause for clause in text.split(",") if clause.strip()]
        return cls(tuple(Specifier.parse(clause) for clause in clauses))

    @property
    def allows_prereleases(self) -> bool:
        """PEP 440: pre-releases are accepted only when a clause names one."""
        return any(spec.version.is_prerelease for spec in self.specifiers)

    def contains(self, candidate: Version, prereleases: bool | None = None) -> bool:
        if prereleases is None:
            prereleases = self.allows_prereleases
        if candidate.is_prerelease and not prereleases:
            return False
        return all(spec.contains(candidate) for spec in self.specifiers)

    def __str__(self) -> str:
        return ",".join(str(spec) for spec in self.specifiers)


@dataclass(frozen=True)
class Conflict:
    """Requirements on ``package`` that no available version satisfies."""

    package: str
    requirements: tuple[tuple[str, SpecifierSet], ...]
    available: tuple[Version, ...]

    def explain(self) -> str:
        lines = [f"no version of {self.package!r} satisfies all requirements:"]
        for requester, spec in self.requirements:
            lines.append(f"  - {requester} requires {self.package}{str(spec) or ' (any version)'}")
        if self.available:
            versions = ", ".join(str(version) for version in sorted(self.available))
            lines.append(f"  available versions: {versions}")
        else:
            lines.append("  available versions: none")
        return "\n".join(lines)


class ResolutionError(Exception):
    """Raised when the requirements cannot be satisfied."""

    def __init__(self, conflict: Conflict) -> None:
        super().__init__(conflict.explain())
        self.conflict = conflict


Constraints = dict[str, tuple[tuple[str, SpecifierSet], ...]]


class _Resolver:
    def __init__(self, index: Mapping[str, Mapping[str, Mapping[str, str]]]) -> None:
        self._index: dict[str, dict[Version, dict[str, SpecifierSet]]] = {}
        for name, releases in index.items():
            self._index[canonicalize_name(name)] = {
                Version.parse(version): {
                    canonicalize_name(dep): SpecifierSet.parse(spec)
                    for dep, spec in deps.items()
                }
                for version, deps in releases.items()
            }
        self.first_conflict: Conflict | None = None

    def _available(self, name: str) -> tuple[Version, ...]:
        return tuple(sorted(self._index.get(name, {}), reverse=True))

    def _record(self, name: str, requirements: tuple[tuple[str, SpecifierSet], ...]) -> None:
        if self.first_conflict is None:
            self.first_conflict = Conflict(name, requirements, self._available(name))

    def _candidates(self, name: str, requirements: tuple[tuple[str, SpecifierSet], ...]) -> list[Version]:
        prereleases = any(spec.allows_prereleases for _, spec in requirements)
        return [
            version
            for version in self._available(name)
            if all(spec.contains(version, prereleases) for _, spec in requirements)
        ]

    def solve(self, pinned: dict[str, Version], constraints: Constraints) -> dict[str, Version] | None:
        pending = sorted(name for name in constraints if name not in pinned)
        if not pending:
            return pinned
        name = pending[0]
        requirements = constraints[name]
        candidates = self._candidates(name, requirements)
        if not candidates:
            self._record(name, requirements)
            return None
        for version in candidates:
            chosen = {**pinned, name: version}
            requester = f"{name}=={version}"
            extended = dict(constraints)
            consistent = True
            for dep, spec in sorted(self._index[name][version].items()):
                extended[dep] = extended.get(dep, ()) + ((requester, spec),)
                if dep in chosen and chosen[dep] not in self._candidates(dep, extended[dep]):
                    self._record(dep, extended[dep])
                    consistent = False
                    break
            if consistent:
                result = self.solve(chosen, extended)
                if result is not None:
                    return result
        return None


def resolve(
    requirements: Mapping[str, str],
    index: Mapping[str, Mapping[str, Mapping[str, str]]],
) -> dict[str, Version]:
    """Pick the highest compatible version of every transitively required package.

    ``requirements`` maps root project names to specifier strings (``""``
    accepts any version).  The result maps canonical names to the chosen
    :class:`Version`, sorted by name.  Raises :class:`ResolutionError`
    describing the first conflict met when no consistent assignment exists.
    """
    resolver = _Resolver(index)
    constraints: Constraints = {
        canonicalize_name(name): ((_ROOT, SpecifierSet.parse(spec)),)
        for name, spec in requirements.items()
    }
    result = resolver.solve({}, constraints)
    if result is None:
        assert resolver.first_conflict is not None
        raise ResolutionError(resolver.first_conflict)
    return dict(sorted(result.items()))
