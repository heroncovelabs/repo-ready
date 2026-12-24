"""Deterministic PEP 440 version constraints and backtracking resolution.

Versions follow PEP 440 (epoch, release, pre-, post- and dev-releases and
local labels) and specifiers support ``==``, ``!=``, ``>=``, ``<=``, ``>``,
``<`` and ``~=``, including ``==X.*`` / ``!=X.*`` prefix matching.

:func:`resolve` selects the highest compatible version of every package
reachable from the root requirements.  Packages are visited in normalised
name order and candidates from newest to oldest, so the same inputs always
produce the same result.  When no assignment exists a
:class:`ResolutionError` lists every conflict met while backtracking.

Only the standard library is used.
"""

from __future__ import annotations

import functools
import re
from collections.abc import Mapping
from dataclasses import dataclass, field

__all__ = [
    "Conflict",
    "Constraint",
    "ResolutionError",
    "Specifier",
    "SpecifierSet",
    "Version",
    "normalize_name",
    "resolve",
]

_VERSION_RE = re.compile(
    r"""
    v?
    (?:(?P<epoch>\d+)!)?
    (?P<release>\d+(?:\.\d+)*)
    (?:[-_.]?(?P<pre_l>alpha|beta|preview|pre|rc|a|b|c)[-_.]?(?P<pre_n>\d+)?)?
    (?:-(?P<post_n1>\d+)|[-_.]?(?P<post_l>post|rev|r)[-_.]?(?P<post_n2>\d+)?)?
    (?:[-_.]?(?P<dev_l>dev)[-_.]?(?P<dev_n>\d+)?)?
    (?:\+(?P<local>[a-z0-9]+(?:[-_.][a-z0-9]+)*))?
    """,
    re.VERBOSE,
)
_SPECIFIER_RE = re.compile(r"(?P<op>~=|==|!=|<=|>=|<|>)\s*(?P<version>[^\s,]+)")
_NAME_SEPARATOR_RE = re.compile(r"[-_.]+")
_PRE_LABELS = {"a": "a", "alpha": "a", "b": "b", "beta": "b", "rc": "rc", "c": "rc", "pre": "rc", "preview": "rc"}
_PRE_RANK = {"a": 0, "b": 1, "rc": 2}


def normalize_name(name: str) -> str:
    """Return the PEP 503 normalised form of a project name."""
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
        match = _VERSION_RE.fullmatch(text.strip().lower())
        if match is None:
            raise ValueError(f"invalid PEP 440 version: {text!r}")
        pre = None
        if match["pre_l"]:
            pre = (_PRE_LABELS[match["pre_l"]], int(match["pre_n"] or 0))
        post = None
        if match["post_n1"] is not None:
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
            local=re.sub(r"[-_]", ".", local) if local else None,
        )

    @property
    def public(self) -> Version:
        """The version without its local label."""
        return Version(self.epoch, self.release, self.pre, self.post, self.dev)

    @property
    def is_prerelease(self) -> bool:
        return self.pre is not None or self.dev is not None

    def release_prefix_matches(self, prefix: Version) -> bool:
        """Return whether this version starts with ``prefix``'s epoch and release."""
        size = len(prefix.release)
        padded = self.release + (0,) * max(0, size - len(self.release))
        return self.epoch == prefix.epoch and padded[:size] == prefix.release

    def _key(self) -> tuple:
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
            local_key: tuple = (0, ())
        else:
            segments = tuple(
                (1, int(part), "") if part.isdigit() else (0, 0, part) for part in self.local.split(".")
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
            text += f"+{self.local}"
        return text


@dataclass(frozen=True)
class Specifier:
    """A single version clause such as ``>=1.2`` or ``~=2.0``."""

    operator: str
    version: Version
    wildcard: bool = False

    @classmethod
    def parse(cls, text: str) -> Specifier:
        match = _SPECIFIER_RE.fullmatch(text.strip())
        if match is None:
            raise ValueError(f"invalid version specifier: {text!r}")
        op, raw = match["op"], match["version"]
        wildcard = raw.endswith(".*")
        if wildcard:
            if op not in ("==", "!="):
                raise ValueError(f"wildcard only allowed with == or !=: {text!r}")
            raw = raw[:-2]
        version = Version.parse(raw)
        if op == "~=" and len(version.release) < 2:
            raise ValueError(f"~= requires at least two release segments: {text!r}")
        return cls(op, version, wildcard)

    def contains(self, candidate: Version) -> bool:
        spec = self.version
        if self.operator in ("==", "!="):
            if self.wildcard:
                matched = candidate.release_prefix_matches(spec)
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
        if self.operator == "<":
            # <V excludes pre-releases of V itself unless V is a pre-release.
            same_release = public.release_prefix_matches(Version(spec.epoch, spec.release))
            return public < spec and (spec.is_prerelease or not (public.is_prerelease and same_release))
        if self.operator == ">":
            # >V excludes post-releases of V itself unless V is a post-release.
            same_base = Version(public.epoch, public.release, public.pre) == Version(spec.epoch, spec.release, spec.pre)
            return public > spec and (spec.post is not None or not (public.post is not None and same_base))
        # ~=X.Y means >=X.Y together with ==X.*
        prefix = Version(spec.epoch, spec.release[:-1])
        return public >= spec and public.release_prefix_matches(prefix)

    def __str__(self) -> str:
        return f"{self.operator}{self.version}{'.*' if self.wildcard else ''}"


@dataclass(frozen=True)
class SpecifierSet:
    """A comma separated conjunction of specifiers; empty matches everything."""

    specifiers: tuple[Specifier, ...] = ()

    @classmethod
    def parse(cls, text: str) -> SpecifierSet:
        parts = [part for part in (chunk.strip() for chunk in text.split(",")) if part]
        return cls(tuple(Specifier.parse(part) for part in parts))

    def contains(self, candidate: Version) -> bool:
        return all(spec.contains(candidate) for spec in self.specifiers)

    def __str__(self) -> str:
        return ",".join(str(spec) for spec in self.specifiers) or "*"


@dataclass(frozen=True)
class Constraint:
    """A specifier set together with who imposed it (``root`` or ``pkg version``)."""

    specifier: SpecifierSet
    origin: str

    def __str__(self) -> str:
        return f"{self.specifier} (required by {self.origin})"


@dataclass(frozen=True)
class Conflict:
    """One dead end met during resolution."""

    package: str
    detail: str

    def __str__(self) -> str:
        return f"{self.package}: {self.detail}"


class ResolutionError(Exception):
    """Raised when the requirements cannot be satisfied together."""

    def __init__(self, conflicts: tuple[Conflict, ...]) -> None:
        self.conflicts = conflicts
        lines = "\n".join(f"  - {conflict}" for conflict in conflicts)
        super().__init__(f"unable to resolve dependencies:\n{lines}")


Index = Mapping[str, Mapping[str, Mapping[str, str]]]
"""``{package: {version: {dependency: specifier}}}``."""


@dataclass
class _Resolver:
    packages: dict[str, dict[Version, dict[str, SpecifierSet]]]
    conflicts: list[Conflict] = field(default_factory=list)

    def record(self, package: str, detail: str) -> None:
        conflict = Conflict(package, detail)
        if conflict not in self.conflicts:
            self.conflicts.append(conflict)

    def solve(
        self, pins: dict[str, Version], constraints: dict[str, tuple[Constraint, ...]]
    ) -> dict[str, Version] | None:
        pending = sorted(name for name in constraints if name not in pins)
        if not pending:
            return pins
        name = pending[0]
        required = constraints[name]
        wanted = ", ".join(str(constraint) for constraint in required)
        available = self.packages.get(name)
        if available is None:
            self.record(name, f"package is not in the index; wanted {wanted}")
            return None
        candidates = sorted(
            (version for version in available if all(c.specifier.contains(version) for c in required)),
            reverse=True,
        )
        if not candidates:
            listed = ", ".join(str(version) for version in sorted(available)) or "none"
            self.record(name, f"no version satisfies {wanted}; available: {listed}")
            return None
        for version in candidates:
            origin = f"{name} {version}"
            extended = dict(constraints)
            clashes = []
            for dependency, specifier in sorted(available[version].items()):
                extended[dependency] = extended.get(dependency, ()) + (Constraint(specifier, origin),)
                pinned = pins.get(dependency)
                if pinned is not None and not specifier.contains(pinned):
                    clashes.append(f"{dependency} {pinned} was selected but {origin} requires {dependency}{specifier}")
            if clashes:
                for clash in clashes:
                    self.record(name, clash)
                continue
            result = self.solve({**pins, name: version}, extended)
            if result is not None:
                return result
        return None


def resolve(requirements: Mapping[str, str], index: Index) -> dict[str, Version]:
    """Resolve ``requirements`` against ``index`` choosing the highest compatible versions.

    ``requirements`` maps root package names to specifier strings (``""`` for
    any version).  Returns ``{normalised name: Version}`` sorted by name and
    raises :class:`ResolutionError` when no consistent assignment exists.
    """
    packages = {
        normalize_name(package): {
            Version.parse(version): {
                normalize_name(dependency): SpecifierSet.parse(specifier)
                for dependency, specifier in dependencies.items()
            }
            for version, dependencies in versions.items()
        }
        for package, versions in index.items()
    }
    roots = {
        normalize_name(name): (Constraint(SpecifierSet.parse(specifier), "root"),)
        for name, specifier in requirements.items()
    }
    resolver = _Resolver(packages)
    result = resolver.solve({}, roots)
    if result is None:
        raise ResolutionError(tuple(resolver.conflicts))
    return dict(sorted(result.items()))
