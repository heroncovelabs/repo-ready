"""PEP 440 version constraints and a deterministic backtracking resolver.

Versions follow the public PEP 440 scheme (``[N!]N(.N)*[{a|b|rc}N][.postN][.devN]
[+local]``) including the usual alternate spellings (``alpha``, ``-1`` post
releases, ``v`` prefix, ...).  Specifiers support ``==``, ``!=``, ``>=``,
``<=``, ``>``, ``<`` and ``~=``; ``==`` and ``!=`` also accept ``.*`` prefix
matches.

:func:`resolve` walks a package index of the form::

    {"pkg": {"1.0": ["dep>=2", ...], "2.0": [...]}, ...}

and selects the highest version of every package that satisfies all
constraints placed on it, backtracking through older versions on conflict.
When no assignment exists a :class:`ResolutionError` explains which
requirements clash.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from functools import total_ordering

__all__ = [
    "Conflict",
    "InvalidRequirement",
    "InvalidSpecifier",
    "InvalidVersion",
    "Requirement",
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
    (?:(?P<epoch>\d+)!)?
    (?P<release>\d+(?:\.\d+)*)
    (?:[-_.]?(?P<pre_tag>alpha|beta|preview|pre|a|b|c|rc)[-_.]?(?P<pre_num>\d+)?)?
    (?:-(?P<post_implicit>\d+)|[-_.]?(?:post|rev|r)[-_.]?(?P<post_num>\d+)?(?P<post_flag>))?
    (?:[-_.]?dev[-_.]?(?P<dev_num>\d+)?(?P<dev_flag>))?
    (?:\+(?P<local>[a-z0-9]+(?:[-_.][a-z0-9]+)*))?
    """,
    re.VERBOSE,
)
_PRE_TAGS = {"alpha": "a", "a": "a", "beta": "b", "b": "b", "c": "rc", "pre": "rc", "preview": "rc", "rc": "rc"}
_PRE_ORDER = {"a": 0, "b": 1, "rc": 2}
_SPECIFIER_RE = re.compile(r"\s*(?P<op>~=|==|!=|<=|>=|<|>)\s*(?P<version>[^\s,]+)\s*")
_REQUIREMENT_RE = re.compile(r"\s*(?P<name>[A-Za-z0-9](?:[A-Za-z0-9._-]*[A-Za-z0-9])?)\s*(?P<spec>.*)")
_NAME_SEPARATOR_RE = re.compile(r"[-_.]+")
_ROOT = "<root>"


class InvalidVersion(ValueError):
    """Raised when a string is not a valid PEP 440 version."""


class InvalidSpecifier(ValueError):
    """Raised when a version specifier cannot be parsed."""


class InvalidRequirement(ValueError):
    """Raised when a requirement string cannot be parsed."""


def canonicalize_name(name: str) -> str:
    """Normalise a project name per PEP 503 (``Foo_Bar`` -> ``foo-bar``)."""
    return _NAME_SEPARATOR_RE.sub("-", name).lower()


@total_ordering
@dataclass(frozen=True, eq=False)
class Version:
    """A parsed PEP 440 version; compares and hashes by PEP 440 ordering."""

    epoch: int
    release: tuple[int, ...]
    pre: tuple[str, int] | None = None
    post: int | None = None
    dev: int | None = None
    local: tuple[int | str, ...] = ()

    @classmethod
    def parse(cls, text: str) -> Version:
        match = _VERSION_RE.fullmatch(text.strip().lower())
        if match is None:
            raise InvalidVersion(f"invalid PEP 440 version: {text!r}")
        groups = match.groupdict()
        pre = None
        if groups["pre_tag"]:
            pre = (_PRE_TAGS[groups["pre_tag"]], int(groups["pre_num"] or 0))
        post = None
        if groups["post_implicit"] is not None:
            post = int(groups["post_implicit"])
        elif groups["post_flag"] is not None:
            post = int(groups["post_num"] or 0)
        dev = int(groups["dev_num"] or 0) if groups["dev_flag"] is not None else None
        local: tuple[int | str, ...] = ()
        if groups["local"]:
            local = tuple(
                int(part) if part.isdigit() else part
                for part in _NAME_SEPARATOR_RE.split(groups["local"])
            )
        return cls(
            epoch=int(groups["epoch"] or 0),
            release=tuple(int(part) for part in groups["release"].split(".")),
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
        """This version without its local segment."""
        return Version(self.epoch, self.release, self.pre, self.post, self.dev)

    @property
    def base(self) -> Version:
        """Epoch and release only (no pre, post, dev or local segments)."""
        return Version(self.epoch, self.release)

    def _key(self) -> tuple:
        release = list(self.release)
        while len(release) > 1 and release[-1] == 0:
            release.pop()
        # Dev-only releases sort before pre-releases; finals sort after them.
        if self.pre is not None:
            pre = (1, _PRE_ORDER[self.pre[0]], self.pre[1])
        elif self.dev is not None and self.post is None:
            pre = (0, 0, 0)
        else:
            pre = (2, 0, 0)
        post = -1 if self.post is None else self.post
        dev = float("inf") if self.dev is None else self.dev
        # Alphanumeric local segments sort before numeric ones.
        local = tuple((1, part, "") if isinstance(part, int) else (0, 0, part) for part in self.local)
        return (self.epoch, tuple(release), pre, post, dev, local)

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


def _padded(release: tuple[int, ...], length: int) -> tuple[int, ...]:
    return release + (0,) * (length - len(release))


@dataclass(frozen=True)
class Specifier:
    """A single clause such as ``>=1.2`` or ``==2.*``."""

    operator: str
    version: str

    @classmethod
    def parse(cls, text: str) -> Specifier:
        match = _SPECIFIER_RE.fullmatch(text)
        if match is None:
            raise InvalidSpecifier(f"invalid version specifier: {text!r}")
        spec = cls(match["op"], match["version"])
        try:
            if spec.is_wildcard:
                if spec.operator not in ("==", "!="):
                    raise InvalidSpecifier(f"'.*' is only allowed with == and !=: {text!r}")
                prefix = Version.parse(spec.version[:-2])
                if str(prefix) != str(prefix.base):
                    raise InvalidSpecifier(f"'.*' may only follow release segments: {text!r}")
            else:
                target = Version.parse(spec.version)
                if spec.operator == "~=" and len(target.release) < 2:
                    raise InvalidSpecifier(f"~= requires at least two release segments: {text!r}")
        except InvalidVersion as exc:
            raise InvalidSpecifier(f"invalid version specifier: {text!r}") from exc
        return spec

    @property
    def is_wildcard(self) -> bool:
        return self.version.endswith(".*")

    @property
    def is_prerelease(self) -> bool:
        return not self.is_wildcard and Version.parse(self.version).is_prerelease

    def contains(self, candidate: Version) -> bool:
        if self.is_wildcard:
            matched = self._prefix_match(candidate, Version.parse(self.version[:-2]))
            return matched if self.operator == "==" else not matched
        target = Version.parse(self.version)
        if self.operator == "~=":
            prefix = Version(target.epoch, target.release[:-1])
            return candidate >= target and self._prefix_match(candidate, prefix)
        if self.operator in ("==", "!="):
            # A specifier without a local segment ignores the candidate's one.
            compared = candidate if target.local else candidate.public
            return (compared == target) == (self.operator == "==")
        if self.operator == ">=":
            return candidate.public >= target
        if self.operator == "<=":
            return candidate.public <= target
        if self.operator == "<":
            # <V excludes pre-releases of V unless V is itself a pre-release.
            if not target.is_prerelease and candidate.is_prerelease and candidate.base == target.base:
                return False
            return candidate.public < target
        # >V excludes post-releases of V unless V is itself a post-release.
        if target.post is None and candidate.post is not None and candidate.base == target.base:
            return False
        return candidate.public > target

    @staticmethod
    def _prefix_match(candidate: Version, prefix: Version) -> bool:
        length = len(prefix.release)
        return candidate.epoch == prefix.epoch and _padded(candidate.release, length)[:length] == prefix.release

    def __str__(self) -> str:
        return f"{self.operator}{self.version}"


@dataclass(frozen=True)
class SpecifierSet:
    """A comma separated conjunction of :class:`Specifier` clauses."""

    specifiers: tuple[Specifier, ...] = ()

    @classmethod
    def parse(cls, text: str) -> SpecifierSet:
        if not text.strip():
            return cls()
        return cls(tuple(Specifier.parse(part) for part in text.split(",")))

    def contains(self, candidate: Version, prereleases: bool | None = None) -> bool:
        """Whether ``candidate`` satisfies every clause.

        Pre-releases are rejected unless ``prereleases`` is true or, when it
        is ``None``, one of the clauses itself names a pre-release.
        """
        if prereleases is None:
            prereleases = any(spec.is_prerelease for spec in self.specifiers)
        if candidate.is_prerelease and not prereleases:
            return False
        return all(spec.contains(candidate) for spec in self.specifiers)

    def __str__(self) -> str:
        return ",".join(str(spec) for spec in self.specifiers)


@dataclass(frozen=True)
class Requirement:
    """A canonical project name with an optional :class:`SpecifierSet`."""

    name: str
    specifier: SpecifierSet = field(default_factory=SpecifierSet)

    @classmethod
    def parse(cls, text: str) -> Requirement:
        match = _REQUIREMENT_RE.fullmatch(text)
        if match is None:
            raise InvalidRequirement(f"invalid requirement: {text!r}")
        try:
            specifier = SpecifierSet.parse(match["spec"])
        except InvalidSpecifier as exc:
            raise InvalidRequirement(f"invalid requirement: {text!r}: {exc}") from exc
        return cls(canonicalize_name(match["name"]), specifier)

    def __str__(self) -> str:
        return f"{self.name}{self.specifier}"


@dataclass(frozen=True)
class Conflict:
    """Requirements on ``package`` that no available version satisfies together."""

    package: str
    demands: tuple[tuple[str, Requirement], ...]
    available: tuple[Version, ...]

    def explain(self) -> str:
        lines = [f"no version of {self.package!r} satisfies all requirements:"]
        lines.extend(f"  - {origin} requires {requirement}" for origin, requirement in self.demands)
        if self.available:
            lines.append("  available versions: " + ", ".join(str(v) for v in self.available))
        else:
            lines.append("  no versions are available in the index")
        return "\n".join(lines)


class ResolutionError(Exception):
    """Raised when the requirements cannot be satisfied simultaneously."""

    def __init__(self, conflict: Conflict) -> None:
        super().__init__(conflict.explain())
        self.conflict = conflict


Index = Mapping[str, Mapping[str, Iterable[str]]]
_Demand = tuple[str, Requirement]


class _Resolver:
    def __init__(self, index: Index) -> None:
        self._versions: dict[str, list[tuple[Version, tuple[Requirement, ...]]]] = {}
        for name, releases in index.items():
            entries = [
                (Version.parse(version), tuple(Requirement.parse(dep) for dep in deps))
                for version, deps in releases.items()
            ]
            self._versions.setdefault(canonicalize_name(name), []).extend(entries)
        for entries in self._versions.values():
            entries.sort(key=lambda entry: entry[0], reverse=True)
        self.first_conflict: Conflict | None = None

    def solve(
        self,
        pending: tuple[_Demand, ...],
        pins: dict[str, Version],
        demands: tuple[_Demand, ...],
    ) -> dict[str, Version] | None:
        if not pending:
            return pins
        (origin, requirement), rest = pending[0], pending[1:]
        demands += ((origin, requirement),)
        name = requirement.name
        on_name = [req for _, req in demands if req.name == name]
        if name in pins:
            if requirement.specifier.contains(pins[name], prereleases=True):
                return self.solve(rest, pins, demands)
            self._record(name, demands)
            return None
        candidates = [
            (version, deps)
            for version, deps in self._versions.get(name, [])
            if all(req.specifier.contains(version) for req in on_name)
        ]
        if not candidates:
            self._record(name, demands)
            return None
        for version, deps in candidates:
            parent = f"{name} {version}"
            result = self.solve(
                rest + tuple((parent, dep) for dep in deps),
                {**pins, name: version},
                demands,
            )
            if result is not None:
                return result
        return None

    def _record(self, name: str, demands: tuple[_Demand, ...]) -> None:
        if self.first_conflict is not None:
            return
        self.first_conflict = Conflict(
            package=name,
            demands=tuple(demand for demand in demands if demand[1].name == name),
            available=tuple(sorted(version for version, _ in self._versions.get(name, []))),
        )


def resolve(requirements: Iterable[str], index: Index) -> dict[str, Version]:
    """Pick the highest compatible version of every transitively required package.

    ``index`` maps project names to ``{version: [requirement, ...]}``.  Root
    requirements are processed in order and dependencies breadth first, so
    the result is deterministic.  Returns a name-sorted mapping of canonical
    names to the selected versions; raises :class:`ResolutionError` with the
    first conflict met when no consistent selection exists.
    """
    resolver = _Resolver(index)
    roots = tuple((_ROOT, Requirement.parse(text)) for text in requirements)
    result = resolver.solve(roots, {}, ())
    if result is None:
        assert resolver.first_conflict is not None
        raise ResolutionError(resolver.first_conflict)
    return dict(sorted(result.items()))
