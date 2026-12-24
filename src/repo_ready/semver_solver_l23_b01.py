"""PEP 440 version parsing, specifier evaluation and backtracking resolution.

Only the Python standard library is used.  Three layers are provided:

* :class:`Version` parses and totally orders PEP 440 versions (epochs,
  release segments, ``a``/``b``/``rc`` pre-releases, post- and
  dev-releases and local labels), accepting the usual spelling variants
  such as ``1.0-alpha.1`` or ``v2.0.post``.
* :class:`Specifier` and :class:`SpecifierSet` evaluate the comparison
  operators ``==``, ``!=``, ``>=``, ``<=``, ``>``, ``<`` and ``~=``
  (including ``==X.*`` / ``!=X.*`` prefix matching).
* :func:`resolve` walks a package index with depth-first backtracking,
  pinning every package in the transitive graph to its highest compatible
  version.  When no assignment exists a :class:`ResolutionError` explains
  which constraints collided.

Resolution is deterministic: packages are pinned in order of fewest
remaining candidates (ties broken by normalised name) and candidates are
tried from highest to lowest version.
"""

from __future__ import annotations

import functools
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass

__all__ = [
    "Conflict",
    "InvalidSpecifier",
    "InvalidVersion",
    "ResolutionError",
    "Specifier",
    "SpecifierSet",
    "Version",
    "normalize_name",
    "parse_requirement",
    "resolve",
]

_VERSION_RE = re.compile(
    r"""
    v?
    (?:(?P<epoch>\d+)!)?
    (?P<release>\d+(?:\.\d+)*)
    (?:[-_.]?(?P<pre_l>alpha|a|beta|b|preview|pre|c|rc)[-_.]?(?P<pre_n>\d+)?)?
    (?:-(?P<post_n1>\d+)|[-_.]?(?P<post_l>post|rev|r)[-_.]?(?P<post_n2>\d+)?)?
    (?:[-_.]?(?P<dev_l>dev)[-_.]?(?P<dev_n>\d+)?)?
    (?:\+(?P<local>[a-z0-9]+(?:[-_.][a-z0-9]+)*))?
    """,
    re.VERBOSE,
)
_PRE_ALIASES = {"alpha": "a", "beta": "b", "c": "rc", "pre": "rc", "preview": "rc"}
_SPECIFIER_RE = re.compile(r"(?P<op>~=|==|!=|<=|>=|<|>)\s*(?P<version>[^\s,;]+)")
_REQUIREMENT_RE = re.compile(
    r"(?P<name>[A-Za-z0-9](?:[A-Za-z0-9._-]*[A-Za-z0-9])?)\s*"
    r"(?:\[[^\]]*\])?\s*(?P<specs>[^;]*)(?:;.*)?"
)
_NAME_SEPARATOR_RE = re.compile(r"[-_.]+")


class InvalidVersion(ValueError):
    """Raised when a string is not a valid PEP 440 version."""


class InvalidSpecifier(ValueError):
    """Raised when a string is not a valid version specifier."""


def normalize_name(name: str) -> str:
    """Normalise a project name per PEP 503 (``Foo_Bar`` -> ``foo-bar``)."""
    return _NAME_SEPARATOR_RE.sub("-", name.strip()).lower()


def _local_key(local: tuple[str, ...]) -> tuple[tuple[int, int | str], ...]:
    # PEP 440: numeric local segments sort after alphanumeric ones.
    return tuple((1, int(part)) if part.isdigit() else (0, part) for part in local)


@functools.total_ordering
@dataclass(frozen=True, eq=False)
class Version:
    """A parsed PEP 440 version with PEP 440 ordering and equality."""

    epoch: int
    release: tuple[int, ...]
    pre: tuple[str, int] | None = None
    post: int | None = None
    dev: int | None = None
    local: tuple[str, ...] = ()

    @classmethod
    def parse(cls, text: str) -> Version:
        match = _VERSION_RE.fullmatch(text.strip().lower())
        if match is None:
            raise InvalidVersion(f"invalid version: {text!r}")
        pre = None
        if match["pre_l"]:
            pre = (_PRE_ALIASES.get(match["pre_l"], match["pre_l"]), int(match["pre_n"] or 0))
        post = None
        if match["post_n1"]:
            post = int(match["post_n1"])
        elif match["post_l"]:
            post = int(match["post_n2"] or 0)
        dev = int(match["dev_n"] or 0) if match["dev_l"] else None
        local = tuple(re.split(r"[-_.]", match["local"])) if match["local"] else ()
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
        """The epoch and release segment only (``1.2rc1.post3`` -> ``1.2``)."""
        return Version(self.epoch, self.release)

    def _key(self) -> tuple[object, ...]:
        release = list(self.release)
        while len(release) > 1 and release[-1] == 0:
            release.pop()
        # Sentinels: a dev-only release sorts before its pre-releases, a
        # final release after them; missing post sorts first, missing dev last.
        if self.pre is not None:
            pre: tuple[int, str, int] = (1, *self.pre)
        elif self.post is None and self.dev is not None:
            pre = (0, "", 0)
        else:
            pre = (2, "", 0)
        post = (0, 0) if self.post is None else (1, self.post)
        dev = (1, 0) if self.dev is None else (0, self.dev)
        return (self.epoch, tuple(release), pre, post, dev, _local_key(self.local))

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
        if self.local:
            text += "+" + ".".join(self.local)
        return text


def _padded(release: tuple[int, ...], length: int) -> tuple[int, ...]:
    return release + (0,) * (length - len(release))


@dataclass(frozen=True)
class Specifier:
    """A single ``<op><version>`` clause such as ``>=1.2`` or ``==2.*``."""

    operator: str
    version: str

    @classmethod
    def parse(cls, text: str) -> Specifier:
        match = _SPECIFIER_RE.fullmatch(text.strip())
        if match is None:
            raise InvalidSpecifier(f"invalid specifier: {text!r}")
        specifier = cls(match["op"], match["version"])
        wildcard = specifier.version.endswith(".*")
        if wildcard and specifier.operator not in ("==", "!="):
            raise InvalidSpecifier(f"wildcard not allowed with {specifier.operator}: {text!r}")
        target = specifier._target()
        if specifier.operator == "~=" and len(target.release) < 2:
            raise InvalidSpecifier(f"~= needs at least two release segments: {text!r}")
        return specifier

    def _target(self) -> Version:
        try:
            return Version.parse(self.version.removesuffix(".*"))
        except InvalidVersion as exc:
            raise InvalidSpecifier(f"invalid specifier: {self}") from exc

    def contains(self, version: Version | str) -> bool:
        """Return whether ``version`` satisfies this clause."""
        candidate = Version.parse(version) if isinstance(version, str) else version
        target = self._target()
        op = self.operator
        if op in ("==", "!=") and self.version.endswith(".*"):
            prefix = target.release
            matched = candidate.epoch == target.epoch and (
                _padded(candidate.release, len(prefix))[: len(prefix)] == prefix
            )
            return matched if op == "==" else not matched
        if op == "==":
            # A specifier without a local label matches any local variant.
            return (candidate if target.local else candidate.public) == target
        if op == "!=":
            return (candidate if target.local else candidate.public) != target
        public = candidate.public
        if op == "~=":
            prefix = target.release[:-1]
            return (
                public >= target
                and public.epoch == target.epoch
                and _padded(public.release, len(prefix))[: len(prefix)] == prefix
            )
        if op == ">=":
            return public >= target
        if op == "<=":
            return public <= target
        if op == ">":
            # ">1.7" must not admit 1.7.post1 unless the target is itself a post-release.
            if target.post is None and public.base == target.base and public.post is not None:
                return False
            return public > target
        # op == "<": "<1.7" must not admit 1.7 pre-releases unless the target is one.
        if not target.is_prerelease and public.is_prerelease and public.base == target.base:
            return False
        return public < target

    def __str__(self) -> str:
        return f"{self.operator}{self.version}"


@dataclass(frozen=True)
class SpecifierSet:
    """A comma separated conjunction of :class:`Specifier` clauses.

    An empty set matches every version.
    """

    specifiers: tuple[Specifier, ...] = ()

    @classmethod
    def parse(cls, text: str) -> SpecifierSet:
        clauses = [part for part in (piece.strip() for piece in text.split(",")) if part]
        return cls(tuple(Specifier.parse(clause) for clause in clauses))

    @property
    def mentions_prerelease(self) -> bool:
        return any(spec._target().is_prerelease for spec in self.specifiers)

    def contains(self, version: Version | str) -> bool:
        candidate = Version.parse(version) if isinstance(version, str) else version
        return all(spec.contains(candidate) for spec in self.specifiers)

    def __str__(self) -> str:
        return ",".join(str(spec) for spec in self.specifiers)


def parse_requirement(text: str) -> tuple[str, SpecifierSet]:
    """Split ``name[extras] specs ; markers`` into a normalised name and specifiers.

    Extras and environment markers are accepted but ignored.
    """
    match = _REQUIREMENT_RE.fullmatch(text.strip())
    if match is None:
        raise InvalidSpecifier(f"invalid requirement: {text!r}")
    return normalize_name(match["name"]), SpecifierSet.parse(match["specs"])


@dataclass(frozen=True)
class Conflict:
    """Constraints on ``package`` that no available version satisfies.

    ``constraints`` pairs each requirer (``"<root>"`` for top-level
    requirements, otherwise ``"name==version"``) with the specifier it
    imposed; ``available`` lists every version known to the index.
    """

    package: str
    constraints: tuple[tuple[str, str], ...]
    available: tuple[str, ...]

    def explain(self) -> str:
        lines = [f"no version of {self.package!r} satisfies all constraints:"]
        for origin, spec in self.constraints:
            lines.append(f"  - {origin} requires {self.package}{spec or ' (any version)'}")
        available = ", ".join(self.available) if self.available else "none"
        lines.append(f"  available versions: {available}")
        return "\n".join(lines)


class ResolutionError(Exception):
    """Raised when the requirements cannot be satisfied by the index."""

    def __init__(self, conflict: Conflict) -> None:
        super().__init__(conflict.explain())
        self.conflict = conflict


Index = Mapping[str, Mapping[str, Mapping[str, str]]]
"""``package -> version -> {dependency: specifier}``."""

_ROOT = "<root>"
_Constraints = dict[str, tuple[tuple[str, SpecifierSet], ...]]


class _Resolver:
    def __init__(self, index: Index, allow_prereleases: bool) -> None:
        self._allow_prereleases = allow_prereleases
        self._index: dict[str, dict[Version, tuple[str, Mapping[str, str]]]] = {}
        for name, versions in index.items():
            entries = self._index.setdefault(normalize_name(name), {})
            for raw, deps in versions.items():
                entries[Version.parse(raw)] = (raw, deps)
        self.first_conflict: Conflict | None = None

    def spelling(self, name: str, version: Version) -> str:
        """The version string exactly as written in the index."""
        return self._index[name][version][0]

    def candidates(self, name: str, constraints: _Constraints) -> list[Version]:
        specs = [spec for _, spec in constraints[name]]
        allow_pre = self._allow_prereleases or any(s.mentions_prerelease for s in specs)
        return sorted(
            (
                version
                for version in self._index.get(name, {})
                if (allow_pre or not version.is_prerelease)
                and all(spec.contains(version) for spec in specs)
            ),
            reverse=True,
        )

    def record_conflict(self, name: str, constraints: _Constraints) -> None:
        if self.first_conflict is None:
            self.first_conflict = Conflict(
                package=name,
                constraints=tuple((origin, str(spec)) for origin, spec in constraints[name]),
                available=tuple(raw for _, (raw, _) in sorted(self._index.get(name, {}).items())),
            )

    def solve(self, pinned: dict[str, Version], constraints: _Constraints) -> dict[str, Version] | None:
        options = {
            name: self.candidates(name, constraints) for name in constraints if name not in pinned
        }
        if not options:
            return pinned
        name = min(options, key=lambda key: (len(options[key]), key))
        if not options[name]:
            self.record_conflict(name, constraints)
            return None
        for version in options[name]:
            origin = f"{name}=={self.spelling(name, version)}"
            extended = dict(constraints)
            for dep_text, spec_text in self._index[name][version][1].items():
                dep = normalize_name(dep_text)
                extended[dep] = extended.get(dep, ()) + ((origin, SpecifierSet.parse(spec_text)),)
            clash = next(
                (
                    dep
                    for dep, chosen in pinned.items()
                    if not all(spec.contains(chosen) for _, spec in extended[dep])
                ),
                None,
            )
            if clash is not None:
                self.record_conflict(clash, extended)
                continue
            result = self.solve({**pinned, name: version}, extended)
            if result is not None:
                return result
        return None


def resolve(
    requirements: Mapping[str, str] | Iterable[str],
    index: Index,
    *,
    allow_prereleases: bool = False,
) -> dict[str, str]:
    """Pin every package reachable from ``requirements`` to its highest compatible version.

    ``requirements`` is either a mapping ``name -> specifier`` or an iterable
    of requirement strings such as ``"requests>=2,<3"``.  ``index`` maps each
    package to its available versions and, per version, its dependencies.
    Pre-releases are only considered when ``allow_prereleases`` is true or a
    constraint on that package names a pre-release.

    Returns a mapping of normalised package name to the chosen version string
    (as spelled in the index), sorted by name.  Raises
    :class:`ResolutionError` describing the first conflict encountered when
    no consistent assignment exists.
    """
    if isinstance(requirements, Mapping):
        parsed = [(normalize_name(name), SpecifierSet.parse(spec)) for name, spec in requirements.items()]
    else:
        parsed = [parse_requirement(text) for text in requirements]
    constraints: _Constraints = {}
    for name, spec in parsed:
        constraints[name] = constraints.get(name, ()) + ((_ROOT, spec),)

    resolver = _Resolver(index, allow_prereleases)
    result = resolver.solve({}, constraints)
    if result is None:
        assert resolver.first_conflict is not None
        raise ResolutionError(resolver.first_conflict)
    return {name: resolver.spelling(name, result[name]) for name in sorted(result)}
