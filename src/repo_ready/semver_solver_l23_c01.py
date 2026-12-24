"""Deterministic PEP 440 version parsing, constraint evaluation and resolution.

Standard library only.  The module offers three layers:

* :class:`Version` parses PEP 440 versions (epoch, release, pre/post/dev
  segments and local labels) and orders them like ``packaging`` does;
* :class:`SpecifierSet` evaluates comma separated constraints built from
  ``==``, ``!=``, ``>=``, ``<=``, ``>``, ``<`` and ``~=`` (``==``/``!=`` accept
  ``.*`` prefix wildcards);
* :func:`resolve` performs a backtracking search over a package index,
  selecting the highest compatible version of every package reachable from
  the root requirements, and raises :class:`ResolutionError` with a readable
  explanation when the constraints are unsatisfiable.

The index passed to :func:`resolve` maps each package name to a mapping of
version strings to that release's dependencies (dependency name to
specifier string)::

    index = {
        "app": {"1.0": {"lib": ">=2.0"}},
        "lib": {"2.0": {}, "2.1": {}},
    }

Package names are normalised per PEP 503 everywhere.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from functools import total_ordering

__all__ = [
    "InvalidSpecifier",
    "InvalidVersion",
    "Requirement",
    "ResolutionError",
    "Specifier",
    "SpecifierSet",
    "Version",
    "normalize_name",
    "resolve",
]


class InvalidVersion(ValueError):
    """Raised when a string is not a valid PEP 440 version."""


class InvalidSpecifier(ValueError):
    """Raised when a string is not a valid version constraint."""


_VERSION_RE = re.compile(
    r"""
    ^\s*v?
    (?:(?P<epoch>[0-9]+)!)?
    (?P<release>[0-9]+(?:\.[0-9]+)*)
    (?:[-_.]?(?P<pre_l>alpha|a|beta|b|preview|pre|c|rc)[-_.]?(?P<pre_n>[0-9]+)?)?
    (?:-(?P<post_n1>[0-9]+)|[-_.]?(?P<post_l>post|rev|r)[-_.]?(?P<post_n2>[0-9]+)?)?
    (?:[-_.]?(?P<dev_l>dev)[-_.]?(?P<dev_n>[0-9]+)?)?
    (?:\+(?P<local>[a-z0-9]+(?:[-_.][a-z0-9]+)*))?
    \s*$
    """,
    re.VERBOSE | re.IGNORECASE,
)

_PRE_ALIASES = {"alpha": "a", "a": "a", "beta": "b", "b": "b", "c": "rc", "pre": "rc", "preview": "rc", "rc": "rc"}

# Sentinels used to build ordering keys.
_NEG_INF = (-1,)
_POS_INF = (1,)


def normalize_name(name: str) -> str:
    """Return the PEP 503 normalised form of a project name."""
    return re.sub(r"[-_.]+", "-", name.strip()).lower()


@total_ordering
class Version:
    """A parsed PEP 440 version with PEP 440 ordering semantics."""

    __slots__ = ("epoch", "release", "pre", "post", "dev", "local", "_key")

    def __init__(self, text: str) -> None:
        match = _VERSION_RE.match(text)
        if not match:
            raise InvalidVersion(f"invalid version: {text!r}")
        self.epoch: int = int(match.group("epoch") or 0)
        self.release: tuple[int, ...] = tuple(int(p) for p in match.group("release").split("."))
        pre_l = match.group("pre_l")
        self.pre: tuple[str, int] | None = (
            (_PRE_ALIASES[pre_l.lower()], int(match.group("pre_n") or 0)) if pre_l else None
        )
        if match.group("post_n1") is not None:
            self.post: int | None = int(match.group("post_n1"))
        elif match.group("post_l"):
            self.post = int(match.group("post_n2") or 0)
        else:
            self.post = None
        self.dev: int | None = int(match.group("dev_n") or 0) if match.group("dev_l") else None
        local = match.group("local")
        self.local: tuple[int | str, ...] | None = (
            tuple(int(p) if p.isdigit() else p.lower() for p in re.split(r"[-_.]", local)) if local else None
        )
        self._key = self._compute_key()

    def _compute_key(self) -> tuple:
        release = list(self.release)
        while len(release) > 1 and release[-1] == 0:
            release.pop()
        if self.pre is None and self.post is None and self.dev is not None:
            pre: tuple = _NEG_INF  # 1.0.dev0 sorts before 1.0a0
        elif self.pre is None:
            pre = _POS_INF
        else:
            pre = (0, self.pre[0], self.pre[1])
        post: tuple = _NEG_INF if self.post is None else (0, self.post)
        dev: tuple = _POS_INF if self.dev is None else (0, self.dev)
        if self.local is None:
            local: tuple = ()
        else:
            # Numeric segments sort after alphanumeric ones.
            local = tuple((1, p, "") if isinstance(p, int) else (0, 0, p) for p in self.local)
        return (self.epoch, tuple(release), pre, post, dev, (0,) if self.local is None else (1, local))

    @property
    def is_prerelease(self) -> bool:
        return self.pre is not None or self.dev is not None

    @property
    def public(self) -> str:
        return str(self).split("+", 1)[0]

    @property
    def base_version(self) -> str:
        epoch = f"{self.epoch}!" if self.epoch else ""
        return epoch + ".".join(str(p) for p in self.release)

    def without_local(self) -> Version:
        return Version(self.public)

    def __str__(self) -> str:
        text = self.base_version
        if self.pre is not None:
            text += f"{self.pre[0]}{self.pre[1]}"
        if self.post is not None:
            text += f".post{self.post}"
        if self.dev is not None:
            text += f".dev{self.dev}"
        if self.local is not None:
            text += "+" + ".".join(str(p) for p in self.local)
        return text

    def __repr__(self) -> str:
        return f"Version({str(self)!r})"

    def __hash__(self) -> int:
        return hash(self._key)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Version):
            return NotImplemented
        return self._key == other._key

    def __lt__(self, other: object) -> bool:
        if not isinstance(other, Version):
            return NotImplemented
        return self._key < other._key


_SPEC_RE = re.compile(r"^\s*(?P<op>~=|==|!=|<=|>=|<|>)\s*(?P<version>[^\s,;]+)\s*$")


@dataclass(frozen=True)
class Specifier:
    """A single ``<operator><version>`` constraint."""

    operator: str
    version: str

    @classmethod
    def parse(cls, text: str) -> Specifier:
        match = _SPEC_RE.match(text)
        if not match:
            raise InvalidSpecifier(f"invalid specifier: {text!r}")
        op, version = match.group("op"), match.group("version")
        wildcard = version.endswith(".*")
        if wildcard and op not in ("==", "!="):
            raise InvalidSpecifier(f"wildcard only allowed with == or !=: {text!r}")
        try:
            parsed = Version(version[:-2] if wildcard else version)
        except InvalidVersion as exc:
            raise InvalidSpecifier(f"invalid specifier: {text!r}") from exc
        if op == "~=" and len(parsed.release) < 2:
            raise InvalidSpecifier(f"~= requires at least two release segments: {text!r}")
        if wildcard and parsed.local is not None:
            raise InvalidSpecifier(f"wildcard cannot carry a local label: {text!r}")
        return cls(op, version)

    @property
    def is_wildcard(self) -> bool:
        return self.version.endswith(".*")

    @property
    def target(self) -> Version:
        return Version(self.version[:-2] if self.is_wildcard else self.version)

    @property
    def mentions_prerelease(self) -> bool:
        return self.target.is_prerelease

    def __str__(self) -> str:
        return f"{self.operator}{self.version}"

    def contains(self, version: Version | str) -> bool:
        candidate = version if isinstance(version, Version) else Version(version)
        op = self.operator
        target = self.target
        if op == "~=":
            prefix = list(target.release[:-1])
            upper_ok = _prefix_match(candidate, Version(".".join(map(str, prefix))), target.epoch)
            return upper_ok and candidate.without_local() >= target
        if op in ("==", "!="):
            if self.is_wildcard:
                result = _prefix_match(candidate, target, target.epoch)
            elif target.local is None:
                result = candidate.without_local() == target
            else:
                result = candidate == target
            return result if op == "==" else not result
        public = candidate.without_local()
        if op == ">=":
            return public >= target
        if op == "<=":
            return public <= target
        if op == ">":
            if public <= target:
                return False
            # >1.7 must not match 1.7.post1 unless the target itself is a post-release.
            if target.post is None and public.post is not None and public.base_version == target.base_version:
                return False
            return True
        # op == "<"
        if public >= target:
            return False
        # <1.7 must not match 1.7a1 unless the target itself is a pre-release.
        if not target.is_prerelease and public.is_prerelease and _pad(public.release) == _pad(target.release):
            return False
        return True


def _pad(release: tuple[int, ...], length: int = 0) -> tuple[int, ...]:
    values = list(release)
    while len(values) > 1 and values[-1] == 0:
        values.pop()
    while len(values) < length:
        values.append(0)
    return tuple(values)


def _prefix_match(candidate: Version, prefix: Version, epoch: int) -> bool:
    if candidate.epoch != epoch:
        return False
    wanted = prefix.release
    have = tuple(candidate.release) + (0,) * max(0, len(wanted) - len(candidate.release))
    if have[: len(wanted)] != wanted:
        return False
    # A wildcard on a pre-release prefix (==1.0a1.*) also matches the suffix.
    if prefix.pre is not None:
        return candidate.pre == prefix.pre
    return True


class SpecifierSet:
    """A comma separated conjunction of :class:`Specifier` objects."""

    def __init__(self, text: str | Iterable[Specifier] = "") -> None:
        if isinstance(text, str):
            parts = [p for p in (s.strip() for s in text.split(",")) if p]
            self.specifiers: tuple[Specifier, ...] = tuple(Specifier.parse(p) for p in parts)
        else:
            self.specifiers = tuple(text)

    def __str__(self) -> str:
        return ",".join(sorted(str(s) for s in self.specifiers))

    def __repr__(self) -> str:
        return f"SpecifierSet({str(self)!r})"

    def __and__(self, other: SpecifierSet) -> SpecifierSet:
        return SpecifierSet(self.specifiers + other.specifiers)

    @property
    def mentions_prerelease(self) -> bool:
        return any(s.mentions_prerelease for s in self.specifiers)

    def contains(self, version: Version | str, prereleases: bool | None = None) -> bool:
        candidate = version if isinstance(version, Version) else Version(version)
        allow_pre = self.mentions_prerelease if prereleases is None else prereleases
        if candidate.is_prerelease and not allow_pre:
            return False
        return all(s.contains(candidate) for s in self.specifiers)

    def __contains__(self, version: Version | str) -> bool:
        return self.contains(version)

    def filter(self, versions: Iterable[Version | str], prereleases: bool | None = None) -> list[Version]:
        """Return matching versions, highest first.

        As in pip, pre-releases are only considered when allowed or when no
        final release satisfies the constraints.
        """
        parsed = sorted({v if isinstance(v, Version) else Version(v) for v in versions}, reverse=True)
        matches = [v for v in parsed if self.contains(v, prereleases)]
        if not matches and prereleases is None:
            matches = [v for v in parsed if self.contains(v, True)]
        return matches


_REQ_RE = re.compile(r"^\s*(?P<name>[A-Za-z0-9][A-Za-z0-9._-]*)\s*(?:\[[^\]]*\])?\s*(?P<spec>[^;]*?)\s*(?:;.*)?$")


@dataclass(frozen=True)
class Requirement:
    """A package name plus its constraint, e.g. ``requests>=2,<3``."""

    name: str
    specifier: SpecifierSet = field(default_factory=SpecifierSet, compare=False)

    @classmethod
    def parse(cls, text: str) -> Requirement:
        match = _REQ_RE.match(text)
        if not match:
            raise InvalidSpecifier(f"invalid requirement: {text!r}")
        return cls(normalize_name(match.group("name")), SpecifierSet(match.group("spec")))

    def __str__(self) -> str:
        return f"{self.name}{self.specifier}"


class ResolutionError(Exception):
    """Raised when no assignment of versions satisfies every constraint."""

    def __init__(self, package: str, constraints: list[tuple[str, str]], available: list[str]) -> None:
        self.package = package
        self.constraints = constraints
        self.available = available
        lines = [f"cannot resolve {package!r}: no version satisfies all constraints"]
        for origin, spec in constraints:
            lines.append(f"  - {origin} requires {package}{spec or ' (any)'}")
        lines.append("  available versions: " + (", ".join(available) if available else "none"))
        super().__init__("\n".join(lines))


Index = Mapping[str, Mapping[str, Mapping[str, str]]]
_ROOT = "<root>"


def resolve(
    requirements: Mapping[str, str] | Iterable[str],
    index: Index,
    *,
    prereleases: bool | None = None,
    max_rounds: int = 100_000,
) -> dict[str, Version]:
    """Resolve ``requirements`` against ``index`` with backtracking.

    ``requirements`` is either a mapping of name to specifier string or an
    iterable of requirement strings (``"lib>=1.0"``).  Returns a mapping of
    normalised name to the selected :class:`Version`, sorted by name.  Higher
    versions are always tried first, so the result is the lexicographically
    highest assignment in package-selection order.
    """
    norm_index: dict[str, dict[Version, dict[str, SpecifierSet]]] = {}
    raw_versions: dict[str, dict[Version, str]] = {}
    for name, releases in index.items():
        key = normalize_name(name)
        bucket = norm_index.setdefault(key, {})
        raw = raw_versions.setdefault(key, {})
        for version_text, deps in releases.items():
            version = Version(version_text)
            bucket[version] = {normalize_name(d): SpecifierSet(s) for d, s in (deps or {}).items()}
            raw[version] = version_text

    if isinstance(requirements, Mapping):
        roots = [(normalize_name(n), SpecifierSet(s)) for n, s in requirements.items()]
    else:
        roots = [(r.name, r.specifier) for r in (Requirement.parse(t) for t in requirements)]

    constraints: dict[str, list[tuple[str, SpecifierSet]]] = {}
    for name, spec in roots:
        constraints.setdefault(name, []).append((_ROOT, spec))

    rounds = 0
    deepest: list[ResolutionError] = []

    def candidates(name: str, cons: list[tuple[str, SpecifierSet]]) -> list[Version]:
        combined = SpecifierSet(s for _, spec in cons for s in spec.specifiers)
        return combined.filter(norm_index.get(name, {}).keys(), prereleases)

    def record_failure(name: str, cons: list[tuple[str, SpecifierSet]], depth: int) -> None:
        available = [str(v) for v in sorted(norm_index.get(name, {}))]
        error = ResolutionError(name, sorted((o, str(s)) for o, s in cons), available)
        error.depth = depth  # type: ignore[attr-defined]
        if not deepest or depth >= deepest[0].depth:  # type: ignore[attr-defined]
            deepest[:] = [error]

    def search(pinned: dict[str, Version], cons: dict[str, list[tuple[str, SpecifierSet]]]) -> dict[str, Version] | None:
        nonlocal rounds
        rounds += 1
        if rounds > max_rounds:
            raise RuntimeError("resolution exceeded max_rounds")
        pending = sorted(n for n in cons if n not in pinned)
        if not pending:
            return pinned
        # Most constrained first (fewest candidates), ties broken by name.
        options = {n: candidates(n, cons[n]) for n in pending}
        name = min(pending, key=lambda n: (len(options[n]), n))
        if not options[name]:
            record_failure(name, cons[name], len(pinned))
            return None
        for version in options[name]:
            deps = norm_index[name][version]
            origin = f"{name}=={raw_versions[name][version]}"
            new_cons = {k: list(v) for k, v in cons.items()}
            ok = True
            for dep, spec in sorted(deps.items()):
                new_cons.setdefault(dep, []).append((origin, spec))
                if dep in pinned and not spec.contains(pinned[dep], True):
                    record_failure(dep, new_cons[dep], len(pinned) + 1)
                    ok = False
                    break
            if not ok:
                continue
            result = search({**pinned, name: version}, new_cons)
            if result is not None:
                return result
        return None

    result = search({}, constraints)
    if result is None:
        raise deepest[0]
    return dict(sorted(result.items()))
