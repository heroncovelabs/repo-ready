"""Deterministic PEP 440 version parsing, specifiers and dependency resolution.

Standard library only.  The module provides three layers:

* :class:`Version` parses and totally orders PEP 440 versions (epochs,
  release segments, pre-, post- and dev-releases and local labels), with
  the usual normalisation of spellings such as ``1.0-ALPHA.1`` or ``1.0r2``.
* :class:`Specifier` and :class:`SpecifierSet` evaluate the comparison
  operators ``==``, ``!=``, ``<``, ``<=``, ``>``, ``>=``, ``~=`` and ``===``,
  including ``==X.*`` / ``!=X.*`` prefix matching.
* :func:`resolve` performs a backtracking search over a package index,
  choosing the highest compatible version of every package reached from the
  root requirements.  Unsatisfiable inputs raise :class:`ResolutionConflict`
  whose message names every constraint involved and where it came from.

The index is a plain mapping ``{name: {version: {dependency: specifier}}}``;
names are normalised per PEP 503 so ``Foo_Bar`` and ``foo-bar`` coincide.
Resolution is deterministic: packages are visited in a fixed order (fewest
remaining candidates first, then by name) and candidates newest first.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from functools import total_ordering

__all__ = [
    "InvalidSpecifier",
    "InvalidVersion",
    "Resolution",
    "ResolutionConflict",
    "ResolutionError",
    "Specifier",
    "SpecifierSet",
    "Version",
    "normalize_name",
    "parse_requirement",
    "resolve",
]


class InvalidVersion(ValueError):
    """Raised for strings that are not valid PEP 440 versions."""


class InvalidSpecifier(ValueError):
    """Raised for malformed version specifiers or requirement strings."""


class ResolutionError(Exception):
    """Base class for resolution failures."""


_VERSION_PATTERN = re.compile(
    r"""
    ^\s*v?
    (?:(?P<epoch>\d+)!)?
    (?P<release>\d+(?:\.\d+)*)
    (?:[-_.]?(?P<pre_l>alpha|beta|preview|pre|a|b|c|rc)[-_.]?(?P<pre_n>\d+)?)?
    (?:-(?P<post_n1>\d+)|[-_.]?(?P<post_l>post|rev|r)[-_.]?(?P<post_n2>\d+)?)?
    (?:[-_.]?(?P<dev_l>dev)[-_.]?(?P<dev_n>\d+)?)?
    (?:\+(?P<local>[a-z0-9]+(?:[-_.][a-z0-9]+)*))?
    \s*$
    """,
    re.VERBOSE | re.IGNORECASE,
)
_PRE_ALIASES = {"alpha": "a", "beta": "b", "c": "rc", "pre": "rc", "preview": "rc"}
_PRE_ORDER = {"a": 0, "b": 1, "rc": 2}
_NAME_SEPARATOR_RE = re.compile(r"[-_.]+")
_NAME_RE = re.compile(r"^\s*([A-Za-z0-9](?:[A-Za-z0-9._-]*[A-Za-z0-9])?)\s*(?:\[[^\]]*\])?\s*")
_CLAUSE_RE = re.compile(r"^\s*(~=|===|==|!=|<=|>=|<|>)\s*(\S+?)\s*$")


def normalize_name(name: str) -> str:
    """Return the PEP 503 normalised form of a project name."""
    return _NAME_SEPARATOR_RE.sub("-", name.strip()).lower()


@total_ordering
@dataclass(frozen=True, eq=False)
class Version:
    """A parsed PEP 440 version; compare instances with the usual operators."""

    epoch: int
    release: tuple[int, ...]
    pre: tuple[str, int] | None = None
    post: int | None = None
    dev: int | None = None
    local: tuple[int | str, ...] = ()
    _key: tuple = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "_key", self._compute_key())

    @classmethod
    def parse(cls, text: str) -> "Version":
        match = _VERSION_PATTERN.match(str(text))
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
        local: tuple[int | str, ...] = ()
        if match.group("local"):
            local = tuple(
                int(part) if part.isdigit() else part.lower()
                for part in re.split(r"[-_.]", match.group("local"))
            )
        return cls(
            epoch=int(match.group("epoch") or 0),
            release=tuple(int(part) for part in match.group("release").split(".")),
            pre=pre,
            post=post,
            dev=dev,
            local=local,
        )

    # -- derived properties -------------------------------------------------

    @property
    def is_prerelease(self) -> bool:
        return self.pre is not None or self.dev is not None

    @property
    def is_postrelease(self) -> bool:
        return self.post is not None

    @property
    def public(self) -> "Version":
        """This version without its local label."""
        if not self.local:
            return self
        return Version(self.epoch, self.release, self.pre, self.post, self.dev)

    @property
    def base(self) -> "Version":
        """The epoch and release segments only."""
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
        if self.local:
            text += "+" + ".".join(str(part) for part in self.local)
        return text

    # -- ordering -----------------------------------------------------------

    def _compute_key(self) -> tuple:
        release = list(self.release)
        while len(release) > 1 and release[-1] == 0:
            release.pop()
        # A dev release of a final version sorts before any of its pre-releases.
        if self.pre is None and self.post is None and self.dev is not None:
            pre_key: tuple = (-1, 0)
        elif self.pre is None:
            pre_key = (3, 0)
        else:
            pre_key = (_PRE_ORDER[self.pre[0]], self.pre[1])
        post_key = (-1,) if self.post is None else (self.post,)
        dev_key = (float("inf"),) if self.dev is None else (self.dev,)
        local_key = tuple((1, part, "") if isinstance(part, int) else (0, 0, part) for part in self.local)
        return (self.epoch, tuple(release), pre_key, post_key, dev_key, local_key)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Version):
            return NotImplemented
        return self._key == other._key

    def __lt__(self, other: "Version") -> bool:
        if not isinstance(other, Version):
            return NotImplemented
        return self._key < other._key

    def __hash__(self) -> int:
        return hash(self._key)


def _as_version(value: "Version | str") -> Version:
    return value if isinstance(value, Version) else Version.parse(value)


def _padded(release: tuple[int, ...], length: int) -> tuple[int, ...]:
    return release + (0,) * (length - len(release)) if len(release) < length else release


@dataclass(frozen=True)
class Specifier:
    """A single ``<operator><version>`` clause such as ``~=1.4.2``."""

    operator: str
    version: str

    @classmethod
    def parse(cls, text: str) -> "Specifier":
        match = _CLAUSE_RE.match(text)
        if match is None:
            raise InvalidSpecifier(f"invalid specifier: {text!r}")
        operator, version = match.groups()
        spec = cls(operator, version)
        spec._validate()
        return spec

    def _validate(self) -> None:
        if self.operator == "===":
            return
        wildcard = self.version.endswith(".*")
        if wildcard and self.operator not in ("==", "!="):
            raise InvalidSpecifier(f"wildcard not allowed with {self.operator}: {self}")
        try:
            parsed = Version.parse(self.version[:-2] if wildcard else self.version)
        except InvalidVersion as exc:
            raise InvalidSpecifier(f"invalid specifier: {self}") from exc
        if wildcard and (parsed.local or parsed.is_prerelease or parsed.is_postrelease):
            raise InvalidSpecifier(f"wildcard needs a plain release prefix: {self}")
        if parsed.local and self.operator not in ("==", "!="):
            raise InvalidSpecifier(f"local version not allowed with {self.operator}: {self}")
        if self.operator == "~=" and len(parsed.release) < 2:
            raise InvalidSpecifier(f"~= needs at least two release segments: {self}")

    def __str__(self) -> str:
        return f"{self.operator}{self.version}"

    @property
    def names_prerelease(self) -> bool:
        """Whether the clause itself mentions a pre-release version."""
        if self.operator == "===" or self.version.endswith(".*"):
            return False
        return Version.parse(self.version).is_prerelease

    def contains(self, candidate: "Version | str") -> bool:
        """Evaluate the clause against ``candidate`` (pre-releases included)."""
        if self.operator == "===":
            return str(candidate).strip().lower() == self.version.strip().lower()
        version = _as_version(candidate)
        if self.version.endswith(".*"):
            matched = self._prefix_match(version)
            return matched if self.operator == "==" else not matched
        spec = Version.parse(self.version)
        if self.operator in ("==", "!="):
            target = version if spec.local else version.public
            return (target == spec) == (self.operator == "==")
        public = version.public
        if self.operator == "~=":
            prefix = Specifier("==", ".".join(str(p) for p in spec.release[:-1]) + ".*")
            if spec.epoch:
                prefix = Specifier("==", f"{spec.epoch}!{prefix.version}")
            return public >= spec and prefix.contains(public)
        if self.operator == ">=":
            return public >= spec
        if self.operator == "<=":
            return public <= spec
        if self.operator == "<":
            if not public < spec:
                return False
            # <V never admits pre-releases of V itself unless V is one.
            return spec.is_prerelease or not public.is_prerelease or public.base != spec.base
        if self.operator == ">":
            if not public > spec:
                return False
            # >V never admits post-releases of V itself unless V is one.
            if not spec.is_postrelease and public.is_postrelease and public.base == spec.base:
                return False
            return True
        raise InvalidSpecifier(f"unsupported operator: {self.operator}")  # pragma: no cover

    def _prefix_match(self, version: Version) -> bool:
        prefix = Version.parse(self.version[:-2])
        if prefix.epoch != version.epoch:
            return False
        length = len(prefix.release)
        return _padded(version.release, length)[:length] == _padded(prefix.release, length)


@dataclass(frozen=True)
class SpecifierSet:
    """A comma separated conjunction of :class:`Specifier` clauses."""

    specifiers: tuple[Specifier, ...] = ()

    @classmethod
    def parse(cls, text: str) -> "SpecifierSet":
        text = text.strip()
        if not text:
            return cls()
        return cls(tuple(Specifier.parse(part) for part in text.split(",")))

    def __str__(self) -> str:
        return ",".join(str(spec) for spec in self.specifiers)

    def __and__(self, other: "SpecifierSet") -> "SpecifierSet":
        return SpecifierSet(self.specifiers + other.specifiers)

    @property
    def names_prerelease(self) -> bool:
        return any(spec.names_prerelease for spec in self.specifiers)

    def contains(self, candidate: "Version | str", *, prereleases: bool | None = None) -> bool:
        """Whether ``candidate`` satisfies every clause.

        Pre-releases are rejected unless ``prereleases`` is true or, when it
        is ``None``, one of the clauses itself names a pre-release.
        """
        version = _as_version(candidate)
        allow_pre = self.names_prerelease if prereleases is None else prereleases
        if version.is_prerelease and not allow_pre:
            return False
        return all(spec.contains(version) for spec in self.specifiers)

    def __contains__(self, candidate: object) -> bool:
        return self.contains(candidate)  # type: ignore[arg-type]


def parse_requirement(text: str) -> tuple[str, SpecifierSet]:
    """Split ``"Name[extra]>=1.0,<2 ; marker"`` into a normalised name and set.

    Extras and environment markers are ignored; a specifier may optionally be
    wrapped in parentheses.
    """
    body = text.split(";", 1)[0]
    match = _NAME_RE.match(body)
    if match is None:
        raise InvalidSpecifier(f"invalid requirement: {text!r}")
    rest = body[match.end():].strip()
    if rest.startswith("(") and rest.endswith(")"):
        rest = rest[1:-1]
    return normalize_name(match.group(1)), SpecifierSet.parse(rest)


# -- resolution ---------------------------------------------------------------

ROOT = "<root>"

Index = Mapping[str, Mapping[str, Mapping[str, str]]]


@dataclass(frozen=True)
class Resolution:
    """A successful resolution: ``pins`` maps normalised names to versions."""

    pins: Mapping[str, str]
    attempts: int

    def __getitem__(self, name: str) -> str:
        return self.pins[normalize_name(name)]


class ResolutionConflict(ResolutionError):
    """No assignment satisfies the constraints on ``package``.

    ``constraints`` lists ``(source, specifier)`` pairs, where ``source`` is
    ``"<root>"`` or ``"name==version"`` of the dependent that imposed it.
    """

    def __init__(self, package: str, constraints: Iterable[tuple[str, str]], available: Iterable[str],
                 reason: str) -> None:
        self.package = package
        self.constraints = tuple(constraints)
        self.available = tuple(available)
        self.reason = reason
        super().__init__(self.explain())

    def explain(self) -> str:
        lines = [f"cannot resolve {self.package}: {self.reason}"]
        for source, spec in self.constraints:
            lines.append(f"  - {source} requires {self.package}{spec or ' (any version)'}")
        if self.available:
            lines.append(f"  available versions: {', '.join(self.available)}")
        else:
            lines.append("  available versions: none")
        return "\n".join(lines)


class _Search:
    def __init__(self, index: Index, prereleases: bool, max_attempts: int) -> None:
        self.index: dict[str, dict[Version, tuple[str, dict[str, SpecifierSet]]]] = {}
        for name, versions in index.items():
            entry = self.index.setdefault(normalize_name(name), {})
            for raw_version, deps in versions.items():
                parsed_deps: dict[str, SpecifierSet] = {}
                for dep_name, dep_spec in (deps or {}).items():
                    key = normalize_name(dep_name)
                    spec = SpecifierSet.parse(dep_spec or "")
                    parsed_deps[key] = parsed_deps[key] & spec if key in parsed_deps else spec
                entry[Version.parse(raw_version)] = (str(raw_version), parsed_deps)
        self.prereleases = prereleases
        self.max_attempts = max_attempts
        self.attempts = 0
        self.failure: tuple[int, ResolutionConflict] | None = None

    def available(self, name: str) -> list[Version]:
        return sorted(self.index.get(name, {}), reverse=True)

    def candidates(self, name: str, constraints: list[tuple[str, SpecifierSet]]) -> list[Version]:
        combined = SpecifierSet()
        for _, spec in constraints:
            combined = combined & spec
        allow_pre = self.prereleases or combined.names_prerelease
        return [v for v in self.available(name) if combined.contains(v, prereleases=allow_pre)]

    def record(self, depth: int, name: str, constraints: list[tuple[str, SpecifierSet]], reason: str) -> None:
        if self.failure is not None and self.failure[0] >= depth:
            return
        conflict = ResolutionConflict(
            name,
            [(source, str(spec)) for source, spec in constraints],
            [self.index[name][v][0] for v in self.available(name)],
            reason,
        )
        self.failure = (depth, conflict)

    def solve(self, pins: dict[str, Version], constraints: dict[str, list[tuple[str, SpecifierSet]]],
              depth: int) -> dict[str, Version] | None:
        pending = [name for name in constraints if name not in pins]
        if not pending:
            return pins
        options = {name: self.candidates(name, constraints[name]) for name in pending}
        name = min(pending, key=lambda n: (len(options[n]), n))
        if not options[name]:
            reason = "no versions in the index" if name not in self.index else "no version satisfies all constraints"
            self.record(depth, name, constraints[name], reason)
            return None
        for version in options[name]:
            self.attempts += 1
            if self.attempts > self.max_attempts:
                raise ResolutionError(f"resolution exceeded {self.max_attempts} attempts")
            raw, deps = self.index[name][version]
            source = f"{name}=={raw}"
            new_constraints = {key: list(value) for key, value in constraints.items()}
            consistent = True
            for dep_name in sorted(deps):
                new_constraints.setdefault(dep_name, []).append((source, deps[dep_name]))
                dep_constraints = new_constraints[dep_name]
                if dep_name in pins or dep_name == name:
                    pinned = version if dep_name == name else pins[dep_name]
                    if not all(spec.contains(pinned, prereleases=True) for _, spec in dep_constraints):
                        self.record(depth + 1, dep_name, dep_constraints,
                                    f"already pinned to {self.index[dep_name][pinned][0]}")
                        consistent = False
                        break
                elif not self.candidates(dep_name, dep_constraints):
                    reason = ("no versions in the index" if dep_name not in self.index
                              else "no version satisfies all constraints")
                    self.record(depth + 1, dep_name, dep_constraints, reason)
                    consistent = False
                    break
            if not consistent:
                continue
            result = self.solve({**pins, name: version}, new_constraints, depth + 1)
            if result is not None:
                return result
        return None


def resolve(
    requirements: Iterable[str] | Mapping[str, str],
    index: Index,
    *,
    prereleases: bool = False,
    max_attempts: int = 100_000,
) -> Resolution:
    """Resolve ``requirements`` against ``index`` choosing the newest versions.

    ``requirements`` is either an iterable of requirement strings such as
    ``"requests>=2,<3"`` or a mapping of names to specifier strings.  Raises
    :class:`ResolutionConflict` when the constraints cannot be satisfied and
    :class:`ResolutionError` when the search exceeds ``max_attempts``
    candidate trials.
    """
    if isinstance(requirements, Mapping):
        parsed = [(normalize_name(name), SpecifierSet.parse(spec or "")) for name, spec in requirements.items()]
    else:
        parsed = [parse_requirement(text) for text in requirements]
    constraints: dict[str, list[tuple[str, SpecifierSet]]] = {}
    for name, spec in parsed:
        constraints.setdefault(name, []).append((ROOT, spec))
    search = _Search(index, prereleases, max_attempts)
    result = search.solve({}, constraints, 0)
    if result is None:
        assert search.failure is not None
        raise search.failure[1]
    pins = {name: search.index[name][version][0] for name, version in sorted(result.items())}
    return Resolution(pins=pins, attempts=search.attempts)
