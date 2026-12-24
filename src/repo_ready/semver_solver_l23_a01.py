"""PEP 440 versions, constraints and a deterministic backtracking resolver.

Versions follow PEP 440, including epochs, pre-, post- and development
releases and local labels.  Constraints support ``==``, ``!=`` (both with an
optional ``.*`` prefix form), ``>=``, ``<=``, ``>``, ``<`` and ``~=``, comma
separated.  An empty constraint or ``*`` accepts every version.

:func:`resolve` works on an in-memory package index::

    {"app": {"1.0": {"lib": ">=2,<3"}}, "lib": {"2.1": {}}}

It never touches the network.  Extras and environment markers are not modelled.
"""

from __future__ import annotations

import re
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from functools import total_ordering

__all__ = [
    "InvalidSpecifier",
    "InvalidVersion",
    "ResolutionError",
    "SpecifierSet",
    "Version",
    "normalize_name",
    "resolve",
]

PackageIndex = Mapping[str, Mapping[str, Mapping[str, str]]]

_VERSION_RE = re.compile(
    r"v?(?:(?P<epoch>[0-9]+)!)?(?P<release>[0-9]+(?:\.[0-9]+)*)"
    r"(?:[-_.]?(?P<pre_tag>alpha|a|beta|b|preview|pre|c|rc)[-_.]?(?P<pre_num>[0-9]+)?)?"
    r"(?P<post>-(?P<post_implicit>[0-9]+)|[-_.]?(?:post|rev|r)[-_.]?(?P<post_num>[0-9]+)?)?"
    r"(?P<dev>[-_.]?dev[-_.]?(?P<dev_num>[0-9]+)?)?"
    r"(?:\+(?P<local>[a-z0-9]+(?:[-_.][a-z0-9]+)*))?",
    re.IGNORECASE | re.ASCII,
)
_CLAUSE_RE = re.compile(r"(?P<op>~=|==|!=|<=|>=|<|>)\s*(?P<version>[^\s<>=!~]+)")
_NAME_RE = re.compile(r"[A-Za-z0-9](?:[A-Za-z0-9._-]*[A-Za-z0-9])?")
_NAME_SEPARATOR_RE = re.compile(r"[-_.]+")
_PRE_TAGS = {"alpha": "a", "beta": "b", "c": "rc", "pre": "rc", "preview": "rc"}


class InvalidVersion(ValueError):
    """A string is not a PEP 440 version."""


class InvalidSpecifier(ValueError):
    """A string is not a supported version constraint."""


class ResolutionError(ValueError):
    """No set of versions satisfies every constraint.

    ``conflicts`` lists each distinct dead end met during the search, in the
    order it was first found.
    """

    def __init__(self, conflicts: tuple[str, ...]) -> None:
        self.conflicts = conflicts
        details = "\n".join(f"- {conflict}" for conflict in conflicts)
        super().__init__(f"unable to resolve dependencies:\n{details}")


@total_ordering
@dataclass(frozen=True, eq=False)
class Version:
    """A parsed PEP 440 version; ``1.0`` and ``1.0.0`` compare equal."""

    epoch: int
    release: tuple[int, ...]
    pre: tuple[str, int] | None = None
    post: int | None = None
    dev: int | None = None
    local: tuple[str, ...] = ()

    @classmethod
    def parse(cls, text: str) -> Version:
        """Parse ``text``, raising :class:`InvalidVersion` if it is malformed."""
        match = _VERSION_RE.fullmatch(text.strip())
        if match is None:
            raise InvalidVersion(f"invalid version: {text!r}")
        pre = None
        if match["pre_tag"]:
            tag = match["pre_tag"].lower()
            pre = (_PRE_TAGS.get(tag, tag), int(match["pre_num"] or 0))
        post = None
        if match["post"]:
            post = int(match["post_implicit"] or match["post_num"] or 0)
        local = match["local"]
        return cls(
            epoch=int(match["epoch"] or 0),
            release=tuple(int(part) for part in match["release"].split(".")),
            pre=pre,
            post=post,
            dev=int(match["dev_num"] or 0) if match["dev"] else None,
            local=tuple(_NAME_SEPARATOR_RE.split(local.lower())) if local else (),
        )

    @property
    def is_prerelease(self) -> bool:
        return self.pre is not None or self.dev is not None

    @property
    def public(self) -> Version:
        """This version without its local label."""
        return Version(self.epoch, self.release, self.pre, self.post, self.dev)

    @property
    def _base(self) -> tuple[int, tuple[int, ...]]:
        release = self.release
        while len(release) > 1 and release[-1] == 0:
            release = release[:-1]
        return self.epoch, release

    def _key(self) -> tuple[object, ...]:
        if self.pre is not None:
            pre: tuple[object, ...] = (0, *self.pre)
        elif self.post is None and self.dev is not None:
            pre = (-1,)  # 1.0.dev1 sorts before 1.0a1
        else:
            pre = (1,)
        post = -1 if self.post is None else self.post
        dev = (1, 0) if self.dev is None else (0, self.dev)
        # Numeric local segments sort after alphanumeric ones.
        local = tuple(
            (1, int(part), "") if part.isdigit() else (0, 0, part) for part in self.local
        )
        return (*self._base, pre, post, dev, local)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Version):
            return NotImplemented
        return self._key() == other._key()

    def __lt__(self, other: object) -> bool:
        if not isinstance(other, Version):
            return NotImplemented
        return self._key() < other._key()

    def __hash__(self) -> int:
        return hash(self._key())

    def __str__(self) -> str:
        text = f"{self.epoch}!" if self.epoch else ""
        text += ".".join(map(str, self.release))
        if self.pre is not None:
            text += f"{self.pre[0]}{self.pre[1]}"
        if self.post is not None:
            text += f".post{self.post}"
        if self.dev is not None:
            text += f".dev{self.dev}"
        if self.local:
            text += "+" + ".".join(self.local)
        return text


@dataclass(frozen=True)
class _Clause:
    op: str
    version: Version
    wildcard: bool = False

    def matches(self, candidate: Version) -> bool:
        target = self.version
        public = candidate.public
        if self.op in ("==", "!="):
            if self.wildcard:
                equal = _has_prefix(candidate, target.epoch, target.release)
            else:
                equal = (candidate if target.local else public) == target
            return equal if self.op == "==" else not equal
        if self.op == ">=":
            return public >= target
        if self.op == "<=":
            return public <= target
        if self.op == "~=":
            return public >= target and _has_prefix(
                candidate, target.epoch, target.release[:-1]
            )
        if self.op == "<":
            own_prerelease = (
                not target.is_prerelease
                and candidate.is_prerelease
                and candidate._base == target._base
            )
            return public < target and not own_prerelease
        own_post = (
            candidate.post is not None
            and target.post is None
            and Version(candidate.epoch, candidate.release, candidate.pre) == target
        )
        return public > target and not own_post


def _has_prefix(version: Version, epoch: int, prefix: tuple[int, ...]) -> bool:
    padded = version.release + (0,) * len(prefix)
    return version.epoch == epoch and padded[: len(prefix)] == prefix


def _parse_clause(text: str) -> _Clause:
    match = _CLAUSE_RE.fullmatch(text)
    if match is None:
        raise InvalidSpecifier(f"invalid constraint: {text!r}")
    op, raw = match["op"], match["version"]
    wildcard = raw.endswith(".*")
    try:
        version = Version.parse(raw[:-2] if wildcard else raw)
    except InvalidVersion as error:
        raise InvalidSpecifier(f"invalid constraint: {text!r}") from error
    suffixed = version.is_prerelease or version.post is not None or version.local
    if wildcard and (op not in ("==", "!=") or suffixed):
        raise InvalidSpecifier(f"'.*' is not allowed in constraint: {text!r}")
    if version.local and op not in ("==", "!="):
        raise InvalidSpecifier(f"local label is not allowed in constraint: {text!r}")
    if op == "~=" and len(version.release) < 2:
        raise InvalidSpecifier(f"'~=' needs at least two release segments: {text!r}")
    return _Clause(op, version, wildcard)


@dataclass(frozen=True)
class SpecifierSet:
    """A comma separated conjunction of version constraints."""

    text: str
    clauses: tuple[_Clause, ...]

    @classmethod
    def parse(cls, text: str) -> SpecifierSet:
        """Parse ``text``, raising :class:`InvalidSpecifier` if it is malformed."""
        stripped = text.strip()
        if stripped in ("", "*"):
            return cls(stripped, ())
        return cls(stripped, tuple(_parse_clause(part.strip()) for part in stripped.split(",")))

    def contains(self, version: Version | str) -> bool:
        """Return whether ``version`` satisfies every clause.

        This is pure constraint evaluation; the preference for final releases
        over pre-releases is applied by :func:`resolve`.
        """
        parsed = Version.parse(version) if isinstance(version, str) else version
        return all(clause.matches(parsed) for clause in self.clauses)

    @property
    def mentions_prerelease(self) -> bool:
        return any(c.op != "!=" and c.version.is_prerelease for c in self.clauses)


def normalize_name(name: str) -> str:
    """Normalise a package name per PEP 503, raising ``ValueError`` if invalid."""
    if not _NAME_RE.fullmatch(name):
        raise ValueError(f"invalid package name: {name!r}")
    return _NAME_SEPARATOR_RE.sub("-", name).lower()


@dataclass(frozen=True)
class _Requirement:
    specifier: SpecifierSet
    source: str

    def __str__(self) -> str:
        return f"{self.specifier.text or 'any version'} (required by {self.source})"


_Constraints = dict[str, tuple[_Requirement, ...]]
_State = tuple[_Constraints, dict[str, str]]


def resolve(requirements: Mapping[str, str], index: PackageIndex) -> dict[str, str]:
    """Pick one version of every package needed by ``requirements``.

    Packages are decided in normalised name order, each trying its highest
    compatible version first and backtracking on conflicts.  Final releases are
    preferred; pre-releases are ranked among them only when a constraint names
    a pre-release, and are otherwise a last resort.

    Returns ``{normalised name: version as spelled in the index}`` sorted by
    name.  Raises :class:`ResolutionError` when no solution exists, and
    :class:`InvalidVersion`, :class:`InvalidSpecifier` or ``ValueError`` for
    malformed input.
    """
    packages: dict[str, Mapping[str, Mapping[str, str]]] = {}
    for name, releases in index.items():
        key = normalize_name(name)
        if key in packages:
            raise ValueError(f"package listed twice in index: {key!r}")
        packages[key] = releases

    constraints: _Constraints = {}
    for name, spec in requirements.items():
        _add(constraints, name, spec, "the root requirements")

    conflicts: dict[str, None] = {}  # insertion-ordered set
    # An explicit stack keeps long dependency chains clear of the recursion limit.
    stack: list[Iterator[_State]] = [iter([(constraints, {})])]
    while stack:
        state = next(stack[-1], None)
        if state is None:
            stack.pop()
            continue
        constraints, pins = state
        pending = sorted(constraints.keys() - pins.keys())
        if not pending:
            return dict(sorted(pins.items()))
        stack.append(_expand(pending[0], constraints, pins, packages, conflicts))
    raise ResolutionError(tuple(conflicts))


def _add(constraints: _Constraints, name: str, spec: str, source: str) -> None:
    key = normalize_name(name)
    requirement = _Requirement(SpecifierSet.parse(spec), source)
    constraints[key] = (*constraints.get(key, ()), requirement)


def _candidates(
    releases: Mapping[str, object], required: tuple[_Requirement, ...]
) -> list[str]:
    parsed = sorted(((Version.parse(text), text) for text in releases), reverse=True)
    matching = [
        (version, text)
        for version, text in parsed
        if all(item.specifier.contains(version) for item in required)
    ]
    if not any(item.specifier.mentions_prerelease for item in required):
        matching.sort(key=lambda pair: pair[0].is_prerelease)  # stable
    return [text for _, text in matching]


def _expand(
    name: str,
    constraints: _Constraints,
    pins: dict[str, str],
    packages: Mapping[str, Mapping[str, Mapping[str, str]]],
    conflicts: dict[str, None],
) -> Iterator[_State]:
    """Yield the search states reachable by pinning ``name``."""
    required = constraints[name]
    wanted = ", ".join(map(str, required))
    if name not in packages:
        conflicts[f"package {name} is not in the index; wanted {wanted}"] = None
        return
    candidates = _candidates(packages[name], required)
    if not candidates:
        available = ", ".join(sorted(packages[name], key=Version.parse)) or "none"
        conflicts[f"no version of {name} satisfies {wanted}; available: {available}"] = None
        return
    for version in candidates:
        next_constraints = dict(constraints)
        next_pins = {**pins, name: version}
        compatible = True
        for dependency, spec in sorted(packages[name][version].items()):
            _add(next_constraints, dependency, spec, f"{name} {version}")
            key = normalize_name(dependency)
            added = next_constraints[key][-1]
            if key in next_pins and not added.specifier.contains(next_pins[key]):
                earlier = ", ".join(map(str, next_constraints[key][:-1]))
                conflicts[
                    f"{name} {version} requires {key} {added.specifier.text}, but "
                    f"{key} {next_pins[key]} is already selected; wanted {earlier or 'by itself'}"
                ] = None
                compatible = False
        if compatible:
            yield next_constraints, next_pins
