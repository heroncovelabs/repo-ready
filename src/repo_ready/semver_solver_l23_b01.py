"""PEP 440 version parsing, specifier evaluation and backtracking resolution.

Standard library only.  The public surface is:

* :func:`parse_version` / :class:`Version` - parse and order PEP 440 versions
  (epoch, release, pre-, post- and dev-releases, local labels);
* :class:`Specifier` / :class:`SpecifierSet` - evaluate ``==``, ``!=``, ``>=``,
  ``<=``, ``>``, ``<`` and ``~=`` clauses;
* :func:`resolve` - deterministic backtracking resolution over a release index,
  choosing the highest compatible version of each package and explaining
  unsatisfiable constraints.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from functools import total_ordering

__all__ = [
    "InvalidSpecifierError",
    "InvalidVersionError",
    "PackageRelease",
    "ResolutionError",
    "Specifier",
    "SpecifierSet",
    "Version",
    "normalize_name",
    "parse_version",
    "resolve",
]


class InvalidVersionError(ValueError):
    """Raised when a version string is not a valid PEP 440 version."""


class InvalidSpecifierError(ValueError):
    """Raised when a specifier clause or specifier set is malformed."""


class ResolutionError(ValueError):
    """Raised when no assignment of releases satisfies all constraints."""


_VERSION_RE = re.compile(
    r"""
    ^v?
    (?:(?P<epoch>\d+)!)?
    (?P<release>\d+(?:\.\d+)*)
    (?:[-_.]?(?P<pre_tag>alpha|a|beta|b|preview|pre|c|rc)[-_.]?(?P<pre_num>\d+)?)?
    (?:-(?P<post_implicit>\d+)|[-_.]?(?P<post_tag>post|rev|r)[-_.]?(?P<post_num>\d+)?)?
    (?:[-_.]?(?P<dev_tag>dev)[-_.]?(?P<dev_num>\d+)?)?
    (?:\+(?P<local>[a-z0-9]+(?:[-_.][a-z0-9]+)*))?
    $
    """,
    re.VERBOSE | re.IGNORECASE,
)
_PRE_ALIASES = {
    "alpha": "a",
    "a": "a",
    "beta": "b",
    "b": "b",
    "c": "rc",
    "pre": "rc",
    "preview": "rc",
    "rc": "rc",
}
_PRE_RANK = {"a": 0, "b": 1, "rc": 2}
_NAME_RE = re.compile(r"^[A-Za-z0-9]([A-Za-z0-9._-]*[A-Za-z0-9])?$")


def _pad(release: tuple[int, ...], length: int) -> tuple[int, ...]:
    """Return the first ``length`` release segments, zero padded."""
    head = tuple(release[:length])
    return head + (0,) * (length - len(head))


@total_ordering
class Version:
    """An immutable PEP 440 version with PEP 440 ordering.

    Ordering: ``1.0.dev1 < 1.0a1 < 1.0b1 < 1.0rc1 < 1.0 < 1.0.post1 < 1.0.post1.dev1``
    (dev-only releases sort before pre-releases of the same release), trailing
    zeros of the release are insignificant (``1.0 == 1.0.0``), and a local label
    sorts after the same public version.
    """

    __slots__ = ("epoch", "release", "pre", "post", "dev", "local", "_key")

    def __init__(
        self,
        epoch: int,
        release: tuple[int, ...],
        pre: tuple[str, int] | None = None,
        post: int | None = None,
        dev: int | None = None,
        local: tuple[str, ...] | None = None,
    ) -> None:
        self.epoch = epoch
        self.release = tuple(release)
        self.pre = pre
        self.post = post
        self.dev = dev
        self.local = local
        self._key = self._make_key()

    def _make_key(self) -> tuple:
        trimmed = list(self.release)
        while len(trimmed) > 1 and trimmed[-1] == 0:
            trimmed.pop()
        if self.pre is not None:
            pre_key: tuple = (1, _PRE_RANK[self.pre[0]], self.pre[1])
        elif self.post is None and self.dev is not None:
            pre_key = (0, 0, 0)
        else:
            pre_key = (2, 0, 0)
        post_key = (1, self.post) if self.post is not None else (0, 0)
        dev_key = (0, self.dev) if self.dev is not None else (1, 0)
        if self.local:
            local_key: tuple = (
                1,
                tuple((1, int(s)) if s.isdigit() else (0, s) for s in self.local),
            )
        else:
            local_key = (0, ())
        return (self.epoch, tuple(trimmed), pre_key, post_key, dev_key, local_key)

    def __str__(self) -> str:
        parts = []
        if self.epoch:
            parts.append(f"{self.epoch}!")
        parts.append(".".join(str(n) for n in self.release))
        if self.pre is not None:
            parts.append(f"{self.pre[0]}{self.pre[1]}")
        if self.post is not None:
            parts.append(f".post{self.post}")
        if self.dev is not None:
            parts.append(f".dev{self.dev}")
        if self.local:
            parts.append("+" + ".".join(self.local))
        return "".join(parts)

    def __repr__(self) -> str:
        return f"Version({str(self)!r})"

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Version):
            return NotImplemented
        return self._key == other._key

    def __lt__(self, other: object) -> bool:
        if not isinstance(other, Version):
            return NotImplemented
        return self._key < other._key

    def __hash__(self) -> int:
        return hash(self._key)


def parse_version(text: str) -> Version:
    """Parse a PEP 440 version string.

    Surrounding whitespace is ignored; a leading ``v`` is accepted.  Raises
    :class:`InvalidVersionError` for non-strings, empty strings and anything
    that is not a valid PEP 440 version.
    """
    if not isinstance(text, str):
        raise InvalidVersionError(f"version must be a string, got {type(text).__name__}")
    stripped = text.strip()
    if not stripped:
        raise InvalidVersionError("version must not be empty")
    match = _VERSION_RE.match(stripped)
    if match is None:
        raise InvalidVersionError(f"invalid PEP 440 version: {text!r}")
    pre = None
    if match["pre_tag"]:
        pre = (_PRE_ALIASES[match["pre_tag"].lower()], int(match["pre_num"] or 0))
    post = None
    if match["post_implicit"] is not None:
        post = int(match["post_implicit"])
    elif match["post_tag"]:
        post = int(match["post_num"] or 0)
    dev = int(match["dev_num"] or 0) if match["dev_tag"] else None
    local = None
    if match["local"]:
        local = tuple(part.lower() for part in re.split(r"[-_.]", match["local"]))
    return Version(
        epoch=int(match["epoch"] or 0),
        release=tuple(int(n) for n in match["release"].split(".")),
        pre=pre,
        post=post,
        dev=dev,
        local=local,
    )


def normalize_name(name: str) -> str:
    """Normalise a distribution name per PEP 503 (lower case, ``-`` separators)."""
    if not isinstance(name, str):
        raise ValueError(f"package name must be a string, got {type(name).__name__}")
    stripped = name.strip()
    if not _NAME_RE.match(stripped):
        raise ValueError(f"invalid package name: {name!r}")
    return re.sub(r"[-_.]+", "-", stripped).lower()


_SPEC_CLAUSE_RE = re.compile(r"^\s*(?P<op>~=|===|==|!=|<=|>=|<|>)\s*(?P<version>[^\s]+)\s*$")
_OPS = ("~=", "===", "==", "!=", "<=", ">=", "<", ">")


def _release_prefix_matches(candidate: Version, prefix: tuple[int, ...]) -> bool:
    """True when ``candidate`` starts with the release ``prefix`` (zero padded)."""
    length = len(prefix)
    return _pad(candidate.release, length) == _pad(prefix, length)


def _same_release(candidate: Version, spec: Version) -> bool:
    """True when both versions share epoch and release segments (trailing zeros ignored)."""
    return candidate.epoch == spec.epoch and _strip_zeros(candidate.release) == _strip_zeros(
        spec.release
    )


def _strip_zeros(release: tuple[int, ...]) -> tuple[int, ...]:
    trimmed = list(release)
    while len(trimmed) > 1 and trimmed[-1] == 0:
        trimmed.pop()
    return tuple(trimmed)


@dataclass(frozen=True)
class Specifier:
    """A single PEP 440 clause such as ``>=1.2`` or ``~=2.2.post3``.

    ``==X.*`` and ``!=X.*`` prefix matches are supported.  Pre-release and
    local-label exclusions of ``<``/``>`` follow PEP 440.
    """

    operator: str
    version: str
    wildcard: bool = False
    _parsed: Version = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if self.operator not in _OPS:
            raise InvalidSpecifierError(f"unknown operator: {self.operator!r}")
        if self.wildcard and self.operator not in ("==", "!="):
            raise InvalidSpecifierError("wildcard '.*' is only allowed with == or !=")
        text = self.version
        if self.wildcard:
            if not text.endswith(".*"):
                raise InvalidSpecifierError(f"malformed wildcard version: {text!r}")
            text = text[:-2]
        try:
            parsed = parse_version(text)
        except InvalidVersionError as exc:
            raise InvalidSpecifierError(f"invalid specifier version: {self.version!r}") from exc
        if self.operator == "~=" and len(parsed.release) < 2:
            raise InvalidSpecifierError("~= requires at least two release segments")
        object.__setattr__(self, "_parsed", parsed)

    @classmethod
    def parse(cls, text: str) -> Specifier:
        """Parse one clause such as ``"<3.0"`` (whitespace tolerated)."""
        if not isinstance(text, str):
            raise InvalidSpecifierError(f"specifier must be a string, got {type(text).__name__}")
        match = _SPEC_CLAUSE_RE.match(text)
        if match is None:
            raise InvalidSpecifierError(f"malformed specifier clause: {text!r}")
        op = match["op"]
        version = match["version"]
        wildcard = version.endswith(".*")
        return cls(operator=op, version=version, wildcard=wildcard)

    def __str__(self) -> str:
        return f"{self.operator}{self.version}"

    def contains(self, candidate: Version | str) -> bool:
        """Return True when ``candidate`` satisfies this clause."""
        if isinstance(candidate, str):
            candidate = parse_version(candidate)
        spec = self._parsed
        op = self.operator
        if op == "===":
            return str(candidate).lower() == self.version.lower()
        if op == "==":
            if self.wildcard:
                return candidate.epoch == spec.epoch and _release_prefix_matches(
                    candidate, spec.release
                )
            return candidate == spec
        if op == "!=":
            if self.wildcard:
                return not (
                    candidate.epoch == spec.epoch
                    and _release_prefix_matches(candidate, spec.release)
                )
            return candidate != spec
        if op == "~=":
            if candidate < spec:
                return False
            prefix = spec.release[:-1]
            return candidate.epoch == spec.epoch and _release_prefix_matches(candidate, prefix)
        if op == ">=":
            return candidate >= spec
        if op == "<=":
            return candidate <= spec
        if op == ">":
            if candidate <= spec:
                return False
            if spec.post is None and candidate.post is not None:
                return not _same_release(candidate, spec)
            return True
        # op == "<"
        if candidate >= spec:
            return False
        if spec.pre is None and candidate.pre is not None:
            return not _same_release(candidate, spec)
        return True


@dataclass(frozen=True)
class SpecifierSet:
    """A comma separated set of clauses; all clauses must hold.

    The empty string is a valid set that matches every version.
    """

    clauses: tuple[Specifier, ...] = ()

    @classmethod
    def parse(cls, text: str) -> SpecifierSet:
        if not isinstance(text, str):
            raise InvalidSpecifierError(f"specifier set must be a string, got {type(text).__name__}")
        if not text.strip():
            return cls(())
        parts = [part for part in text.split(",")]
        clauses = []
        for part in parts:
            if not part.strip():
                raise InvalidSpecifierError(f"empty clause in specifier set: {text!r}")
            clauses.append(Specifier.parse(part))
        return cls(tuple(clauses))

    def __str__(self) -> str:
        return ",".join(str(c) for c in self.clauses)

    def contains(self, candidate: Version | str) -> bool:
        if isinstance(candidate, str):
            candidate = parse_version(candidate)
        return all(clause.contains(candidate) for clause in self.clauses)


@dataclass(frozen=True)
class PackageRelease:
    """One published release of a package and the requirements it declares."""

    name: str
    version: str
    requires: Mapping[str, str] = field(default_factory=dict)
    _parsed: Version = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "name", normalize_name(self.name))
        object.__setattr__(self, "_parsed", parse_version(self.version))
        if not isinstance(self.requires, Mapping):
            raise ValueError("requires must be a mapping of name to specifier")
        normalized = {}
        for dep, spec in self.requires.items():
            normalized[normalize_name(dep)] = spec
        object.__setattr__(self, "requires", dict(sorted(normalized.items())))

    @property
    def parsed_version(self) -> Version:
        return self._parsed


@dataclass
class _Constraint:
    spec: SpecifierSet
    source: str


def _describe(constraints: Sequence[_Constraint]) -> str:
    return "; ".join(f"{str(c.spec) or '(any)'} required by {c.source}" for c in constraints)


def resolve(
    requirements: Mapping[str, str],
    index: Sequence[PackageRelease],
) -> dict[str, Version]:
    """Resolve root ``requirements`` against ``index`` with backtracking.

    ``requirements`` maps a package name to a specifier set string (``""`` means
    any version).  Each package is assigned the highest release that satisfies
    every constraint collected so far; when a package has no compatible release,
    or a newly added constraint conflicts with an already chosen version, the
    search backtracks to the next candidate of the most recent choice.

    Returns a mapping of normalised package name to the chosen :class:`Version`,
    sorted by name.  Raises :class:`ResolutionError` with an explanation naming
    the conflicting constraints when no assignment exists.
    """
    if not isinstance(requirements, Mapping):
        raise ValueError("requirements must be a mapping of name to specifier")
    releases: dict[str, list[PackageRelease]] = {}
    for release in index:
        if not isinstance(release, PackageRelease):
            raise ValueError("index entries must be PackageRelease instances")
        releases.setdefault(release.name, []).append(release)
    constraints: dict[str, list[_Constraint]] = {}
    for raw_name, raw_spec in sorted(requirements.items()):
        name = normalize_name(raw_name)
        spec = SpecifierSet.parse(raw_spec)
        constraints.setdefault(name, []).append(_Constraint(spec, "the root requirements"))
    failures: list[str] = []

    def search(chosen: dict[str, PackageRelease], cons: dict[str, list[_Constraint]]):
        open_names = sorted(n for n in cons if n not in chosen)
        if not open_names:
            return chosen
        name = open_names[0]
        candidates = sorted(
            releases.get(name, []), key=lambda r: r.parsed_version, reverse=True
        )
        for candidate in candidates:
            version = candidate.parsed_version
            if not all(c.spec.contains(version) for c in cons[name]):
                continue
            next_chosen = dict(chosen)
            next_chosen[name] = candidate
            next_cons = {k: list(v) for k, v in cons.items()}
            conflict = False
            for dep, spec_text in candidate.requires.items():
                spec = SpecifierSet.parse(spec_text)
                source = f"{name} {version}"
                next_cons.setdefault(dep, []).append(_Constraint(spec, source))
                if dep in next_chosen and not spec.contains(next_chosen[dep].parsed_version):
                    failures.append(
                        f"{dep} {next_chosen[dep].parsed_version} conflicts with "
                        f"{spec} required by {source}"
                    )
                    conflict = True
                    break
            if conflict:
                continue
            result = search(next_chosen, next_cons)
            if result is not None:
                return result
        if not candidates:
            failures.append(
                f"no release of {name} exists; constraints: {_describe(cons[name])}"
            )
        else:
            failures.append(
                f"no version of {name} satisfies: {_describe(cons[name])}; "
                f"available: {', '.join(str(r.parsed_version) for r in candidates)}"
            )
        return None

    result = search({}, constraints)
    if result is None:
        detail = failures[0] if failures else "unknown conflict"
        raise ResolutionError(f"unsatisfiable constraints: {detail}")
    return {name: result[name].parsed_version for name in sorted(result)}
