"""Deterministic PEP 440-style version parsing and constraint solving.

This module uses the standard library only.  It provides:

* :class:`Version` -- a parsed PEP 440 version (epoch, release, pre, post,
  dev and local segments) with total ordering that follows PEP 440 rules.
* :class:`Specifier` / :class:`SpecifierSet` -- constraint evaluation for the
  ``==``, ``!=``, ``>=``, ``<=``, ``>``, ``<`` and ``~=`` operators, including
  ``==X.Y.*`` / ``!=X.Y.*`` prefix matching.
* :func:`resolve` -- a backtracking resolver over an injected package index
  that selects the highest compatible version of every package reachable from
  the root requirements and raises :class:`ResolutionConflict` with a clear
  explanation when the constraints are unsatisfiable.

Everything is deterministic: candidates are tried from highest to lowest
version, packages are visited in sorted order, and no mapping iteration order
leaks into results.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Iterable, Mapping

__all__ = [
    "InvalidVersion",
    "InvalidSpecifier",
    "ResolutionConflict",
    "Version",
    "Specifier",
    "SpecifierSet",
    "Requirement",
    "parse_version",
    "parse_requirement",
    "canonicalize_name",
    "resolve",
]


class InvalidVersion(ValueError):
    """Raised when a version string is not PEP 440 compliant."""


class InvalidSpecifier(ValueError):
    """Raised when a constraint string cannot be parsed."""


_VERSION_RE = re.compile(
    r"""
    ^\s*v?
    (?:(?P<epoch>[0-9]+)!)?
    (?P<release>[0-9]+(?:\.[0-9]+)*)
    (?:[-_.]?(?P<pre_l>a|b|c|rc|alpha|beta|pre|preview)[-_.]?(?P<pre_n>[0-9]+)?)?
    (?:(?:-(?P<post_n1>[0-9]+))|(?:[-_.]?(?P<post_l>post|rev|r)[-_.]?(?P<post_n2>[0-9]+)?))?
    (?:[-_.]?(?P<dev_l>dev)[-_.]?(?P<dev_n>[0-9]+)?)?
    (?:\+(?P<local>[a-z0-9]+(?:[-_.][a-z0-9]+)*))?
    \s*$
    """,
    re.VERBOSE | re.IGNORECASE,
)

_PRE_NORMAL = {"a": "a", "alpha": "a", "b": "b", "beta": "b", "c": "rc", "rc": "rc", "pre": "rc", "preview": "rc"}
_PRE_RANK = {"a": 0, "b": 1, "rc": 2}


def _strip_zeros(release: tuple[int, ...]) -> tuple[int, ...]:
    items = list(release)
    while len(items) > 1 and items[-1] == 0:
        items.pop()
    return tuple(items)


@dataclass(frozen=True)
class Version:
    """A parsed PEP 440 version with PEP 440 ordering."""

    epoch: int
    release: tuple[int, ...]
    pre: tuple[str, int] | None = None
    post: int | None = None
    dev: int | None = None
    local: tuple[int | str, ...] | None = None

    @classmethod
    def parse(cls, text: str) -> "Version":
        if not isinstance(text, str):
            raise InvalidVersion(f"version must be a string, got {type(text).__name__}")
        match = _VERSION_RE.match(text)
        if not match:
            raise InvalidVersion(f"invalid version: {text!r}")
        epoch = int(match.group("epoch") or 0)
        release = tuple(int(part) for part in match.group("release").split("."))
        pre = None
        if match.group("pre_l"):
            pre = (_PRE_NORMAL[match.group("pre_l").lower()], int(match.group("pre_n") or 0))
        post = None
        if match.group("post_n1") is not None:
            post = int(match.group("post_n1"))
        elif match.group("post_l"):
            post = int(match.group("post_n2") or 0)
        dev = None
        if match.group("dev_l"):
            dev = int(match.group("dev_n") or 0)
        local = None
        if match.group("local"):
            local = tuple(
                int(part) if part.isdigit() else part.lower()
                for part in re.split(r"[-_.]", match.group("local"))
            )
        return cls(epoch, release, pre, post, dev, local)

    # -- properties -------------------------------------------------------
    @property
    def is_prerelease(self) -> bool:
        return self.pre is not None or self.dev is not None

    @property
    def public(self) -> "Version":
        return Version(self.epoch, self.release, self.pre, self.post, self.dev, None)

    @property
    def base_version(self) -> "Version":
        return Version(self.epoch, self.release)

    # -- ordering ---------------------------------------------------------
    def _key(self) -> tuple:
        release = _strip_zeros(self.release)
        if self.pre is None and self.post is None and self.dev is not None:
            pre_key: tuple = (-1, 0)  # X.Y.devN sorts before X.YaN
        elif self.pre is None:
            pre_key = (3, 0)
        else:
            pre_key = (_PRE_RANK[self.pre[0]], self.pre[1])
        post_key = (-1,) if self.post is None else (self.post,)
        dev_key = (float("inf"),) if self.dev is None else (self.dev,)
        if self.local is None:
            local_key: tuple = ()
        else:
            local_key = tuple((1, part, "") if isinstance(part, int) else (0, 0, part) for part in self.local)
        return (self.epoch, release, pre_key, post_key, dev_key, (self.local is not None, local_key))

    def __lt__(self, other: "Version") -> bool:
        if not isinstance(other, Version):
            return NotImplemented
        return self._key() < other._key()

    def __le__(self, other: "Version") -> bool:
        if not isinstance(other, Version):
            return NotImplemented
        return self._key() <= other._key()

    def __gt__(self, other: "Version") -> bool:
        if not isinstance(other, Version):
            return NotImplemented
        return self._key() > other._key()

    def __ge__(self, other: "Version") -> bool:
        if not isinstance(other, Version):
            return NotImplemented
        return self._key() >= other._key()

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Version):
            return NotImplemented
        return self._key() == other._key()

    def __hash__(self) -> int:
        return hash(self._key())

    def __str__(self) -> str:
        text = ""
        if self.epoch:
            text += f"{self.epoch}!"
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

    def __repr__(self) -> str:
        return f"Version({str(self)!r})"


def parse_version(text: str | Version) -> Version:
    """Parse ``text`` into a :class:`Version` (a Version is returned as-is)."""
    if isinstance(text, Version):
        return text
    return Version.parse(text)


_SPEC_RE = re.compile(r"^\s*(~=|===|==|!=|<=|>=|<|>)\s*([^\s,;]+)\s*$")


def _pad(release: tuple[int, ...], length: int) -> tuple[int, ...]:
    return release + (0,) * max(0, length - len(release))


@dataclass(frozen=True)
class Specifier:
    """A single version constraint such as ``>=1.2`` or ``~=2.0.1``."""

    operator: str
    version: str

    @classmethod
    def parse(cls, text: str) -> "Specifier":
        match = _SPEC_RE.match(text or "")
        if not match:
            raise InvalidSpecifier(f"invalid specifier: {text!r}")
        operator, version = match.group(1), match.group(2)
        if operator == "===":
            return cls(operator, version)
        if version.endswith(".*"):
            if operator not in ("==", "!="):
                raise InvalidSpecifier(f"wildcard only allowed with == or !=: {text!r}")
            parse_version(version[:-2])
        else:
            parsed = parse_version(version)
            if operator == "~=" and len(parsed.release) < 2:
                raise InvalidSpecifier(f"~= requires at least two release segments: {text!r}")
            if parsed.local is not None and operator not in ("==", "!="):
                raise InvalidSpecifier(f"local versions only allowed with == or !=: {text!r}")
        return cls(operator, version)

    def __str__(self) -> str:
        return f"{self.operator}{self.version}"

    def contains(self, candidate: str | Version, prereleases: bool = True) -> bool:
        """Return whether ``candidate`` satisfies this constraint."""
        if self.operator == "===":
            return str(candidate).strip().lower() == self.version.strip().lower()
        cand = parse_version(candidate)
        if not prereleases and cand.is_prerelease:
            return False
        op = self.operator
        if self.version.endswith(".*"):
            prefix = parse_version(self.version[:-2])
            c_public = cand.public
            matched = c_public.epoch == prefix.epoch and _pad(c_public.release, len(prefix.release))[
                : len(prefix.release)
            ] == prefix.release
            return matched if op == "==" else not matched
        spec = parse_version(self.version)
        if op == "==":
            if spec.local is None:
                return cand.public == spec
            return cand == spec
        if op == "!=":
            if spec.local is None:
                return cand.public != spec
            return cand != spec
        cand_pub = cand.public
        if op == "~=":
            prefix = spec.release[:-1]
            if cand_pub < spec:
                return False
            return cand_pub.epoch == spec.epoch and _pad(cand_pub.release, len(prefix))[: len(prefix)] == prefix
        if op == ">=":
            return cand_pub >= spec
        if op == "<=":
            return cand_pub <= spec
        if op == ">":
            if not cand_pub > spec:
                return False
            # >V excludes post-releases of V unless V is itself a post-release.
            if spec.post is None and cand_pub.post is not None and cand_pub.base_version == spec.base_version:
                return False
            return True
        if op == "<":
            if not cand_pub < spec:
                return False
            # <V excludes pre-releases of V unless V is itself a pre-release.
            if not spec.is_prerelease and cand_pub.is_prerelease and cand_pub.base_version == spec.base_version:
                return False
            return True
        raise InvalidSpecifier(f"unsupported operator {op!r}")  # pragma: no cover


@dataclass(frozen=True)
class SpecifierSet:
    """A conjunction of :class:`Specifier` constraints (comma separated)."""

    specifiers: tuple[Specifier, ...] = ()

    @classmethod
    def parse(cls, text: str | None) -> "SpecifierSet":
        if text is None or not text.strip():
            return cls(())
        parts = [part for part in text.split(",")]
        if any(not part.strip() for part in parts):
            raise InvalidSpecifier(f"empty constraint in {text!r}")
        return cls(tuple(Specifier.parse(part) for part in parts))

    def __and__(self, other: "SpecifierSet") -> "SpecifierSet":
        return SpecifierSet(self.specifiers + other.specifiers)

    def __str__(self) -> str:
        return ",".join(sorted(str(spec) for spec in self.specifiers))

    def __bool__(self) -> bool:
        return bool(self.specifiers)

    def _explicit_prerelease(self) -> bool:
        for spec in self.specifiers:
            if spec.operator in ("==", ">=", "<=", "~=", "===") and not spec.version.endswith(".*"):
                try:
                    if parse_version(spec.version).is_prerelease:
                        return True
                except InvalidVersion:
                    continue
        return False

    def contains(self, candidate: str | Version, prereleases: bool | None = None) -> bool:
        cand = parse_version(candidate)
        allow = self._explicit_prerelease() if prereleases is None else prereleases
        if cand.is_prerelease and not allow:
            return False
        return all(spec.contains(cand) for spec in self.specifiers)

    def __contains__(self, candidate: str | Version) -> bool:
        return self.contains(candidate)

    def filter(self, candidates: Iterable[str | Version], prereleases: bool | None = None) -> list[Version]:
        """Return matching candidates, highest first.

        As with pip, pre-releases are only returned if explicitly allowed or
        if no final release matches.
        """
        parsed = sorted({parse_version(c) for c in candidates}, reverse=True)
        chosen = [c for c in parsed if self.contains(c, prereleases)]
        if not chosen and prereleases is None:
            chosen = [c for c in parsed if self.contains(c, True)]
        return chosen


def canonicalize_name(name: str) -> str:
    """Return the PEP 503 normalized form of a project name."""
    return re.sub(r"[-_.]+", "-", name).strip().lower()


_NAME_RE = re.compile(r"^\s*([A-Za-z0-9](?:[A-Za-z0-9._-]*[A-Za-z0-9])?)\s*(?:\[[^\]]*\])?\s*(.*)$")


@dataclass(frozen=True)
class Requirement:
    """A requirement: a canonical name plus a :class:`SpecifierSet`."""

    name: str
    specifier: SpecifierSet = field(default_factory=SpecifierSet)

    def __str__(self) -> str:
        return f"{self.name}{self.specifier}"


def parse_requirement(text: str) -> Requirement:
    """Parse ``"name >=1,<2"`` (markers after ``;`` are ignored)."""
    if not isinstance(text, str):
        raise InvalidSpecifier(f"requirement must be a string, got {type(text).__name__}")
    body = text.split(";", 1)[0].strip()
    match = _NAME_RE.match(body)
    if not match:
        raise InvalidSpecifier(f"invalid requirement: {text!r}")
    spec_text = match.group(2).strip()
    if spec_text.startswith("(") and spec_text.endswith(")"):
        spec_text = spec_text[1:-1]
    return Requirement(canonicalize_name(match.group(1)), SpecifierSet.parse(spec_text))


# ---------------------------------------------------------------------------
# Resolution
# ---------------------------------------------------------------------------


class ResolutionConflict(Exception):
    """Raised when requirements cannot be satisfied.

    ``package`` is the package that ran out of candidates, ``constraints``
    lists ``(required_by, specifier)`` pairs that applied to it and
    ``available`` the versions known in the index.
    """

    def __init__(self, package: str, constraints: list[tuple[str, str]], available: list[str]):
        self.package = package
        self.constraints = sorted(constraints)
        self.available = available
        lines = [f"no version of {package!r} satisfies all constraints:"]
        for origin, spec in self.constraints:
            lines.append(f"  - {origin} requires {package}{spec or ' (any)'}")
        lines.append("  available versions: " + (", ".join(available) if available else "(none)"))
        self.explanation = "\n".join(lines)
        super().__init__(self.explanation)


Index = Mapping[str, Mapping[str, Iterable[str]]]


def _normalize_index(index: Index) -> dict[str, dict[Version, list[Requirement]]]:
    normalized: dict[str, dict[Version, list[Requirement]]] = {}
    for name, versions in index.items():
        bucket = normalized.setdefault(canonicalize_name(name), {})
        for version, deps in versions.items():
            if isinstance(deps, str):
                raise TypeError(f"dependencies of {name} {version} must be an iterable of strings")
            bucket[parse_version(version)] = [parse_requirement(dep) for dep in (deps or ())]
    return normalized


def resolve(
    requirements: Iterable[str | Requirement],
    index: Index,
    *,
    prereleases: bool = False,
    max_steps: int = 100_000,
) -> dict[str, str]:
    """Resolve ``requirements`` against ``index`` and return ``{name: version}``.

    ``index`` maps package name to a mapping of version string to the list of
    requirement strings that version depends on.  The resolver picks the
    highest version of each package compatible with every constraint placed
    on it, backtracking over earlier choices when a later package becomes
    unsatisfiable.  The result is sorted by package name.

    Raises :class:`ResolutionConflict` when no assignment exists.
    """
    graph = _normalize_index(index)
    roots = [parse_requirement(r) if isinstance(r, str) else r for r in requirements]
    root_constraints: list[tuple[str, Requirement]] = [("<root>", r) for r in roots]
    steps = [0]
    best_failure: list[ResolutionConflict | None] = [None]

    def constraints_for(name: str, constraints: list[tuple[str, Requirement]]) -> list[tuple[str, Requirement]]:
        return [(origin, req) for origin, req in constraints if req.name == name]

    def candidates(name: str, applied: list[tuple[str, Requirement]]) -> list[Version]:
        combined = SpecifierSet(tuple(s for _, req in applied for s in req.specifier.specifiers))
        available = graph.get(name, {})
        allow = True if prereleases else None
        if allow is None:
            matches = sorted((v for v in available if combined.contains(v, None)), reverse=True)
            if not matches:
                matches = sorted((v for v in available if combined.contains(v, True)), reverse=True)
            return matches
        return sorted((v for v in available if combined.contains(v, True)), reverse=True)

    def record_failure(name: str, applied: list[tuple[str, Requirement]]) -> ResolutionConflict:
        conflict = ResolutionConflict(
            name,
            [(origin, str(req.specifier)) for origin, req in applied],
            [str(v) for v in sorted(graph.get(name, {}))],
        )
        if best_failure[0] is None:
            best_failure[0] = conflict
        return conflict

    def solve(pinned: dict[str, Version], constraints: list[tuple[str, Requirement]]) -> dict[str, Version] | None:
        steps[0] += 1
        if steps[0] > max_steps:
            raise RuntimeError(f"resolution exceeded {max_steps} steps")
        # Check existing pins against all constraints.
        for origin, req in constraints:
            if req.name in pinned and not req.specifier.contains(pinned[req.name], True):
                record_failure(req.name, constraints_for(req.name, constraints))
                return None
        pending = sorted({req.name for _, req in constraints if req.name not in pinned})
        if not pending:
            return pinned
        # Most-constrained first: fewest candidates, then name.
        options = []
        for name in pending:
            applied = constraints_for(name, constraints)
            options.append((len(candidates(name, applied)), name, applied))
        options.sort(key=lambda item: (item[0], item[1]))
        _, name, applied = options[0]
        cands = candidates(name, applied)
        if not cands:
            record_failure(name, applied)
            return None
        for version in cands:
            origin = f"{name}=={version}"
            new_constraints = constraints + [(origin, dep) for dep in graph[name][version]]
            result = solve({**pinned, name: version}, new_constraints)
            if result is not None:
                return result
        return None

    solution = solve({}, root_constraints)
    if solution is None:
        assert best_failure[0] is not None
        raise best_failure[0]
    return {name: str(solution[name]) for name in sorted(solution)}
