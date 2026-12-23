"""PEP 440 version parsing, specifier evaluation and deterministic backtracking resolution.

Only the Python standard library is used.  Public entry points:

* :func:`parse_version` / :class:`Version` - PEP 440 version parsing and ordering.
* :class:`Specifier` / :func:`parse_specifiers` - ``==``, ``!=``, ``>=``, ``<=``,
  ``>``, ``<``, ``~=``, ``===`` clauses and ``==X.*`` / ``!=X.*`` prefix matches,
  comma separated.
* :func:`resolve` - backtracking resolution over a package index.  Versions are
  tried highest first, so the result is deterministic.  When no selection
  satisfies every constraint, :class:`ResolutionError` carries an explanation.

Known simplifications: local version labels (``+local``) are accepted and
ignored for ordering; ``>``/``<`` use plain ordering without the PEP 440
pre-release exclusion rules.
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Union

__all__ = [
    "InvalidSpecifier",
    "InvalidVersion",
    "ResolutionError",
    "Resolution",
    "Specifier",
    "Version",
    "parse_specifiers",
    "parse_version",
    "resolve",
]

_VERSION_RE = re.compile(
    r"v?"
    r"(?:(?P<epoch>\d+)!)?"
    r"(?P<release>\d+(?:\.\d+)*)"
    r"(?:[-_.]?(?P<pre_label>alpha|a|beta|b|preview|pre|rc|c)[-_.]?(?P<pre_num>\d+)?)?"
    r"(?:-(?P<post_implicit>\d+)|[-_.]?(?P<post_label>post|rev|r)[-_.]?(?P<post_num>\d+)?)?"
    r"(?:[-_.]?(?P<dev_label>dev)[-_.]?(?P<dev_num>\d+)?)?"
    r"(?:\+(?P<local>[a-z0-9]+(?:[-_.][a-z0-9]+)*))?"
)
_PRE_RANK = {"a": 0, "b": 1, "rc": 2}
_PRE_ALIASES = {"alpha": "a", "beta": "b", "c": "rc", "pre": "rc", "preview": "rc"}
_SPEC_RE = re.compile(r"\s*(?P<op>===|~=|==|!=|<=|>=|<|>)\s*(?P<version>[^\s,]+)\s*")


class InvalidVersion(ValueError):
    """Raised when a version string is not a valid PEP 440 version."""


class InvalidSpecifier(ValueError):
    """Raised when a specifier clause or specifier set is malformed."""


class ResolutionError(Exception):
    """Raised when no selection of versions satisfies every constraint."""


@dataclass(frozen=True, order=False)
class Version:
    """A parsed PEP 440 version.  Ordering follows PEP 440 (local labels ignored)."""

    text: str
    epoch: int
    release: tuple[int, ...]
    pre: tuple[str, int] | None
    post: int | None
    dev: int | None
    local: str | None = None

    def _key(self) -> tuple[int, tuple[int, ...], int, int, int, float]:
        release = list(self.release)
        while len(release) > 1 and release[-1] == 0:
            release.pop()
        if self.pre is not None:
            rank, number = _PRE_RANK[self.pre[0]], self.pre[1]
        elif self.post is None and self.dev is not None:
            rank, number = -1, 0
        else:
            rank, number = 3, 0
        post = -1 if self.post is None else self.post
        dev = math.inf if self.dev is None else self.dev
        return self.epoch, tuple(release), rank, number, post, dev

    def __lt__(self, other: object) -> bool:
        if not isinstance(other, Version):
            return NotImplemented
        return self._key() < other._key()

    def __le__(self, other: object) -> bool:
        if not isinstance(other, Version):
            return NotImplemented
        return self._key() <= other._key()

    def __gt__(self, other: object) -> bool:
        if not isinstance(other, Version):
            return NotImplemented
        return self._key() > other._key()

    def __ge__(self, other: object) -> bool:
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
        return self.text


def parse_version(text: str) -> Version:
    """Parse a PEP 440 version string.

    Surrounding whitespace and case are ignored.  Raises :class:`InvalidVersion`
    for empty or malformed input.
    """
    if not isinstance(text, str):
        raise InvalidVersion(f"version must be a string, got {type(text).__name__}")
    cleaned = text.strip().lower()
    if not cleaned:
        raise InvalidVersion("version must not be empty")
    match = _VERSION_RE.fullmatch(cleaned)
    if match is None:
        raise InvalidVersion(f"invalid PEP 440 version: {text!r}")
    pre = None
    if match.group("pre_label"):
        label = _PRE_ALIASES.get(match.group("pre_label"), match.group("pre_label"))
        pre = (label, int(match.group("pre_num") or 0))
    post = None
    if match.group("post_implicit") is not None:
        post = int(match.group("post_implicit"))
    elif match.group("post_label"):
        post = int(match.group("post_num") or 0)
    dev = None
    if match.group("dev_label"):
        dev = int(match.group("dev_num") or 0)
    return Version(
        text=text.strip(),
        epoch=int(match.group("epoch") or 0),
        release=tuple(int(part) for part in match.group("release").split(".")),
        pre=pre,
        post=post,
        dev=dev,
        local=match.group("local"),
    )


def _pad(release: tuple[int, ...], width: int) -> tuple[int, ...]:
    return release + (0,) * (width - len(release)) if len(release) < width else release


@dataclass(frozen=True)
class Specifier:
    """One PEP 440 clause such as ``>=1.2`` or ``==1.*``.

    ``version`` is ``None`` only for the arbitrary-equality operator ``===``,
    which compares the normalised text instead of the parsed version.
    """

    op: str
    text: str
    version: Version | None
    prefix: bool = False

    def __str__(self) -> str:
        return f"{self.op}{self.text}"

    def contains(self, candidate: Version) -> bool:
        """Return whether ``candidate`` satisfies this clause."""
        if self.op == "===":
            return candidate.text.lower() == self.text.lower()
        spec = self.version
        assert spec is not None
        if self.prefix:
            width = len(spec.release)
            matched = candidate.epoch == spec.epoch and (
                _pad(candidate.release, width)[:width] == spec.release
            )
            return matched if self.op == "==" else not matched
        if self.op == "~=":
            prefix_len = len(spec.release) - 1
            return candidate >= spec and (
                candidate.epoch == spec.epoch
                and _pad(candidate.release, prefix_len)[:prefix_len] == spec.release[:prefix_len]
            )
        if self.op == "==":
            return candidate == spec
        if self.op == "!=":
            return candidate != spec
        if self.op == ">=":
            return candidate >= spec
        if self.op == "<=":
            return candidate <= spec
        if self.op == ">":
            return candidate > spec
        return candidate < spec


def parse_specifiers(text: str) -> tuple[Specifier, ...]:
    """Parse a comma separated PEP 440 specifier set.

    An empty or whitespace-only string is the unconstrained set and returns ``()``.
    Raises :class:`InvalidSpecifier` for any malformed clause.
    """
    if not isinstance(text, str):
        raise InvalidSpecifier(f"specifier must be a string, got {type(text).__name__}")
    if not text.strip():
        return ()
    specs: list[Specifier] = []
    for part in text.split(","):
        clause = part.strip()
        if not clause:
            raise InvalidSpecifier(f"empty clause in specifier {text!r}")
        match = _SPEC_RE.fullmatch(clause)
        if match is None:
            raise InvalidSpecifier(f"invalid specifier clause {clause!r}")
        op, vtext = match.group("op"), match.group("version")
        if op == "===":
            specs.append(Specifier(op, vtext, None))
            continue
        prefix = vtext.endswith(".*")
        if prefix and op not in ("==", "!="):
            raise InvalidSpecifier(f"wildcard not allowed with {op!r} in {clause!r}")
        base = vtext[:-2] if prefix else vtext
        try:
            version = parse_version(base)
        except InvalidVersion as exc:
            raise InvalidSpecifier(f"invalid version in clause {clause!r}: {exc}") from exc
        if prefix and (version.pre or version.post is not None or version.dev or version.local):
            raise InvalidSpecifier(f"prefix match needs a plain release in {clause!r}")
        if op == "~=" and len(version.release) < 2:
            raise InvalidSpecifier(f"~= needs at least two release components: {clause!r}")
        specs.append(Specifier(op, vtext, version, prefix))
    return tuple(specs)


@dataclass(frozen=True)
class Resolution:
    """Selected versions keyed by normalised package name, sorted by name."""

    selected: Mapping[str, str] = field(default_factory=dict)

    def __getitem__(self, name: str) -> str:
        return self.selected[_normalize(name)]


Requirements = Mapping[str, Union[str, Sequence[str]]]
Index = Mapping[str, Mapping[str, Mapping[str, Union[str, Sequence[str]]]]]
_Constraint = tuple[tuple[Specifier, ...], str]


def _normalize(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def _specs_text(specs: Sequence[Specifier]) -> str:
    return ",".join(str(spec) for spec in specs) or "(any)"


def _spec_input(value: Union[str, Sequence[str]]) -> tuple[Specifier, ...]:
    if isinstance(value, str):
        return parse_specifiers(value)
    specs: list[Specifier] = []
    for item in value:
        specs.extend(parse_specifiers(item))
    return tuple(specs)


def _first_violation(version: Version, constraints: Sequence[_Constraint]) -> str | None:
    for specs, source in constraints:
        for spec in specs:
            if not spec.contains(version):
                return f"{source} requires {spec}"
    return None


def resolve(requirements: Requirements, index: Index) -> Resolution:
    """Resolve root ``requirements`` against ``index`` with backtracking.

    ``index`` maps a package name to ``{version text: {dependency: specifier}}``.
    At every step the alphabetically first unresolved package is chosen and its
    versions are tried highest first; a choice that leads to a dead end is
    abandoned and the next version is tried.  The first complete selection is
    returned, so the result is deterministic.

    Raises :class:`ResolutionError` with an explanation when no selection
    satisfies all constraints, and ``ValueError`` for malformed input.
    """
    if not isinstance(requirements, Mapping) or not isinstance(index, Mapping):
        raise TypeError("requirements and index must be mappings")
    versions: dict[str, dict[str, Version]] = {}
    deps: dict[tuple[str, str], list[tuple[str, tuple[Specifier, ...]]]] = {}
    for raw_name, releases in index.items():
        name = _normalize(_check_name(raw_name))
        versions.setdefault(name, {})
        for text, dependencies in releases.items():
            version = parse_version(text)
            versions[name][text] = version
            deps[(name, text)] = [
                (_normalize(_check_name(dep)), _spec_input(spec))
                for dep, spec in dependencies.items()
            ]
    constraints: dict[str, list[_Constraint]] = {}
    for raw_name, spec in requirements.items():
        name = _normalize(_check_name(raw_name))
        constraints.setdefault(name, []).append((_spec_input(spec), "root requirement"))

    ctx = _Context(versions, deps)
    result, reason = _solve({}, constraints, ctx)
    if result is None:
        raise ResolutionError(reason)
    return Resolution(dict(sorted((name, text) for name, text in result.items())))


def _check_name(name: object) -> str:
    if not isinstance(name, str) or not name.strip():
        raise ValueError(f"package name must be a non-empty string, got {name!r}")
    return name.strip()


@dataclass
class _Context:
    versions: dict[str, dict[str, Version]]
    deps: dict[tuple[str, str], list[tuple[str, tuple[Specifier, ...]]]]


def _solve(
    assigned: dict[str, tuple[str, Version]],
    constraints: dict[str, list[_Constraint]],
    ctx: _Context,
) -> tuple[dict[str, str] | None, str]:
    pending = sorted(name for name in constraints if name not in assigned)
    if not pending:
        return {name: text for name, (text, _) in assigned.items()}, ""
    name = pending[0]
    cons = constraints[name]
    available = ctx.versions.get(name, {})
    if not available:
        return None, f"no versions of {name} are available ({_explain(cons)})"
    candidates = sorted(available.items(), key=lambda item: (item[1], item[0]), reverse=True)
    notes: list[str] = []
    for text, version in candidates:
        violation = _first_violation(version, cons)
        if violation is not None:
            notes.append(f"{name} {text} rejected: {violation}")
            continue
        dependencies = ctx.deps[(name, text)]
        conflict = None
        for dep, specs in dependencies:
            if dep in assigned:
                dep_text, dep_version = assigned[dep]
                if not all(spec.contains(dep_version) for spec in specs):
                    conflict = (
                        f"{name} {text} requires {dep}{_specs_text(specs)}, "
                        f"but {dep} {dep_text} is already selected"
                    )
                    break
        if conflict is not None:
            notes.append(conflict)
            continue
        new_assigned = {**assigned, name: (text, version)}
        new_constraints = {key: list(value) for key, value in constraints.items()}
        for dep, specs in dependencies:
            new_constraints.setdefault(dep, []).append((specs, f"{name} {text}"))
        result, reason = _solve(new_assigned, new_constraints, ctx)
        if result is not None:
            return result, ""
        notes.append(reason)
    return None, f"cannot satisfy {name} ({_explain(cons)}): " + "; ".join(notes)


def _explain(constraints: Sequence[_Constraint]) -> str:
    return "; ".join(f"{source} requires {_specs_text(specs)}" for specs, source in constraints)
