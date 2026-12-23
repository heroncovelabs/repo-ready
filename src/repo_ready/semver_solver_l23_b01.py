"""PEP 440 version parsing, specifier evaluation and backtracking resolution.

Pure standard library.  Versions are parsed into :class:`Version` values that
compare according to PEP 440 ordering (epoch, release, pre-, post- and dev-
releases).  Local version labels (``+local``) are parsed and kept, but ignored
when ordering, which is the documented simplification of this module.

Specifiers are comma separated clauses using ``==``, ``!=``, ``>=``, ``<=``,
``>``, ``<``, ``~=``; ``==X.*`` and ``!=X.*`` prefix matches are also accepted.
A specifier clause without an operator is an error; an empty specifier string
means "any version".  Pre-releases are not excluded implicitly.

:func:`resolve` performs a deterministic depth-first search: packages are
processed in alphabetical order and candidate versions are tried highest
first.  When a package has no compatible candidate the search backtracks to
the most recent choice that still has untried candidates.  If no assignment
exists a :class:`ResolutionError` lists the conflicting requirements.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import NamedTuple

__all__ = [
    "Clause",
    "ResolutionError",
    "Resolution",
    "Version",
    "compare_versions",
    "parse_specifier",
    "parse_version",
    "resolve",
    "satisfies",
]

_VERSION_PATTERN = re.compile(
    r"""
    ^\s*v?
    (?:(?P<epoch>\d+)!)?
    (?P<release>\d+(?:\.\d+)*)
    (?:[-_.]?(?P<pre_tag>alpha|a|beta|b|preview|pre|c|rc)[-_.]?(?P<pre_num>\d+)?)?
    (?:-(?P<post_implicit>\d+)|[-_.]?(?P<post_tag>post|rev|r)[-_.]?(?P<post_num>\d+)?)?
    (?:[-_.]?(?P<dev_tag>dev)[-_.]?(?P<dev_num>\d+)?)?
    (?:\+(?P<local>[a-z0-9]+(?:[-_.][a-z0-9]+)*))?
    \s*$
    """,
    re.IGNORECASE | re.VERBOSE,
)

_PRE_RANK = {"a": 0, "alpha": 0, "b": 1, "beta": 1, "c": 2, "rc": 2, "pre": 2, "preview": 2}
_CLAUSE_PATTERN = re.compile(r"^\s*(~=|==|!=|<=|>=|<|>)\s*(\S+?)\s*$")
_OPERATORS = ("~=", "==", "!=", "<=", ">=", "<", ">")


@dataclass(frozen=True)
class Version:
    """A parsed PEP 440 version.

    ``text`` is the normalised spelling used in messages; ``key`` is the
    ordering key used by :func:`compare_versions`.
    """

    text: str
    epoch: int
    release: tuple[int, ...]
    pre: tuple[int, int] | None
    post: int | None
    dev: int | None
    local: str | None
    key: tuple

    def __str__(self) -> str:
        return self.text


class Clause(NamedTuple):
    """One ``operator version`` clause of a specifier set."""

    op: str
    version: str


class Resolution(NamedTuple):
    """The chosen version for every package in the solved graph."""

    pins: dict[str, str]


class ResolutionError(Exception):
    """Raised when no assignment of versions satisfies all requirements."""


def _build_key(
    epoch: int,
    release: tuple[int, ...],
    pre: tuple[int, int] | None,
    post: int | None,
    dev: int | None,
) -> tuple:
    trimmed = list(release)
    while len(trimmed) > 1 and trimmed[-1] == 0:
        trimmed.pop()
    if pre is None and post is None and dev is not None:
        pre_key: tuple = (0, 0, 0)
    elif pre is None:
        pre_key = (2, 0, 0)
    else:
        pre_key = (1, pre[0], pre[1])
    post_key = (0, 0) if post is None else (1, post)
    dev_key = (1, 0) if dev is None else (0, dev)
    return (epoch, tuple(trimmed), pre_key, post_key, dev_key)


def parse_version(text: str) -> Version:
    """Parse a PEP 440 version string.

    Raises ``ValueError`` for non-string, empty or malformed input.
    """
    if not isinstance(text, str):
        raise ValueError(f"version must be a string, got {type(text).__name__}")
    if not text.strip():
        raise ValueError("version must not be empty")
    match = _VERSION_PATTERN.match(text)
    if match is None:
        raise ValueError(f"invalid PEP 440 version: {text!r}")
    epoch = int(match.group("epoch") or 0)
    release = tuple(int(part) for part in match.group("release").split("."))
    pre = None
    if match.group("pre_tag"):
        tag = match.group("pre_tag").lower()
        pre = (_PRE_RANK[tag], int(match.group("pre_num") or 0))
    post = None
    if match.group("post_implicit") is not None:
        post = int(match.group("post_implicit"))
    elif match.group("post_tag") is not None:
        post = int(match.group("post_num") or 0)
    dev = None
    if match.group("dev_tag") is not None:
        dev = int(match.group("dev_num") or 0)
    local = match.group("local")
    if local is not None:
        local = local.lower()
    base = ".".join(str(part) for part in release)
    text_norm = f"{epoch}!" if epoch else ""
    text_norm += base
    if pre is not None:
        text_norm += f"{('a', 'b', 'rc')[pre[0]]}{pre[1]}"
    if post is not None:
        text_norm += f".post{post}"
    if dev is not None:
        text_norm += f".dev{dev}"
    if local is not None:
        text_norm += f"+{local}"
    return Version(
        text=text_norm,
        epoch=epoch,
        release=release,
        pre=pre,
        post=post,
        dev=dev,
        local=local,
        key=_build_key(epoch, release, pre, post, dev),
    )


def compare_versions(left: str | Version, right: str | Version) -> int:
    """Return -1, 0 or 1 according to PEP 440 ordering of two versions."""
    a = left if isinstance(left, Version) else parse_version(left)
    b = right if isinstance(right, Version) else parse_version(right)
    if a.key < b.key:
        return -1
    if a.key > b.key:
        return 1
    return 0


def parse_specifier(spec: str) -> tuple[Clause, ...]:
    """Parse a comma separated specifier set into clauses.

    An empty or whitespace-only string yields no clauses (any version
    matches).  Raises ``ValueError`` for a clause without a valid operator,
    an empty clause between commas, or an invalid version.
    """
    if not isinstance(spec, str):
        raise ValueError(f"specifier must be a string, got {type(spec).__name__}")
    if not spec.strip():
        return ()
    clauses: list[Clause] = []
    for raw in spec.split(","):
        match = _CLAUSE_PATTERN.match(raw)
        if match is None:
            raise ValueError(f"invalid specifier clause: {raw.strip()!r} in {spec!r}")
        op, version = match.group(1), match.group(2)
        if version.endswith(".*"):
            if op not in ("==", "!="):
                raise ValueError(f"wildcard only allowed with == or != in {spec!r}")
            parse_version(version[:-2])
        elif op == "~=":
            base = parse_version(version)
            if len(base.release) < 2:
                raise ValueError(f"~= requires at least two release segments: {version!r}")
        else:
            parse_version(version)
        clauses.append(Clause(op, version))
    return tuple(clauses)


def _matches_clause(candidate: Version, clause: Clause) -> bool:
    op, text = clause.op, clause.version
    if text.endswith(".*"):
        prefix = parse_version(text[:-2]).release
        head = candidate.release[: len(prefix)]
        same = len(candidate.release) >= len(prefix) and head == prefix
        return same if op == "==" else not same
    target = parse_version(text)
    if op == "~=":
        prefix = target.release[:-1]
        head = candidate.release[: len(prefix)]
        return head == prefix and candidate.key >= target.key
    if op == "==":
        return candidate.key == target.key
    if op == "!=":
        return candidate.key != target.key
    if op == ">=":
        return candidate.key >= target.key
    if op == "<=":
        return candidate.key <= target.key
    if op == ">":
        return candidate.key > target.key
    if op == "<":
        return candidate.key < target.key
    raise ValueError(f"unknown operator {op!r}")


def satisfies(version: str | Version, spec: str | Sequence[Clause]) -> bool:
    """Return True when ``version`` satisfies every clause of ``spec``."""
    parsed = version if isinstance(version, Version) else parse_version(version)
    clauses = parse_specifier(spec) if isinstance(spec, str) else tuple(spec)
    return all(_matches_clause(parsed, clause) for clause in clauses)


Index = Mapping[str, Mapping[str, Mapping[str, str]]]
_Constraints = dict[str, list[tuple[str, str]]]


def _validate_index(index: Index) -> None:
    if not isinstance(index, Mapping):
        raise ValueError("index must be a mapping of package -> version -> dependencies")
    for name, versions in index.items():
        if not isinstance(name, str) or not name.strip():
            raise ValueError("package names must be non-empty strings")
        if not isinstance(versions, Mapping) or not versions:
            raise ValueError(f"package {name!r} must list at least one version")
        for version, deps in versions.items():
            parse_version(version)
            if not isinstance(deps, Mapping):
                raise ValueError(f"dependencies of {name}=={version} must be a mapping")
            for dep_name, spec in deps.items():
                if not isinstance(dep_name, str) or not dep_name.strip():
                    raise ValueError(f"invalid dependency name in {name}=={version}")
                parse_specifier(spec)


def _describe(package: str, constraints: list[tuple[str, str]]) -> str:
    return ", ".join(f"{requirer} needs {package}{spec}" for requirer, spec in constraints)


def resolve(requirements: Mapping[str, str], index: Index) -> Resolution:
    """Resolve ``requirements`` against ``index`` with backtracking.

    ``requirements`` maps package names to specifier strings (the root
    requirements).  ``index`` maps each package name to ``{version: {dep:
    specifier}}``.  Packages are decided in alphabetical order and the
    highest version satisfying every constraint collected so far is tried
    first.  Returns a :class:`Resolution` whose ``pins`` map is sorted by name.

    Raises ``ValueError`` for malformed input and :class:`ResolutionError`
    when no consistent assignment exists; the message names the last
    conflict recorded during the search.
    """
    if not isinstance(requirements, Mapping):
        raise ValueError("requirements must be a mapping of name -> specifier")
    _validate_index(index)
    constraints: _Constraints = {}
    for name, spec in requirements.items():
        if not isinstance(name, str) or not name.strip():
            raise ValueError("requirement names must be non-empty strings")
        parse_specifier(spec)
        constraints.setdefault(name, []).append(("root", spec))
    failure: list[str] = []

    def search(pins: dict[str, str], cons: _Constraints, depth: int) -> dict[str, str] | None:
        pending = sorted(name for name in cons if name not in pins)
        if not pending:
            return pins
        name = pending[0]
        known = index.get(name, {})
        versions = sorted(known, key=lambda v: parse_version(v).key, reverse=True)
        for candidate in versions:
            if not all(satisfies(candidate, spec) for _, spec in cons[name]):
                continue
            next_pins = dict(pins)
            next_pins[name] = candidate
            next_cons: _Constraints = {key: list(value) for key, value in cons.items()}
            conflict = None
            for dep_name, dep_spec in sorted(known[candidate].items()):
                next_cons.setdefault(dep_name, []).append((f"{name}=={candidate}", dep_spec))
                if dep_name in next_pins and not satisfies(next_pins[dep_name], dep_spec):
                    conflict = (
                        f"{name}=={candidate} needs {dep_name}{dep_spec} but "
                        f"{dep_name}=={next_pins[dep_name]} is pinned"
                    )
                    break
            if conflict is not None:
                failure.append(f"depth {depth}: {conflict}")
                continue
            result = search(next_pins, next_cons, depth + 1)
            if result is not None:
                return result
        if known:
            reason = (
                f"depth {depth}: no version of {name} satisfies "
                f"[{_describe(name, cons[name])}] (available: "
                f"{', '.join(sorted(known, key=lambda v: parse_version(v).key))})"
            )
        else:
            reason = f"depth {depth}: unknown package {name} ({_describe(name, cons[name])})"
        failure.append(reason)
        return None

    solved = search({}, constraints, 0)
    if solved is None:
        last = failure[-1] if failure else "no candidates"
        raise ResolutionError(f"unsatisfiable requirements; last conflict: {last}")
    return Resolution(pins={name: solved[name] for name in sorted(solved)})
