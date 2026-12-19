"""Detect drift between declared manifest dependencies and pinned lockfiles.

The checker compares two already-parsed mappings:

* ``manifest_deps`` maps each *declared* dependency (from ``pyproject.toml``
  or ``package.json``) to its version constraint, e.g. ``">=2.0,<3"`` or
  ``"^1.2.3"``;
* ``lock_deps`` maps each *pinned* dependency (from ``requirements.lock`` or
  ``package-lock.json``) to its exact locked version.

Pass only the direct dependencies recorded in the lockfile as ``lock_deps``;
transitive pins would otherwise be reported as orphaned.

Two constraint dialects are understood, selected with ``ecosystem``:

* ``"python"``: PEP 440 specifiers (``==``, ``!=``, ``<``, ``<=``, ``>``,
  ``>=``, ``~=``, ``===`` and ``==X.*`` prefixes, comma separated).  Names are
  normalised per PEP 503 and environment markers after ``;`` are ignored.
* ``"npm"``: node-semver ranges (``^``, ``~``, ``x``/``*`` wildcards, partial
  versions, hyphen ranges and ``||`` alternatives).  Names match exactly.

Constraints that do not describe a version range (URLs, git references,
dist-tags such as ``latest``) and unparseable locked versions cannot be
verified; such dependencies are listed in :attr:`DriftReport.unchecked`
instead of being reported as mismatches.
"""

from __future__ import annotations

import operator
import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Literal, NamedTuple

__all__ = ["DriftReport", "VersionMismatch", "check_lockfile_drift"]

Ecosystem = Literal["python", "npm"]

_VERSION_RE = re.compile(
    r"v?(?:(?P<epoch>\d+)!)?(?P<release>\d+(?:\.\d+)*)"
    r"(?P<suffix>[0-9a-z._-]*)(?:\+[0-9a-z._-]*)?"
)
_PY_POST_RE = re.compile(r"[-_.]?(?:post|rev|r)[-_.]?\d*|-\d+")
_PY_CLAUSE_RE = re.compile(r"(?P<op>~=|===|==|!=|<=|>=|<|>)?\s*(?P<version>\S+)")
_PY_TAG_ALIASES = {"alpha": "a", "beta": "b", "c": "rc", "pre": "rc", "preview": "rc", "dev": ""}
_TOKEN_RE = re.compile(r"[a-z]+|\d+")
_NAME_SEPARATOR_RE = re.compile(r"[-_.]+")
_NPM_HYPHEN_RE = re.compile(r"(\S+)\s+-\s+(\S+)")
_NPM_OP_SPACE_RE = re.compile(r"(<=|>=|<|>|=|\^|~>?)\s+")
_NPM_TOKEN_RE = re.compile(r"(?P<op><=|>=|<|>|=|\^|~>?|)(?P<version>.*)")
_NPM_PARTIAL_RE = re.compile(
    r"v?(\d+|[x*])(?:\.(\d+|[x*]))?(?:\.(\d+|[x*]))?"
    r"(?P<pre>-[0-9a-z.-]+)?(?:\+[0-9a-z.-]+)?"
)
_OPERATORS: dict[str, Callable[[object, object], bool]] = {
    "<": operator.lt,
    "<=": operator.le,
    ">": operator.gt,
    ">=": operator.ge,
    "==": operator.eq,
    "!=": operator.ne,
}


@dataclass(frozen=True)
class VersionMismatch:
    """A declared dependency whose locked version violates its constraint."""

    name: str
    constraint: str
    locked: str


@dataclass(frozen=True)
class DriftReport:
    """Drift between a manifest and its lockfile.

    ``missing`` lists declared dependencies without a pin, ``orphaned`` lists
    pins no longer declared, ``mismatched`` lists pins outside the declared
    constraint and ``unchecked`` lists dependencies whose constraint or pin
    could not be interpreted.  Every field is sorted by normalised name.
    """

    missing: tuple[str, ...] = ()
    orphaned: tuple[str, ...] = ()
    mismatched: tuple[VersionMismatch, ...] = ()
    unchecked: tuple[str, ...] = ()

    @property
    def has_drift(self) -> bool:
        return bool(self.missing or self.orphaned or self.mismatched)


class _Version(NamedTuple):
    epoch: int
    release: tuple[int, ...]
    phase: int  # 0 = pre-release, 1 = final, 2 = post-release
    tokens: tuple[tuple[int, int, str], ...]


_Comparator = tuple[str, object]


def check_lockfile_drift(
    manifest_deps: Mapping[str, object],
    lock_deps: Mapping[str, object],
    *,
    ecosystem: Ecosystem = "python",
) -> DriftReport:
    """Compare declared constraints against locked versions.

    Names are reported with the spelling used by the side they come from:
    the manifest for missing, mismatched and unchecked entries and the
    lockfile for orphaned ones.
    """
    if ecosystem not in ("python", "npm"):
        raise ValueError(f"unsupported ecosystem: {ecosystem!r}")
    normalize = _normalize_python_name if ecosystem == "python" else str
    declared = {normalize(name): (name, spec) for name, spec in manifest_deps.items()}
    locked = {normalize(name): (name, version) for name, version in lock_deps.items()}

    mismatched: list[VersionMismatch] = []
    unchecked: list[str] = []
    for key in sorted(declared.keys() & locked.keys()):
        name, constraint = declared[key]
        version = locked[key][1]
        satisfied = _satisfies(constraint, version, ecosystem)
        if satisfied is None:
            unchecked.append(name)
        elif not satisfied:
            mismatched.append(VersionMismatch(name, str(constraint), str(version)))

    return DriftReport(
        missing=tuple(declared[key][0] for key in sorted(declared.keys() - locked.keys())),
        orphaned=tuple(locked[key][0] for key in sorted(locked.keys() - declared.keys())),
        mismatched=tuple(mismatched),
        unchecked=tuple(unchecked),
    )


def _normalize_python_name(name: str) -> str:
    return _NAME_SEPARATOR_RE.sub("-", name).lower()


def _satisfies(constraint: object, version: object, ecosystem: Ecosystem) -> bool | None:
    """Return whether ``version`` meets ``constraint``, or ``None`` if unknown."""
    if not isinstance(constraint, str) or not isinstance(version, str):
        return None
    if ecosystem == "python":
        alternatives = _parse_python_constraint(constraint)
    else:
        alternatives = _parse_npm_range(constraint)
    if alternatives is None:
        return None
    if any(not comparators for comparators in alternatives):
        return True
    parsed = _parse_version(version, ecosystem)
    if parsed is None:
        return None
    return any(
        all(_compare(parsed, version, comparator) for comparator in comparators)
        for comparators in alternatives
    )


def _compare(version: _Version, raw: str, comparator: _Comparator) -> bool:
    op, target = comparator
    if op == "===":
        return raw.strip() == target
    assert isinstance(target, _Version)
    if op in ("==*", "!=*"):
        width = len(target.release)
        release = (version.release + (0,) * width)[:width]
        matched = version.epoch == target.epoch and release == target.release
        return matched if op == "==*" else not matched
    return _OPERATORS[op](_sort_key(version), _sort_key(target))


def _sort_key(version: _Version) -> tuple[object, ...]:
    release = version.release
    while len(release) > 1 and release[-1] == 0:
        release = release[:-1]
    return version.epoch, release, version.phase, version.tokens


def _parse_version(text: str, ecosystem: Ecosystem) -> _Version | None:
    match = _VERSION_RE.fullmatch(text.strip().lower())
    if match is None:
        return None
    release = tuple(int(part) for part in match.group("release").split("."))
    suffix = match.group("suffix")
    if not suffix:
        phase, tokens = 1, ()
    elif ecosystem == "npm":
        if not suffix.startswith("-"):
            return None
        phase, tokens = 0, _tokens(suffix, {})
    elif _PY_POST_RE.fullmatch(suffix):
        number = re.search(r"\d+", suffix)
        phase, tokens = 2, ((0, int(number.group()) if number else 0, ""),)
    else:
        phase, tokens = 0, _tokens(suffix, _PY_TAG_ALIASES)
    return _Version(int(match.group("epoch") or 0), release, phase, tokens)


def _tokens(suffix: str, aliases: Mapping[str, str]) -> tuple[tuple[int, int, str], ...]:
    # Numeric identifiers sort before alphanumeric ones, as in semver.
    return tuple(
        (0, int(token), "") if token.isdigit() else (1, 0, aliases.get(token, token))
        for token in _TOKEN_RE.findall(suffix)
    )


def _parse_python_constraint(constraint: str) -> list[list[_Comparator]] | None:
    spec = constraint.split(";", 1)[0].strip()
    if spec in ("", "*"):
        return [[]]
    comparators: list[_Comparator] = []
    for clause in spec.split(","):
        match = _PY_CLAUSE_RE.fullmatch(clause.strip())
        if match is None:
            return None
        op = match.group("op") or "=="
        text = match.group("version")
        if op == "===":
            comparators.append((op, text))
            continue
        if text.endswith(".*"):
            prefix = _parse_version(text[:-2], "python")
            if op not in ("==", "!=") or prefix is None or prefix.phase != 1:
                return None
            comparators.append((op + "*", prefix))
            continue
        version = _parse_version(text, "python")
        if version is None:
            return None
        if op == "~=":
            if len(version.release) < 2:
                return None
            comparators.append((">=", version))
            comparators.append(("==*", _Version(version.epoch, version.release[:-1], 1, ())))
        else:
            comparators.append((op, version))
    return [comparators]


def _parse_npm_range(constraint: str) -> list[list[_Comparator]] | None:
    alternatives: list[list[_Comparator]] = []
    for part in constraint.lower().split("||"):
        part = part.strip()
        hyphen = _NPM_HYPHEN_RE.fullmatch(part)
        if hyphen:
            comparators = _npm_hyphen(hyphen.group(1), hyphen.group(2))
            if comparators is None:
                return None
        else:
            comparators = []
            for token in _NPM_OP_SPACE_RE.sub(r"\1", part).split():
                expanded = _npm_comparator(token)
                if expanded is None:
                    return None
                comparators.extend(expanded)
        alternatives.append(comparators)
    return alternatives


def _npm_partial(text: str) -> tuple[tuple[int, ...], str] | None:
    """Parse a possibly partial version into its leading numbers and pre-release."""
    if text in ("", "*", "x"):
        return (), ""
    match = _NPM_PARTIAL_RE.fullmatch(text)
    if match is None:
        return None
    parts: list[int] = []
    for group in match.groups()[:3]:
        if group is None or not group.isdigit():
            break
        parts.append(int(group))
    pre = (match.group("pre") or "") if len(parts) == 3 else ""
    return tuple(parts), pre


def _npm_bound(parts: tuple[int, ...], pre: str = "") -> _Version:
    padded = parts + (0,) * (3 - len(parts))
    version = _parse_version(".".join(map(str, padded)) + pre, "npm")
    assert version is not None
    return version


def _npm_bump(parts: tuple[int, ...], index: int, pre: str = "-0") -> _Version:
    """Return the version after ``parts`` with component ``index`` incremented.

    The ``-0`` pre-release keeps pre-releases of the next version out of an
    exclusive upper bound, matching node-semver.
    """
    return _npm_bound(parts[:index] + (parts[index] + 1,), pre)


def _npm_comparator(token: str) -> list[_Comparator] | None:
    match = _NPM_TOKEN_RE.fullmatch(token)
    assert match is not None
    op = match.group("op")
    partial = _npm_partial(match.group("version"))
    if partial is None:
        return None
    parts, pre = partial
    count = len(parts)
    if op in ("~", "~>", "^"):
        if count == 0:
            return []
        if op == "^":
            index = next((i for i, part in enumerate(parts) if part), count - 1)
        else:
            index = 1 if count >= 2 else 0
        return [(">=", _npm_bound(parts, pre)), ("<", _npm_bump(parts, index))]
    if count == 0:
        nothing = ("<", _npm_bound((0, 0, 0), "-0"))
        return [nothing] if op in ("<", ">") else []
    if count == 3:
        return [(op if op not in ("", "=") else "==", _npm_bound(parts, pre))]
    if op in ("", "="):
        return [(">=", _npm_bound(parts)), ("<", _npm_bump(parts, count - 1))]
    if op == ">":
        return [(">=", _npm_bump(parts, count - 1, pre=""))]
    if op == ">=":
        return [(">=", _npm_bound(parts))]
    if op == "<":
        return [("<", _npm_bound(parts, "-0"))]
    return [("<", _npm_bump(parts, count - 1))]


def _npm_hyphen(low: str, high: str) -> list[_Comparator] | None:
    lower = _npm_partial(low)
    upper = _npm_partial(high)
    if lower is None or upper is None:
        return None
    comparators: list[_Comparator] = []
    if lower[0]:
        comparators.append((">=", _npm_bound(*lower)))
    upper_parts, upper_pre = upper
    if len(upper_parts) == 3:
        comparators.append(("<=", _npm_bound(upper_parts, upper_pre)))
    elif upper_parts:
        comparators.append(("<", _npm_bump(upper_parts, len(upper_parts) - 1)))
    return comparators
