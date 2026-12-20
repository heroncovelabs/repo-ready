"""Scan pinned SDK and runtime versions for upgrade-compatibility drift.

Pure standard library.  Callers pass the dependency pins they care about as
:class:`PinSpec` values — a package ``name`` with the ``pinned_version`` in
use today and the ``target_version`` it would move to.  Optionally they also
pass the repository's declared ``requires-python`` specifier and the
``target_python`` runtime it would move to.

:func:`scan_readiness` reports one :class:`DriftFinding` per drifted pin
(plus one ``python_drift`` finding when the declared Python requirement
rules out the target runtime):

===============  =========================================================
``kind``         reported when
===============  =========================================================
``major_drift``  pinned and target major versions differ
``minor_drift``  majors match and minor versions differ
``patch_drift``  major and minor match and only patches differ
``python_drift`` the declared ``requires-python`` specifier excludes
                 ``target_python``
===============  =========================================================

Findings are sorted by ``name`` then ``kind``.  Versions are compared on
their numeric release components only (missing components count as zero, so
``3.11`` equals ``3.11.0``) and any pre-release, post-release or local
suffix is ignored.  Pins whose versions cannot be parsed are skipped; a
``requires-python`` value that cannot be evaluated (``3.x``, malformed
specifiers, ...) yields no finding.  ``python_drift`` findings are keyed by
``name`` ``"python"``.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass

__all__ = [
    "DriftFinding",
    "PinSpec",
    "scan_readiness",
    "python_satisfies",
]

MAJOR_DRIFT = "major_drift"
MINOR_DRIFT = "minor_drift"
PATCH_DRIFT = "patch_drift"
PYTHON_DRIFT = "python_drift"

PYTHON_NAME = "python"

Release = tuple[int, ...]

# A version is a dotted numeric release, optionally prefixed (``pypy3.11``,
# ``cpython-3.12``) and followed by the end of the string or a separator such
# as ``-dev``, ``rc1``, ``.post1``, ``+local`` or ``t``.  Tokens such as
# ``3.x`` or ``latest`` do not match and are treated as unparseable.
_VERSION_RE = re.compile(r"^(?:pypy-?|cpython-?)?(\d+(?:\.\d+)*)", re.IGNORECASE)
_SUFFIX_OK_RE = re.compile(
    r"^(?:$|[^0-9A-Za-z.]|\.(?:post|dev)[0-9]|\.(?=[0-9])|[A-Za-z])", re.IGNORECASE
)
_SPECIFIER_RE = re.compile(r"^(~=|===|==|!=|<=|>=|<|>)\s*(\d+(?:\.\d+)*)(\.\*)?$")


@dataclass(frozen=True)
class PinSpec:
    """A package pinned at ``pinned_version`` that would move to ``target_version``."""

    name: str
    pinned_version: str
    target_version: str


@dataclass(frozen=True)
class DriftFinding:
    """One upgrade-compatibility drift signal for ``name``."""

    name: str
    kind: str
    detail: str


def _pad(a: Release, b: Release) -> tuple[Release, Release]:
    width = max(len(a), len(b), 3)
    return a + (0,) * (width - len(a)), b + (0,) * (width - len(b))


def _parse_release(text: str) -> Release | None:
    """Return the numeric release tuple of ``text``, or ``None`` if unparseable."""
    if not isinstance(text, str):
        return None
    text = text.strip()
    match = _VERSION_RE.match(text)
    if not match:
        return None
    if not _SUFFIX_OK_RE.match(text[match.end(1):]):
        return None
    return tuple(int(part) for part in match.group(1).split("."))


def _drift_kind(pinned: Release, target: Release) -> str | None:
    pinned_padded, target_padded = _pad(pinned, target)
    if pinned_padded[:3] == target_padded[:3]:
        return None
    if pinned_padded[0] != target_padded[0]:
        return MAJOR_DRIFT
    if pinned_padded[1] != target_padded[1]:
        return MINOR_DRIFT
    return PATCH_DRIFT


def _parse_specifier(text: str) -> list[tuple[str, Release, bool]] | None:
    """Return ``(operator, release, wildcard)`` clauses, or ``None`` if invalid."""
    if not isinstance(text, str) or not text.strip():
        return None
    clauses: list[tuple[str, Release, bool]] = []
    for part in text.split(","):
        piece = part.strip()
        if not piece:
            return None
        match = _SPECIFIER_RE.match(piece)
        if not match:
            return None
        operator, release, wildcard = match.group(1), match.group(2), bool(match.group(3))
        parsed = tuple(int(n) for n in release.split("."))
        if wildcard and operator not in ("==", "!="):
            return None
        if operator == "~=" and len(parsed) < 2:
            return None
        clauses.append((operator, parsed, wildcard))
    return clauses or None


def _clause_holds(version: Release, operator: str, target: Release, wildcard: bool) -> bool:
    if operator == "~=":
        # ``~=X.Y[.Z]`` is ``>=X.Y[.Z]`` and ``==X.*`` (one component dropped).
        return _clause_holds(version, ">=", target, False) and _clause_holds(
            version, "==", target[:-1], True
        )
    if wildcard:
        # A prefix match: ``==3.12.*`` holds for every 3.12 release.
        padded = version + (0,) * max(0, len(target) - len(version))
        matches = padded[: len(target)] == target
        return matches if operator == "==" else not matches
    if operator == "===":
        return version == target
    left, right = _pad(version, target)
    return {
        "==": left == right,
        "!=": left != right,
        "<": left < right,
        "<=": left <= right,
        ">": left > right,
        ">=": left >= right,
    }[operator]


def python_satisfies(python_version: str, requires_python: str) -> bool | None:
    """Return whether ``python_version`` meets ``requires_python``.

    ``None`` is returned when either value cannot be interpreted.
    """
    clauses = _parse_specifier(requires_python)
    release = _parse_release(python_version)
    if clauses is None or release is None:
        return None
    return all(_clause_holds(release, *clause) for clause in clauses)


def _scan_pins(pins: Iterable[PinSpec]) -> list[DriftFinding]:
    findings: list[DriftFinding] = []
    for pin in pins:
        pinned = _parse_release(pin.pinned_version)
        target = _parse_release(pin.target_version)
        if pinned is None or target is None:
            continue
        kind = _drift_kind(pinned, target)
        if kind is None:
            continue
        findings.append(
            DriftFinding(
                name=pin.name,
                kind=kind,
                detail=(
                    f"{pin.name}: pinned {pin.pinned_version} -> target "
                    f"{pin.target_version} ({kind})"
                ),
            )
        )
    return findings


def _scan_python(
    declared_requires_python: str | None,
    target_python: str | None,
) -> list[DriftFinding]:
    if declared_requires_python is None or target_python is None:
        return []
    satisfied = python_satisfies(target_python, declared_requires_python)
    if satisfied is None or satisfied:
        return []
    return [
        DriftFinding(
            name=PYTHON_NAME,
            kind=PYTHON_DRIFT,
            detail=(
                f"python: target {target_python} does not satisfy declared "
                f"requires-python {declared_requires_python!r}"
            ),
        )
    ]


def scan_readiness(
    pins: Iterable[PinSpec],
    declared_requires_python: str | None = None,
    target_python: str | None = None,
) -> list[DriftFinding]:
    """Return drift findings for ``pins`` and the declared/target Python runtime.

    ``pins`` may be any iterable of :class:`PinSpec` and may be empty.  A
    ``python_drift`` finding is added only when both
    ``declared_requires_python`` and ``target_python`` are given and the
    target runtime is excluded by the declared specifier.  The result is a
    deterministic list sorted by ``(name, kind)``.
    """
    findings = _scan_pins(pins)
    findings.extend(_scan_python(declared_requires_python, target_python))
    findings.sort(key=lambda finding: (finding.name, finding.kind))
    return findings
