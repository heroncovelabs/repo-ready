"""Detect license conflicts between a project and its dependencies.

Pure standard library.  :func:`detectLicenseConflicts` compares a project's
declared license with the licenses of its dependencies and returns a
:class:`LicenseConflictReport`: one :class:`LicenseConflict` per conflicting
dependency plus a deterministic summary.

Every license identifier falls into one of the :data:`CATEGORIES`:

- ``permissive``: MIT, Apache-2.0, BSD, ISC, ...;
- ``weak_copyleft``: LGPL, MPL, EPL, CDDL, ...;
- ``strong_copyleft``: GPL, EUPL, OSL, ...;
- ``network_copyleft``: AGPL and SSPL, whose terms also reach network use;
- ``proprietary``: proprietary or unlicensed code;
- ``unknown``: a missing, unrecognised or unparseable license.

The severity of a conflict depends only on the project category and the
dependency category (see :data:`_SEVERITY_MATRIX`), with one refinement: a
``GPL-2.0-only`` project cannot include Apache-2.0 or (L/A)GPL-3.0 code, which
is a ``high`` conflict.  Severities are ordered as in :data:`SEVERITIES`.

Identifiers match case-insensitively and a trailing ``+`` ("or later") is
accepted.  A dependency license may be a simple SPDX expression: ``OR`` picks
the least conflicting option, ``AND`` the most conflicting one, and ``AND``
binds tighter than ``OR``.  Expressions with parentheses are not supported
and classify as ``unknown``.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass

__all__ = [
    "CATEGORIES",
    "SEVERITIES",
    "LicenseConflict",
    "LicenseConflictReport",
    "classify_license",
    "detectLicenseConflicts",
]

CATEGORIES: tuple[str, ...] = (
    "permissive",
    "weak_copyleft",
    "strong_copyleft",
    "network_copyleft",
    "proprietary",
    "unknown",
)

#: Severities ordered from least to most serious.
SEVERITIES: tuple[str, ...] = ("low", "medium", "high", "critical")

_SEVERITY_RANK: dict[str, int] = {severity: rank for rank, severity in enumerate(SEVERITIES)}

_LICENSES: dict[str, tuple[str, ...]] = {
    "permissive": (
        "0BSD",
        "Apache-2.0",
        "BSD-2-Clause",
        "BSD-3-Clause",
        "BSL-1.0",
        "CC0-1.0",
        "ISC",
        "MIT",
        "MIT-0",
        "PSF-2.0",
        "Python-2.0",
        "Unlicense",
        "WTFPL",
        "Zlib",
    ),
    "weak_copyleft": (
        "CDDL-1.0",
        "CDDL-1.1",
        "EPL-1.0",
        "EPL-2.0",
        "LGPL-2.1",
        "LGPL-2.1-only",
        "LGPL-2.1-or-later",
        "LGPL-3.0",
        "LGPL-3.0-only",
        "LGPL-3.0-or-later",
        "MPL-2.0",
    ),
    "strong_copyleft": (
        "EUPL-1.2",
        "GPL-2.0",
        "GPL-2.0-only",
        "GPL-2.0-or-later",
        "GPL-3.0",
        "GPL-3.0-only",
        "GPL-3.0-or-later",
        "OSL-3.0",
    ),
    "network_copyleft": (
        "AGPL-3.0",
        "AGPL-3.0-only",
        "AGPL-3.0-or-later",
        "SSPL-1.0",
    ),
    "proprietary": (
        "Commercial",
        "LicenseRef-Proprietary",
        "Proprietary",
        "UNLICENSED",
    ),
}

#: Lower-cased identifier mapped to ``(canonical id, category)``.
_TABLE: dict[str, tuple[str, str]] = {
    spdx.lower(): (spdx, category) for category, ids in _LICENSES.items() for spdx in ids
}

#: ``_SEVERITY_MATRIX[project category][dependency category]``; a missing
#: entry means the combination does not conflict.
_SEVERITY_MATRIX: dict[str, dict[str, str]] = {
    "permissive": {
        "weak_copyleft": "low",
        "strong_copyleft": "high",
        "network_copyleft": "critical",
        "proprietary": "medium",
        "unknown": "medium",
    },
    "weak_copyleft": {
        "strong_copyleft": "high",
        "network_copyleft": "critical",
        "proprietary": "medium",
        "unknown": "medium",
    },
    "strong_copyleft": {
        "network_copyleft": "medium",
        "proprietary": "high",
        "unknown": "medium",
    },
    "network_copyleft": {
        "proprietary": "high",
        "unknown": "medium",
    },
    "proprietary": {
        "weak_copyleft": "medium",
        "strong_copyleft": "critical",
        "network_copyleft": "critical",
        "unknown": "medium",
    },
    "unknown": {
        "weak_copyleft": "low",
        "strong_copyleft": "medium",
        "network_copyleft": "high",
        "proprietary": "medium",
        "unknown": "medium",
    },
}

#: Licenses a ``GPL-2.0-only`` project cannot include.
_GPL2_ONLY_INCOMPATIBLE = frozenset(
    {
        "AGPL-3.0",
        "AGPL-3.0-only",
        "AGPL-3.0-or-later",
        "Apache-2.0",
        "GPL-3.0",
        "GPL-3.0-only",
        "GPL-3.0-or-later",
        "LGPL-3.0",
        "LGPL-3.0-only",
        "LGPL-3.0-or-later",
    }
)
_GPL2_ONLY = frozenset({"GPL-2.0", "GPL-2.0-only"})


@dataclass(frozen=True)
class LicenseConflict:
    """A dependency whose license conflicts with the project license.

    Attributes:
        dependency: Dependency name, stripped of surrounding whitespace.
        license: The declared license text (trimmed); ``""`` when missing.
        category: The :data:`CATEGORIES` entry of the deciding license.
        severity: One of :data:`SEVERITIES`.
        reason: Human-readable explanation of the conflict.
    """

    dependency: str
    license: str
    category: str
    severity: str
    reason: str

    def to_dict(self) -> dict[str, str]:
        """Return a JSON-ready dict."""
        return {
            "dependency": self.dependency,
            "license": self.license,
            "category": self.category,
            "severity": self.severity,
            "reason": self.reason,
        }


@dataclass(frozen=True)
class LicenseConflictReport:
    """Conflicts sorted by descending severity, then name, plus a summary."""

    conflicts: tuple[LicenseConflict, ...]
    summary: dict[str, object]

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-ready dict."""
        return {
            "conflicts": [conflict.to_dict() for conflict in self.conflicts],
            "summary": self.summary,
        }


def _identify(identifier: str) -> tuple[str, str]:
    """Return ``(canonical id, category)`` for one license identifier."""
    base = identifier[:-1] if identifier.endswith("+") and len(identifier) > 1 else identifier
    entry = _TABLE.get(base.lower())
    if entry is None:
        return identifier, "unknown"
    canonical, category = entry
    if base != identifier:
        # "GPL-2.0+" means "GPL-2.0-or-later"; other ids keep the "+".
        or_later = f"{canonical}-or-later"
        canonical = _TABLE[or_later.lower()][0] if or_later.lower() in _TABLE else canonical + "+"
    return canonical, category


def _parse(expression: str) -> list[list[str]] | None:
    """Split ``expression`` into ``OR`` alternatives of ``AND`` terms.

    Returns None when the expression is empty, uses parentheses or is
    malformed.
    """
    tokens = expression.split()
    if not tokens or any("(" in token or ")" in token for token in tokens):
        return None
    alternatives: list[list[str]] = [[]]
    expect_id = True
    for token in tokens:
        keyword = token.upper()
        if keyword in ("AND", "OR"):
            if expect_id:
                return None
            if keyword == "OR":
                alternatives.append([])
            expect_id = True
        elif expect_id:
            alternatives[-1].append(token)
            expect_id = False
        else:
            return None
    return None if expect_id else alternatives


def classify_license(expression: str | None) -> str:
    """Return the :data:`CATEGORIES` entry of a single license identifier.

    Compound expressions, empty or unrecognised identifiers are ``unknown``.
    """
    terms = _parse(expression or "")
    if terms is None or len(terms) != 1 or len(terms[0]) != 1:
        return "unknown"
    return _identify(terms[0][0])[1]


def _rank(severity: str | None) -> int:
    return -1 if severity is None else _SEVERITY_RANK[severity]


def _assess(project: tuple[str, str], identifier: str) -> tuple[str, str, str | None]:
    """Return ``(canonical id, category, severity or None)`` for one dependency id."""
    canonical, category = _identify(identifier)
    project_id, project_category = project
    if project_id in _GPL2_ONLY and canonical in _GPL2_ONLY_INCOMPATIBLE:
        return canonical, category, "high"
    return canonical, category, _SEVERITY_MATRIX[project_category].get(category)


def _reason(project: tuple[str, str], canonical: str, category: str) -> str:
    project_id = project[0] or "(none)"
    project_category = project[1]
    if category == "unknown":
        return (
            f"license {canonical or '(none)'} is unknown; "
            f"compatibility with {project_id} cannot be verified"
        )
    if project_category == "unknown":
        return f"{category} license {canonical} used by a project with unknown license {project_id}"
    return (
        f"{category} license {canonical} conflicts with "
        f"{project_category} project license {project_id}"
    )


def _evaluate(
    name: str, license_text: str, project: tuple[str, str]
) -> tuple[str, LicenseConflict | None]:
    """Return the dependency category and its conflict, if any."""
    alternatives = _parse(license_text)
    if alternatives is None:
        assessed = (license_text, "unknown", _SEVERITY_MATRIX[project[1]].get("unknown"))
    else:
        # AND imposes the most conflicting term, OR allows the least conflicting option.
        assessed = min(
            (
                max((_assess(project, term) for term in terms), key=lambda item: _rank(item[2]))
                for terms in alternatives
            ),
            key=lambda item: _rank(item[2]),
        )
    canonical, category, severity = assessed
    if severity is None:
        return category, None
    return category, LicenseConflict(
        name, license_text, category, severity, _reason(project, canonical, category)
    )


def _entries(dependency_licenses: object) -> list[tuple[str, str]]:
    """Normalise the inventory into ``(name, license text)`` pairs."""
    if isinstance(dependency_licenses, Mapping):
        items: Iterable[object] = dependency_licenses.items()
    elif isinstance(dependency_licenses, (str, bytes, bytearray)) or not isinstance(
        dependency_licenses, Iterable
    ):
        raise TypeError("dependency_licenses must be a mapping or a sequence of pairs")
    else:
        items = dependency_licenses
    entries: list[tuple[str, str]] = []
    for item in items:
        if isinstance(item, (str, bytes, bytearray)) or not isinstance(item, Iterable):
            raise TypeError("each dependency must be a (name, license) pair")
        pair = tuple(item)
        if len(pair) != 2:
            raise TypeError("each dependency must be a (name, license) pair")
        name, license_text = pair
        if not isinstance(name, str) or not name.strip():
            raise ValueError("dependency name must be a non-empty string")
        if license_text is not None and not isinstance(license_text, str):
            raise TypeError(f"{name.strip()}: license must be a string or None")
        entries.append((name.strip(), (license_text or "").strip()))
    return entries


def detectLicenseConflicts(
    project_license: str | None, dependency_licenses: object
) -> LicenseConflictReport:
    """Detect conflicts between ``project_license`` and every dependency license.

    ``project_license`` is a single SPDX identifier (``None`` or ``""`` means
    unknown).  ``dependency_licenses`` maps dependency names to license
    expressions, or is a sequence of ``(name, license)`` pairs; a ``None``
    license is unknown.  Wrong types raise ``TypeError`` and empty names
    raise ``ValueError``.

    The summary holds the project license and category, the number of
    ``dependencies`` and ``conflicts``, counts ``by_category`` and
    ``by_severity`` (every key always present), the ``highest_severity``
    (None when there are no conflicts) and ``ok`` (True without conflicts).
    """
    if project_license is not None and not isinstance(project_license, str):
        raise TypeError("project_license must be a string or None")
    project_text = (project_license or "").strip()
    project_category = classify_license(project_text)
    project_id = _identify(project_text)[0] if project_category != "unknown" else project_text
    project = (project_id, project_category)

    by_category = {category: 0 for category in CATEGORIES}
    conflicts: list[LicenseConflict] = []
    entries = _entries(dependency_licenses)
    for name, license_text in entries:
        category, conflict = _evaluate(name, license_text, project)
        by_category[category] += 1
        if conflict is not None:
            conflicts.append(conflict)
    conflicts.sort(key=lambda c: (-_SEVERITY_RANK[c.severity], c.dependency, c.license))

    by_severity = {severity: 0 for severity in SEVERITIES}
    for conflict in conflicts:
        by_severity[conflict.severity] += 1
    summary: dict[str, object] = {
        "project_license": project[0],
        "project_category": project_category,
        "dependencies": len(entries),
        "conflicts": len(conflicts),
        "by_category": by_category,
        "by_severity": by_severity,
        "highest_severity": conflicts[0].severity if conflicts else None,
        "ok": not conflicts,
    }
    return LicenseConflictReport(tuple(conflicts), summary)
