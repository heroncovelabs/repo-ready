"""Validate CI test matrices against minimum supported runtime versions.

Pure standard library.  :func:`audit_ci_matrix` takes a GitHub Actions style
``strategy.matrix`` mapping (as parsed from YAML or JSON), for example::

    {"os": ["ubuntu-20.04"], "python-version": ["3.9", "3.12"],
     "include": [{"os": "macos-latest", "node-version": 18}]}

and reports a :class:`MatrixFinding` for every value that does not belong in a
modern matrix:

- ``eol`` (error): a Python, Node or Go version below :data:`MINIMUM_VERSIONS`
  (Python 3.11, Node 20, Go 1.22).  Partial versions compare on the parts
  given, so ``2.x`` is flagged while ``3.x`` floats to a current release;
- ``retired_runner`` (error): a retired hosted runner image such as
  ``ubuntu-20.04`` or ``windows-2019`` (see :data:`RETIRED_RUNNERS`);
- ``unquoted_number`` (warning): a version given as a float, which YAML may
  have mangled (``3.10`` parses as ``3.1``) and should be quoted;
- ``unrecognized`` (warning): a runtime value that names no version.

Aliases (``latest``, ``stable``, ``lts/*``) and expressions (``${{ ... }}``)
are accepted as is.  ``exclude`` entries are not audited, since excluding an
old combination is harmless.  :func:`suggest_modern_matrix` returns a cleaned
copy of the matrix with those values dropped, replaced or quoted.
"""

from __future__ import annotations

import copy
import re
from collections.abc import Mapping
from dataclasses import asdict, dataclass

__all__ = [
    "MINIMUM_VERSIONS",
    "MODERN_VERSIONS",
    "RETIRED_RUNNERS",
    "MatrixFinding",
    "audit_ci_matrix",
    "suggest_modern_matrix",
]

#: Oldest supported release per runtime; anything older is end of life.
MINIMUM_VERSIONS: dict[str, tuple[int, ...]] = {"python": (3, 11), "node": (20,), "go": (1, 22)}

#: Versions suggested when a runtime axis has no supported version left.
MODERN_VERSIONS: dict[str, tuple[str, ...]] = {
    "python": ("3.11", "3.12", "3.13"),
    "node": ("20", "22", "24"),
    "go": ("1.22", "1.23", "1.24"),
}

#: Retired GitHub-hosted runner image to its replacement.
RETIRED_RUNNERS: dict[str, str] = {
    "ubuntu-16.04": "ubuntu-latest",
    "ubuntu-18.04": "ubuntu-latest",
    "ubuntu-20.04": "ubuntu-latest",
    "macos-10.15": "macos-latest",
    "macos-11": "macos-latest",
    "macos-12": "macos-latest",
    "macos-13": "macos-latest",
    "windows-2016": "windows-latest",
    "windows-2019": "windows-latest",
}

#: Matrix key (lowercased) to runtime.
_RUNTIME_KEYS = {
    "python": "python",
    "python-version": "python",
    "python_version": "python",
    "node": "node",
    "node-version": "node",
    "node_version": "node",
    "node_js": "node",
    "go": "go",
    "go-version": "go",
    "go_version": "go",
}
_OS_KEYS = frozenset({"os", "runs-on", "platform"})
_ALIASES = frozenset({"latest", "stable", "oldstable", "current", "node", "lts", "lts/*"})
_VERSION_RE = re.compile(r"^(?:v|go|pypy-?|cpython-?)?(\d+(?:\.\d+)*)")


@dataclass(frozen=True)
class MatrixFinding:
    """One problematic matrix value.

    ``location`` is the value's path within the matrix (``python-version[1]``
    or ``include[0].os``), ``subject`` is ``python``, ``node``, ``go`` or
    ``os``, ``status`` is one of the kinds listed in the module docstring and
    ``severity`` is ``error`` or ``warning``.
    """

    location: str
    key: str
    subject: str
    value: str
    status: str
    severity: str
    message: str
    suggestion: str

    def to_dict(self) -> dict[str, str]:
        return asdict(self)


def _normalize(value: object) -> object:
    """Return numeric versions as strings, the form YAML cannot mangle."""
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return str(value)
    return value


def _classify(runtime: str, value: object) -> str:
    """Return ``ok``, ``eol`` or ``unrecognized`` for a runtime matrix value."""
    if isinstance(value, bool) or not isinstance(value, (str, int, float)):
        return "unrecognized"
    text = str(value).strip().lower()
    if "$" in text or text in _ALIASES or text.startswith("lts/"):
        return "ok"
    match = _VERSION_RE.match(text)
    if match is None:
        return "unrecognized"
    version = tuple(int(part) for part in match.group(1).split("."))
    minimum = MINIMUM_VERSIONS[runtime]
    return "eol" if version[: len(minimum)] < minimum[: len(version)] else "ok"


def _retired_runner(value: object) -> str | None:
    """Return the replacement for a retired runner image, else ``None``."""
    return RETIRED_RUNNERS.get(value.strip().lower()) if isinstance(value, str) else None


def _value_findings(location: str, key: str, value: object) -> list[MatrixFinding]:
    name = key.lower()
    text = str(value)
    if name in _OS_KEYS:
        replacement = _retired_runner(value)
        if replacement is None:
            return []
        return [
            MatrixFinding(
                location, key, "os", text, "retired_runner", "error",
                f"runner image {text} is retired", f"use {replacement}",
            )
        ]
    runtime = _RUNTIME_KEYS.get(name)
    if runtime is None:
        return []
    findings: list[MatrixFinding] = []
    if isinstance(value, float):
        findings.append(
            MatrixFinding(
                location, key, runtime, text, "unquoted_number", "warning",
                f"{runtime} version {text} is a YAML number, so 3.10-style versions lose their trailing zero",
                f'quote it: "{text}"',
            )
        )
    status = _classify(runtime, value)
    modern = ", ".join(MODERN_VERSIONS[runtime])
    if status == "eol":
        minimum = ".".join(map(str, MINIMUM_VERSIONS[runtime]))
        findings.append(
            MatrixFinding(
                location, key, runtime, text, "eol", "error",
                f"{runtime} {text} is end of life (minimum supported is {minimum})",
                f"drop it and test {modern}",
            )
        )
    elif status == "unrecognized":
        findings.append(
            MatrixFinding(
                location, key, runtime, text, "unrecognized", "warning",
                f"{runtime} value {text!r} names no version", f"use an explicit version such as {modern}",
            )
        )
    return findings


def _as_list(values: object) -> list[object]:
    return values if isinstance(values, list) else [values]


def audit_ci_matrix(matrix: Mapping[str, object]) -> list[MatrixFinding]:
    """Return findings for every outdated or suspicious value in ``matrix``.

    Axis values and ``include`` entries are audited in matrix order; a scalar
    axis is treated as a one-item list.  Raises :class:`TypeError` when
    ``matrix`` is not a mapping.
    """
    if not isinstance(matrix, Mapping):
        raise TypeError(f"matrix must be a mapping, got {type(matrix).__name__}")
    findings: list[MatrixFinding] = []
    for key, values in matrix.items():
        if key == "exclude":
            continue
        if key == "include":
            for index, entry in enumerate(_as_list(values)):
                if isinstance(entry, Mapping):
                    for name, value in entry.items():
                        findings.extend(_value_findings(f"include[{index}].{name}", name, value))
        elif isinstance(values, list):
            for index, value in enumerate(values):
                findings.extend(_value_findings(f"{key}[{index}]", key, value))
        else:
            findings.extend(_value_findings(key, key, values))
    return findings


def _dedupe(values: list[object]) -> list[object]:
    unique: list[object] = []
    for value in values:
        if value not in unique:
            unique.append(value)
    return unique


def _modern_axis(key: str, values: object) -> object:
    name = key.lower()
    runtime = _RUNTIME_KEYS.get(name)
    if runtime is not None:
        kept = [_normalize(value) for value in _as_list(values) if _classify(runtime, value) != "eol"]
        return _dedupe(kept) or list(MODERN_VERSIONS[runtime])
    if name in _OS_KEYS:
        return _dedupe([_retired_runner(value) or value for value in _as_list(values)])
    return copy.deepcopy(values)


def _modern_include(entry: Mapping[str, object]) -> dict[str, object] | None:
    """Return ``entry`` modernized, or ``None`` if it pins an EOL runtime."""
    cleaned: dict[str, object] = {}
    for name, value in entry.items():
        runtime = _RUNTIME_KEYS.get(name.lower())
        if runtime is not None:
            if _classify(runtime, value) == "eol":
                return None
            cleaned[name] = _normalize(value)
        elif name.lower() in _OS_KEYS:
            cleaned[name] = _retired_runner(value) or value
        else:
            cleaned[name] = copy.deepcopy(value)
    return cleaned


def suggest_modern_matrix(matrix: Mapping[str, object]) -> dict[str, object]:
    """Return a copy of ``matrix`` with every flagged value cleaned up.

    EOL runtime versions are dropped (an axis left empty gets
    :data:`MODERN_VERSIONS`), retired runners are replaced and deduplicated,
    numeric versions become strings, ``include`` entries pinning an EOL
    runtime are dropped, and ``exclude`` entries that no longer match any
    axis value are dropped.  Other keys and values are copied unchanged.
    """
    if not isinstance(matrix, Mapping):
        raise TypeError(f"matrix must be a mapping, got {type(matrix).__name__}")
    axes = {
        key: _modern_axis(key, values)
        for key, values in matrix.items()
        if key not in ("include", "exclude")
    }
    suggested: dict[str, object] = {}
    for key, values in matrix.items():
        if key == "include":
            entries = [_modern_include(e) if isinstance(e, Mapping) else e for e in _as_list(values)]
            suggested[key] = [entry for entry in entries if entry is not None]
        elif key == "exclude":
            suggested[key] = [
                copy.deepcopy(entry)
                for entry in _as_list(values)
                if not isinstance(entry, Mapping)
                or all(
                    not isinstance(axes.get(name), list) or _normalize(value) in axes[name]
                    for name, value in entry.items()
                )
            ]
        else:
            suggested[key] = axes[key]
    return suggested
