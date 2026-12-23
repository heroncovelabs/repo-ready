"""Policy linter for configurations resolved by :mod:`config_resolver_l23_a04`.

:func:`lint` inspects a :class:`~repo_ready.config_resolver_l23_a04.Resolution`
and reports :class:`Finding` records for these rules:

- ``plaintext-secret`` (error): a secret-like key (password, token, API key,
  ...) holds a literal string instead of a single ``${VAR}`` reference, or any
  value looks like a well-known credential format;
- ``production-debug`` (error): a debug flag is enabled while resolving a
  production environment;
- ``missing-required-key`` (error): a key the schema marks as required is
  absent;
- ``schema-violation`` (error): a present key fails its schema type, enum or
  range check;
- ``unused-override`` (warning): a layer above the root sets a key that no
  earlier layer defines and the schema does not declare, so it overrides
  nothing.

Every finding carries the exact dotted key path, the layer that set the value
(``None`` when the key is missing) and a severity.  Findings are returned
sorted by severity (errors first), path, rule and layer, so output is
deterministic.

Only the standard library is used.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from repo_ready.config_resolver_l23_a04 import FieldSpec, Resolution, flatten, validate

__all__ = [
    "ERROR",
    "Finding",
    "MISSING_REQUIRED_KEY",
    "PLAINTEXT_SECRET",
    "PRODUCTION_DEBUG",
    "SCHEMA_VIOLATION",
    "UNUSED_OVERRIDE",
    "WARNING",
    "is_production",
    "lint",
]

ERROR = "error"
WARNING = "warning"

PLAINTEXT_SECRET = "plaintext-secret"
PRODUCTION_DEBUG = "production-debug"
MISSING_REQUIRED_KEY = "missing-required-key"
SCHEMA_VIOLATION = "schema-violation"
UNUSED_OVERRIDE = "unused-override"

_SEVERITY_RANK = {ERROR: 0, WARNING: 1}
_PRODUCTION_NAMES = frozenset({"prod", "production"})
_SECRET_KEY = re.compile(
    r"(password|passwd|secret|token|api[_-]?key|private[_-]?key|credential)",
    re.IGNORECASE,
)
_SECRET_VALUE = re.compile(
    r"AKIA[0-9A-Z]{16}|-----BEGIN [A-Z ]*PRIVATE KEY-----|gh[pousr]_[A-Za-z0-9]{36}"
)
_SINGLE_REFERENCE = re.compile(r"\$\{[A-Za-z_][A-Za-z0-9_]*\}")
_DEBUG_KEY = re.compile(r"(debug|debug_mode|debug_enabled|.+_debug)", re.IGNORECASE)
_TRUTHY_STRINGS = frozenset({"1", "true", "yes", "on"})


@dataclass(frozen=True)
class Finding:
    """One policy finding for a dotted key path."""

    rule: str
    severity: str
    path: str
    layer: str | None
    message: str


def is_production(chain: tuple[str, ...]) -> bool:
    """Return whether any layer name in ``chain`` names a production environment."""
    return any(
        token in _PRODUCTION_NAMES
        for name in chain
        for token in re.split(r"[^a-z0-9]+", name.lower())
    )


def lint(
    resolution: Resolution,
    schema: Mapping[str, FieldSpec] | None = None,
    *,
    production: bool | None = None,
) -> list[Finding]:
    """Run every policy rule over ``resolution`` and return sorted findings.

    ``production`` defaults to :func:`is_production` applied to the chain.
    """
    schema = schema or {}
    if production is None:
        production = is_production(resolution.chain)
    provenance = resolution.provenance

    findings: list[Finding] = []
    for path, value in flatten(resolution.raw).items():
        if _is_plaintext_secret(path, value):
            findings.append(
                Finding(PLAINTEXT_SECRET, ERROR, path, provenance.get(path),
                        "secret-like value is stored in plaintext; use a ${VAR} reference")
            )
    if production:
        for path, value in flatten(resolution.config).items():
            if _DEBUG_KEY.fullmatch(path.rsplit(".", 1)[-1]) and _is_enabled(value):
                findings.append(
                    Finding(PRODUCTION_DEBUG, ERROR, path, provenance.get(path),
                            "debug flag is enabled in a production environment")
                )
    for violation in validate(resolution.config, schema):
        if violation.kind == "required":
            findings.append(
                Finding(MISSING_REQUIRED_KEY, ERROR, violation.path, None, violation.message)
            )
        else:
            findings.append(
                Finding(SCHEMA_VIOLATION, ERROR, violation.path,
                        provenance.get(violation.path), violation.message)
            )
    findings.extend(_unused_overrides(resolution, schema))
    return sorted(findings, key=_sort_key)


def _is_plaintext_secret(path: str, value: Any) -> bool:
    if not isinstance(value, str) or not value:
        return False
    if _SECRET_VALUE.search(value):
        return True
    key = path.rsplit(".", 1)[-1]
    return bool(_SECRET_KEY.search(key)) and not _SINGLE_REFERENCE.fullmatch(value)


def _is_enabled(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, int):
        return value != 0
    return isinstance(value, str) and value.strip().lower() in _TRUTHY_STRINGS


def _unused_overrides(resolution: Resolution, schema: Mapping[str, FieldSpec]) -> list[Finding]:
    findings: list[Finding] = []
    defined: set[str] = set(resolution.layer_paths[resolution.chain[0]])
    for layer in resolution.chain[1:]:
        paths = resolution.layer_paths[layer]
        for path in sorted(paths - defined):
            if path not in schema:
                findings.append(
                    Finding(UNUSED_OVERRIDE, WARNING, path, layer,
                            "key overrides nothing in earlier layers and is not in the schema")
                )
        defined |= paths
    return findings


def _sort_key(finding: Finding) -> tuple[int, str, str, str, str]:
    return (
        _SEVERITY_RANK[finding.severity],
        finding.path,
        finding.rule,
        finding.layer or "",
        finding.message,
    )
