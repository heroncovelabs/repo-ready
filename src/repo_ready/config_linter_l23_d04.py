"""Policy linter for configuration resolved by ``config_resolver_l23_d04``.

:func:`lint_config` inspects a :class:`ResolvedConfig` (before interpolation,
so ``${VAR}`` references count as externalized values) and reports
:class:`Finding` records for these rules:

- ``secret-plaintext`` (error): a secret-like key (password, token, api key,
  ...) holds a literal string instead of a ``${VAR}`` reference, or any value
  looks like a credential (AWS access key id, PEM private key);
- ``production-debug`` (error): a debug flag is enabled while linting a
  production environment;
- ``missing-required`` (error): a key the schema marks as required is absent;
- ``unused-override`` (warning): the final override layer sets a key that no
  ancestor layer defines and the schema does not declare, which usually means
  a typo that silently has no effect.

Each finding carries the exact dotted key path, the layer that set the value
(``None`` when the key is absent) and a severity.  Findings are returned
sorted by severity (errors first), then path, rule and layer, so output is
deterministic.  Only the standard library is used.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Literal

from repo_ready.config_resolver_l23_d04 import FieldSpec, ResolvedConfig, flatten, validate_schema

__all__ = [
    "ERROR",
    "MISSING_REQUIRED",
    "PRODUCTION_DEBUG",
    "PRODUCTION_ENVIRONMENTS",
    "SECRET_PLAINTEXT",
    "Finding",
    "Severity",
    "UNUSED_OVERRIDE",
    "WARNING",
    "lint_config",
]

ERROR: Literal["error"] = "error"
WARNING: Literal["warning"] = "warning"

Severity = Literal["error", "warning"]

SECRET_PLAINTEXT = "secret-plaintext"
PRODUCTION_DEBUG = "production-debug"
MISSING_REQUIRED = "missing-required"
UNUSED_OVERRIDE = "unused-override"

PRODUCTION_ENVIRONMENTS = frozenset({"prod", "production"})

_SEVERITY_RANK = {ERROR: 0, WARNING: 1}
_SECRET_KEY = re.compile(r"(password|passwd|secret|token|api_?key|private_?key|credential)", re.IGNORECASE)
_SECRET_VALUE = re.compile(r"AKIA[0-9A-Z]{16}|-----BEGIN [A-Z ]*PRIVATE KEY-----")
_REFERENCE_ONLY = re.compile(r"\$\{[^}]+\}\Z")
_DEBUG_KEY = re.compile(r"debug", re.IGNORECASE)
_TRUTHY_STRINGS = frozenset({"1", "true", "yes", "on"})


@dataclass(frozen=True)
class Finding:
    """One policy violation at a dotted key path."""

    path: str
    rule: str
    severity: Severity
    layer: str | None
    message: str


def lint_config(
    resolved: ResolvedConfig,
    environment: str,
    schema: Mapping[str, FieldSpec] | None = None,
) -> list[Finding]:
    """Lint ``resolved`` as deployed to ``environment``; return sorted findings."""
    schema = schema or {}
    findings: list[Finding] = []
    leaves = flatten(resolved.values)
    production = environment.lower() in PRODUCTION_ENVIRONMENTS
    for path, value in leaves.items():
        layer = resolved.provenance[path]
        if _is_plaintext_secret(path, value):
            findings.append(Finding(path, SECRET_PLAINTEXT, ERROR, layer, "secret-like value stored in plaintext"))
        if production and _is_enabled_debug_flag(path, value):
            findings.append(
                Finding(path, PRODUCTION_DEBUG, ERROR, layer, f"debug flag enabled in {environment!r} environment")
            )
    for violation in validate_schema(resolved.values, schema):
        if violation.code == "required":
            findings.append(Finding(violation.path, MISSING_REQUIRED, ERROR, None, violation.message))
    findings.extend(_unused_overrides(resolved, schema))
    return sorted(findings, key=lambda f: (_SEVERITY_RANK[f.severity], f.path, f.rule, f.layer or ""))


def _leaf_name(path: str) -> str:
    return path.rsplit(".", 1)[-1]


def _is_plaintext_secret(path: str, value: Any) -> bool:
    if not isinstance(value, str) or not value:
        return False
    if _SECRET_VALUE.search(value):
        return True
    return bool(_SECRET_KEY.search(_leaf_name(path))) and not _REFERENCE_ONLY.match(value)


def _is_enabled_debug_flag(path: str, value: Any) -> bool:
    if not _DEBUG_KEY.search(_leaf_name(path)):
        return False
    if isinstance(value, str):
        return value.strip().lower() in _TRUTHY_STRINGS
    return value is True


def _unused_overrides(resolved: ResolvedConfig, schema: Mapping[str, FieldSpec]) -> list[Finding]:
    if len(resolved.chain) < 2:
        return []
    override = resolved.target
    known = set(schema)
    for layer in resolved.chain[:-1]:
        known |= resolved.layer_paths[layer]
    return [
        Finding(path, UNUSED_OVERRIDE, WARNING, override, "override key is not defined by any ancestor layer or schema")
        for path in sorted(resolved.layer_paths[override])
        if not any(_paths_overlap(path, other) for other in known)
    ]


def _paths_overlap(path: str, other: str) -> bool:
    return path == other or path.startswith(other + ".") or other.startswith(path + ".")
