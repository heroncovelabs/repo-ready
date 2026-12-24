"""Lint a resolved layered configuration against deployment policy.

:func:`lint_config` inspects a :class:`ResolvedConfig` produced by
:func:`repo_ready.config_resolver_l23_c04.resolve_config` and reports
:class:`Finding` records for these rules:

- ``secret-plaintext`` (error): a string leaf holds a secret-like value in
  plaintext, either because its key names a secret (``password``, ``token``,
  ``api_key`` ...) and its value is more than ``${VAR}`` references, or
  because the value itself looks like a credential (cloud access key id or
  PEM private key);
- ``production-debug`` (error): the environment is production and a debug
  flag (a key such as ``debug`` or ``debug_sql``) is enabled;
- ``missing-required`` (error): a key the schema marks required is absent;
- ``unused-override`` (warning): an override layer sets a key that no base
  or environment layer defines and the schema does not declare, so it
  overrides nothing.

Each finding carries the exact dotted key path, the name of the layer that
set the value (``None`` for missing keys) and a severity.  Findings are
sorted by path, rule, layer and message so output is deterministic.  Messages
never repeat the offending value.

Only the standard library is used.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Literal

from repo_ready.config_resolver_l23_c04 import (
    OVERRIDE,
    REFERENCE_PATTERN,
    FieldSpec,
    ResolvedConfig,
    flatten,
    validate_schema,
)

__all__ = [
    "ERROR",
    "Finding",
    "MISSING_REQUIRED",
    "PRODUCTION_DEBUG",
    "SECRET_PLAINTEXT",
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

_PRODUCTION_NAMES = frozenset({"prod", "production"})
_TRUTHY_STRINGS = frozenset({"1", "true", "yes", "on"})
_SECRET_KEY = re.compile(
    r"password|passwd|secret|token|api[_-]?key|private[_-]?key|access[_-]?key|credential"
)
_SECRET_VALUE = re.compile(
    r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b|-----BEGIN [A-Z ]*PRIVATE KEY-----"
)
_DEBUG_KEY = re.compile(r"(?:^|_)debug(?:_|$)")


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
    *,
    environment: str,
    schema: Mapping[str, FieldSpec] | None = None,
) -> list[Finding]:
    """Apply every policy rule to ``resolved`` and return sorted findings.

    ``environment`` names the deployment target; ``prod`` and ``production``
    (case-insensitive) enable the production-only rules.  ``schema`` supplies
    required keys and declares keys an override may introduce.
    """
    schema = schema or {}
    leaves = flatten(resolved.values)
    findings: list[Finding] = []
    findings.extend(_secret_findings(leaves, resolved.provenance))
    if environment.strip().lower() in _PRODUCTION_NAMES:
        findings.extend(_debug_findings(leaves, resolved.provenance))
    findings.extend(_missing_required_findings(resolved.values, schema))
    findings.extend(_unused_override_findings(resolved, schema))
    return sorted(
        findings,
        key=lambda finding: (finding.path, finding.rule, finding.layer or "", finding.message),
    )


def _secret_findings(leaves: Mapping[str, Any], provenance: Mapping[str, str]) -> list[Finding]:
    findings = []
    for path, value in leaves.items():
        if not isinstance(value, str):
            continue
        key = path.rsplit(".", 1)[-1].lower()
        if _SECRET_VALUE.search(value):
            message = "value looks like a plaintext credential"
        elif _SECRET_KEY.search(key) and REFERENCE_PATTERN.sub("", value).strip():
            message = "secret-like key holds a plaintext value; use a ${VAR} reference"
        else:
            continue
        findings.append(Finding(path, SECRET_PLAINTEXT, ERROR, provenance[path], message))
    return findings


def _debug_findings(leaves: Mapping[str, Any], provenance: Mapping[str, str]) -> list[Finding]:
    return [
        Finding(
            path,
            PRODUCTION_DEBUG,
            ERROR,
            provenance[path],
            "debug flag is enabled in production",
        )
        for path, value in leaves.items()
        if _DEBUG_KEY.search(path.rsplit(".", 1)[-1].lower()) and _is_enabled(value)
    ]


def _missing_required_findings(
    values: Mapping[str, Any],
    schema: Mapping[str, FieldSpec],
) -> list[Finding]:
    return [
        Finding(violation.path, MISSING_REQUIRED, ERROR, None, violation.message)
        for violation in validate_schema(values, schema)
        if violation.code == "required"
    ]


def _unused_override_findings(
    resolved: ResolvedConfig,
    schema: Mapping[str, FieldSpec],
) -> list[Finding]:
    known: set[str] = set(schema)
    for layer in resolved.chain:
        if layer.kind != OVERRIDE:
            known.update(_node_paths(layer.values, ""))
    findings = []
    for layer in resolved.chain:
        if layer.kind != OVERRIDE:
            continue
        for path in flatten(layer.values):
            if path not in known:
                findings.append(
                    Finding(
                        path,
                        UNUSED_OVERRIDE,
                        WARNING,
                        layer.name,
                        "override key is not defined by any base or environment layer",
                    )
                )
    return findings


def _node_paths(values: Mapping[str, Any], prefix: str) -> set[str]:
    paths = set()
    for key, value in values.items():
        path = f"{prefix}.{key}" if prefix else key
        paths.add(path)
        if isinstance(value, Mapping):
            paths.update(_node_paths(value, path))
    return paths


def _is_enabled(value: Any) -> bool:
    if isinstance(value, str):
        return value.strip().lower() in _TRUTHY_STRINGS
    return value is True
