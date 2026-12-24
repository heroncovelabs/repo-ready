"""Policy linter for configurations resolved by :mod:`config_resolver_l23_a04`.

:func:`lint_config` inspects a :class:`ResolvedConfig` and reports
:class:`Finding` records for these rules:

- ``secret-plaintext`` (error): a secret-like key (``password``, ``token``,
  ``api_key``...) holds a literal string instead of a ``${VAR}`` reference, or
  any value looks like a credential (AWS access key id, PEM private key);
- ``production-debug`` (error): a debug flag is enabled in a production
  environment;
- ``missing-required`` (error): a key the schema marks as required is absent;
- ``unused-override`` (warning): an override key matches no key in the
  inherited layers and no schema entry, so it most likely has no effect.

Secrets are judged on the raw, pre-interpolation values so that a reference
resolved at runtime is not mistaken for a plaintext literal.  Each finding
carries the exact dotted key path, the layer that set the value (``None`` when
the key is absent) and a severity.  Findings are returned sorted by path,
rule, layer and message, so output is deterministic.

Only the standard library is used.
"""

from __future__ import annotations

import re
from collections.abc import Collection, Mapping
from dataclasses import dataclass
from typing import Any

from repo_ready.config_resolver_l23_a04 import (
    OVERRIDE_LAYER,
    FieldSpec,
    ResolvedConfig,
    flatten,
    missing_required,
)

__all__ = [
    "ERROR",
    "Finding",
    "MISSING_REQUIRED",
    "PRODUCTION_DEBUG",
    "PRODUCTION_ENVIRONMENTS",
    "SECRET_PLAINTEXT",
    "UNUSED_OVERRIDE",
    "WARNING",
    "lint_config",
]

ERROR = "error"
WARNING = "warning"

SECRET_PLAINTEXT = "secret-plaintext"
PRODUCTION_DEBUG = "production-debug"
MISSING_REQUIRED = "missing-required"
UNUSED_OVERRIDE = "unused-override"

PRODUCTION_ENVIRONMENTS = frozenset({"prod", "production"})

_SECRET_KEY = re.compile(
    r"(password|passwd|secret|token|api_?key|private_?key|credentials?)$",
    re.IGNORECASE,
)
_SECRET_VALUE = re.compile(
    r"\bAKIA[0-9A-Z]{16}\b|-----BEGIN [A-Z ]*PRIVATE KEY-----"
)
_FULL_REFERENCE = re.compile(r"\$\{[A-Za-z_][A-Za-z0-9_]*\}")
_DEBUG_KEY = re.compile(r"(^|_)debug($|_)", re.IGNORECASE)
_TRUTHY = frozenset({"1", "true", "yes", "on"})


@dataclass(frozen=True, order=True)
class Finding:
    """One policy violation at an exact dotted key path."""

    path: str
    rule: str
    layer: str | None
    severity: str
    message: str


def lint_config(
    resolved: ResolvedConfig,
    schema: Mapping[str, FieldSpec] | None = None,
    *,
    production_environments: Collection[str] = PRODUCTION_ENVIRONMENTS,
) -> list[Finding]:
    """Run every policy rule over ``resolved`` and return sorted findings.

    ``production_environments`` lists the environment names treated as
    production by the ``production-debug`` rule.
    """
    schema = schema or {}
    findings = [
        *_secret_findings(resolved),
        *_missing_required_findings(resolved, schema),
        *_unused_override_findings(resolved, schema),
    ]
    if resolved.environment in production_environments:
        findings.extend(_debug_findings(resolved))
    return sorted(findings, key=_sort_key)


def _secret_findings(resolved: ResolvedConfig) -> list[Finding]:
    findings = []
    for path, value in flatten(resolved.raw).items():
        if not isinstance(value, str) or not value:
            continue
        key = path.rsplit(".", 1)[-1]
        if _SECRET_VALUE.search(value):
            message = "value looks like a credential"
        elif _SECRET_KEY.search(key) and not _FULL_REFERENCE.fullmatch(value):
            message = "secret-like key holds a plaintext value; use a ${VAR} reference"
        else:
            continue
        findings.append(
            Finding(path, SECRET_PLAINTEXT, resolved.provenance.get(path), ERROR, message)
        )
    return findings


def _debug_findings(resolved: ResolvedConfig) -> list[Finding]:
    return [
        Finding(
            path,
            PRODUCTION_DEBUG,
            resolved.provenance.get(path),
            ERROR,
            f"debug flag enabled in production environment {resolved.environment!r}",
        )
        for path, value in flatten(resolved.values).items()
        if _DEBUG_KEY.search(path.rsplit(".", 1)[-1]) and _is_enabled(value)
    ]


def _missing_required_findings(
    resolved: ResolvedConfig, schema: Mapping[str, FieldSpec]
) -> list[Finding]:
    return [
        Finding(path, MISSING_REQUIRED, None, ERROR, "required key is missing")
        for path in missing_required(resolved.values, schema)
    ]


def _unused_override_findings(
    resolved: ResolvedConfig, schema: Mapping[str, FieldSpec]
) -> list[Finding]:
    override_keys = resolved.layer_keys.get(OVERRIDE_LAYER, frozenset())
    inherited = set().union(
        *(keys for name, keys in resolved.layer_keys.items() if name != OVERRIDE_LAYER)
    )
    return [
        Finding(
            path,
            UNUSED_OVERRIDE,
            OVERRIDE_LAYER,
            WARNING,
            "override key matches no inherited key or schema entry",
        )
        for path in override_keys
        if path not in inherited and path not in schema
    ]


def _is_enabled(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() in _TRUTHY
    return isinstance(value, int) and value != 0


def _sort_key(finding: Finding) -> tuple[str, str, str, str, str]:
    return (finding.path, finding.rule, finding.layer or "", finding.severity, finding.message)
