"""Lint resolved multi-environment configuration against policy rules.

``lint_config(layers, environment, override, schema)`` resolves the
configuration with ``config_resolver_l23_c04`` (before interpolation, so
``${VAR}`` references are linted as written) and reports:

- ``secret-plaintext`` (error): a secret-named key (``password``, ``api_key``,
  ``token``, ...) holding a literal value rather than a ``${VAR}`` reference,
  or any value shaped like a well-known credential;
- ``production-debug`` (error): a debug flag switched on in a production
  environment;
- ``missing-required`` (error): a schema key marked required that no layer sets;
- ``unused-override`` (warning): an override key that neither the inheritance
  chain nor the schema defines, which usually means a typo.

Findings carry the exact dotted key path, the layer that set the value (empty
for missing keys) and a severity, and are sorted deterministically. Raw secret
values never appear in messages.
"""

from __future__ import annotations

import re
from collections.abc import Collection, Mapping
from dataclasses import dataclass
from typing import Any

from repo_ready.config_resolver_l23_c04 import (
    OVERRIDE_LAYER,
    ConfigLayer,
    FieldSpec,
    flatten,
    resolve_config,
    validate_schema,
)

__all__ = ["PRODUCTION_ENVIRONMENTS", "SEVERITY_ERROR", "SEVERITY_WARNING", "LintFinding", "lint_config"]

SEVERITY_ERROR = "error"
SEVERITY_WARNING = "warning"
_SEVERITY_RANK = {SEVERITY_ERROR: 0, SEVERITY_WARNING: 1}

PRODUCTION_ENVIRONMENTS = frozenset({"prod", "production"})

# Fragments of a compacted (lower-cased, alphanumeric-only) key name that mark it as secret.
_SECRET_NAME_FRAGMENTS = ("accesskey", "apikey", "passwd", "password", "privatekey", "secret", "token")
_SECRET_VALUE_SHAPES = (
    re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b"),
    re.compile(r"\bgh[oprsu]_[A-Za-z0-9]{36,}\b"),
    re.compile(r"\bxox[abposr]-[A-Za-z0-9-]{10,}\b"),
    re.compile(r"-----BEGIN (?:[A-Z0-9]+ )*PRIVATE KEY-----"),
)
_VARIABLE_REFERENCE = re.compile(r"^\$\{[A-Za-z_][A-Za-z0-9_]*\}$")
_DEBUG_NAME = re.compile(r"^(?:debug|.*[_-]debug|debug[_-].*)$", re.IGNORECASE)
_TRUTHY_STRINGS = frozenset({"1", "on", "true", "yes"})


@dataclass(frozen=True)
class LintFinding:
    """One policy problem at dotted ``path``; ``layer`` is empty when no layer set the key."""

    rule: str
    severity: str
    path: str
    layer: str
    message: str


def lint_config(
    layers: Mapping[str, ConfigLayer],
    environment: str,
    override: Mapping[str, Any] | None = None,
    schema: Mapping[str, FieldSpec] | None = None,
    production_environments: Collection[str] = PRODUCTION_ENVIRONMENTS,
) -> list[LintFinding]:
    """Resolve ``environment`` and return its policy findings, sorted by severity, path, rule and layer."""
    resolved = resolve_config(layers, environment, override)
    leaves = flatten(resolved.values)
    schema = schema or {}
    findings: list[LintFinding] = []

    for path, value in leaves.items():
        layer = resolved.provenance[path]
        if _is_plaintext_secret(path, value):
            findings.append(
                LintFinding("secret-plaintext", SEVERITY_ERROR, path, layer, f"{path} holds a plaintext secret; use a ${{VAR}} reference")
            )
        if environment in production_environments and _is_enabled_debug(path, value):
            findings.append(
                LintFinding("production-debug", SEVERITY_ERROR, path, layer, f"{path} enables debug in production environment {environment}")
            )

    for violation in validate_schema(resolved.values, schema):
        if violation.code == "missing-required":
            findings.append(LintFinding("missing-required", SEVERITY_ERROR, violation.path, "", violation.message))

    if override is not None:
        chain_only = resolve_config(layers, environment)
        defined = set(flatten(chain_only.values)) | set(schema)
        for path in flatten(override):
            if path not in defined:
                findings.append(
                    LintFinding(
                        "unused-override",
                        SEVERITY_WARNING,
                        path,
                        OVERRIDE_LAYER,
                        f"override key {path} is not defined by any inherited layer or the schema",
                    )
                )

    return sorted(findings, key=lambda item: (_SEVERITY_RANK[item.severity], item.path, item.rule, item.layer))


def _leaf_name(path: str) -> str:
    return path.rsplit(".", 1)[-1]


def _is_plaintext_secret(path: str, value: Any) -> bool:
    if not isinstance(value, str) or not value.strip():
        return False
    if any(shape.search(value) for shape in _SECRET_VALUE_SHAPES):
        return True
    compact = re.sub(r"[^a-z0-9]", "", _leaf_name(path).lower())
    return any(fragment in compact for fragment in _SECRET_NAME_FRAGMENTS) and not _VARIABLE_REFERENCE.match(value.strip())


def _is_enabled_debug(path: str, value: Any) -> bool:
    if not _DEBUG_NAME.match(_leaf_name(path)):
        return False
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() in _TRUTHY_STRINGS
    return isinstance(value, int) and value != 0
