"""Lint a resolved multi-environment configuration against policy rules.

:func:`lint_config` inspects a :class:`ResolvedConfig` produced by
:func:`repo_ready.config_resolver_l23_b04.resolve_config` and reports
:class:`Finding` records for these rules:

- ``plaintext-secret`` (error): a string leaf whose key looks secret-like
  (``password``, ``secret``, ``token``, ``api_key``, ``private_key``,
  ``credential``...) holds a literal value instead of a ``${VAR}`` reference,
  or any string leaf whose value looks like an AWS access key ID or a PEM
  private key.  Secrets are judged on the raw, pre-interpolation values so
  that injected variables never count as plaintext, and the secret itself is
  never echoed in the message.
- ``production-debug`` (error): in a production environment, a leaf whose key
  names a debug flag (``debug``, ``debug_mode``, ``flask_debug``...) is
  enabled (``True`` or a string such as ``"true"``, ``"1"``, ``"on"``).
- ``missing-required-key`` (error): a schema key marked required is absent.
- ``schema-violation`` (error): a present key fails its schema type, enum or
  range check.
- ``unused-override-key`` (warning): the override sets a key that no
  inherited layer defines and the schema does not declare.

Each finding carries the exact dotted key path, the layer that set the value
(``None`` when the key is absent) and a severity.  Findings are returned
sorted by ``(path, rule, layer, message)`` so output is deterministic.
"""

from __future__ import annotations

import re
from collections.abc import Collection, Mapping
from dataclasses import dataclass

from repo_ready.config_resolver_l23_b04 import (
    OVERRIDE_LAYER,
    FieldSpec,
    ResolvedConfig,
    iter_leaves,
    validate_schema,
)

__all__ = [
    "DEFAULT_PRODUCTION_ENVIRONMENTS",
    "ERROR",
    "MISSING_REQUIRED_KEY",
    "PLAINTEXT_SECRET",
    "PRODUCTION_DEBUG",
    "SCHEMA_VIOLATION",
    "UNUSED_OVERRIDE_KEY",
    "WARNING",
    "Finding",
    "lint_config",
]

ERROR = "error"
WARNING = "warning"

PLAINTEXT_SECRET = "plaintext-secret"
PRODUCTION_DEBUG = "production-debug"
MISSING_REQUIRED_KEY = "missing-required-key"
SCHEMA_VIOLATION = "schema-violation"
UNUSED_OVERRIDE_KEY = "unused-override-key"

DEFAULT_PRODUCTION_ENVIRONMENTS = ("prod", "production")

_SECRET_KEY = re.compile(
    r"passw(or)?d|secret|token|api_?key|private_?key|credential", re.IGNORECASE
)
_SECRET_VALUES = (
    ("an AWS access key ID", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("a PEM private key", re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----")),
)
_VARIABLE_REFERENCE = re.compile(r"\$\{[A-Za-z_][A-Za-z0-9_]*\}")
_DEBUG_KEY = re.compile(r"(^|_)debug($|_)", re.IGNORECASE)
_TRUTHY_STRINGS = frozenset({"1", "true", "yes", "on"})


@dataclass(frozen=True)
class Finding:
    """One policy finding at a dotted key path."""

    path: str
    rule: str
    severity: str
    layer: str | None
    message: str


def lint_config(
    resolved: ResolvedConfig,
    schema: Mapping[str, FieldSpec] | None = None,
    *,
    production_environments: Collection[str] = DEFAULT_PRODUCTION_ENVIRONMENTS,
) -> list[Finding]:
    """Return every policy finding for ``resolved``, sorted deterministically.

    ``schema`` enables the required-key and schema rules and declares keys an
    override may legitimately introduce.  ``production_environments`` names
    the environments in which enabled debug flags are reported.
    """
    schema = schema or {}
    findings = _secret_findings(resolved)
    if resolved.environment in production_environments:
        findings += _debug_findings(resolved)
    findings += _schema_findings(resolved, schema)
    findings += _unused_override_findings(resolved, schema)
    return sorted(findings, key=lambda f: (f.path, f.rule, f.layer or "", f.message))


def _secret_findings(resolved: ResolvedConfig) -> list[Finding]:
    findings = []
    for path, value in iter_leaves(resolved.raw):
        if not isinstance(value, str) or not value:
            continue
        layer = resolved.provenance.get(path)
        key = path.rsplit(".", 1)[-1]
        if _SECRET_KEY.search(key) and not _VARIABLE_REFERENCE.search(value):
            findings.append(
                Finding(
                    path,
                    PLAINTEXT_SECRET,
                    ERROR,
                    layer,
                    "secret-like key holds a plaintext value; use a ${VAR} reference",
                )
            )
        for description, pattern in _SECRET_VALUES:
            if pattern.search(value):
                findings.append(
                    Finding(path, PLAINTEXT_SECRET, ERROR, layer, f"value looks like {description}")
                )
    return findings


def _debug_findings(resolved: ResolvedConfig) -> list[Finding]:
    findings = []
    for path, value in iter_leaves(resolved.values):
        key = path.rsplit(".", 1)[-1]
        if _DEBUG_KEY.search(key) and _is_enabled(value):
            findings.append(
                Finding(
                    path,
                    PRODUCTION_DEBUG,
                    ERROR,
                    resolved.provenance.get(path),
                    f"debug flag is enabled in production environment {resolved.environment!r}",
                )
            )
    return findings


def _schema_findings(resolved: ResolvedConfig, schema: Mapping[str, FieldSpec]) -> list[Finding]:
    findings = []
    for violation in validate_schema(resolved.values, schema):
        if violation.code == "missing":
            findings.append(
                Finding(violation.path, MISSING_REQUIRED_KEY, ERROR, None, violation.message)
            )
        else:
            findings.append(
                Finding(
                    violation.path,
                    SCHEMA_VIOLATION,
                    ERROR,
                    resolved.provenance.get(violation.path),
                    violation.message,
                )
            )
    return findings


def _unused_override_findings(
    resolved: ResolvedConfig, schema: Mapping[str, FieldSpec]
) -> list[Finding]:
    return [
        Finding(
            path,
            UNUSED_OVERRIDE_KEY,
            WARNING,
            OVERRIDE_LAYER,
            "override sets a key that no inherited layer or schema defines",
        )
        for path in resolved.override_paths
        if path not in resolved.inherited_paths and path not in schema
    ]


def _is_enabled(value: object) -> bool:
    if isinstance(value, bool):
        return value
    return isinstance(value, str) and value.strip().lower() in _TRUTHY_STRINGS
