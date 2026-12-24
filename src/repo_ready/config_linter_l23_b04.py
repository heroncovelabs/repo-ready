"""Policy linter for resolved multi-environment configuration.

``lint_config(layers, parents, target, ...)`` resolves ``target`` through the same
inheritance rules as :func:`repo_ready.config_resolver_l23_b04.resolve_config`
(without interpolating, so ``${VAR}`` references are inspected as written) and
reports policy findings:

- ``secret-plaintext`` (error): a secret-like key (password, secret, token, api
  key, private key) holds a non-empty plaintext value instead of a ``${VAR}``
  reference;
- ``production-debug`` (error): a ``debug`` key is enabled in a production
  environment (``production`` or ``prod``);
- ``missing-required`` (error): a required schema key is not set by any layer;
- ``unused-override`` (warning): a key set by a layer after the first layer of
  the chain that the first layer does not define and the schema does not declare.

Findings are de-duplicated and sorted by ``(key, rule, layer, message)``.
Secret values are never copied into messages.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from .config_resolver_l23_b04 import (
    ConfigError,
    FieldSpec,
    _linearize,
    _merge,
    check_schema,
    flatten,
)

__all__ = ["LintFinding", "SEVERITIES", "lint_config"]

SEVERITIES = ("error", "warning")
PRODUCTION_NAMES = frozenset({"production", "prod"})

_SECRET_FRAGMENTS = ("accesskey", "apikey", "passwd", "password", "privatekey", "secret", "token")
_TRUTHY = frozenset({"true", "1", "yes", "on"})
_PURE_REF = re.compile(r"\$\{[A-Za-z_][A-Za-z0-9_]*\}")


@dataclass(frozen=True)
class LintFinding:
    """One policy finding.

    ``key`` is the exact dotted key path, ``layer`` the layer that last set it
    (empty when no layer sets it), ``severity`` is ``error`` or ``warning``.
    """

    rule: str
    severity: str
    key: str
    layer: str
    message: str


def lint_config(
    layers: Mapping[str, Mapping[str, Any]],
    parents: Mapping[str, Any],
    target: str,
    *,
    schema: Mapping[str, FieldSpec] | None = None,
    environment: str | None = None,
) -> tuple[LintFinding, ...]:
    """Lint the effective configuration of ``target``; return sorted findings.

    ``environment`` enables the production rule when it is ``production`` or
    ``prod`` (case-insensitive).  Malformed inputs raise :class:`ConfigError`
    through the resolver helpers.
    """
    if environment is not None and not isinstance(environment, str):
        raise ConfigError("environment must be a string or None")
    schema_map: Mapping[str, FieldSpec] = {} if schema is None else schema
    if not isinstance(schema_map, Mapping):
        raise ConfigError("schema must be a mapping")

    order = _linearize(layers, parents, target)
    values: dict[str, Any] = {}
    provenance: dict[str, str] = {}
    for name in order:
        _merge(values, layers[name], name, provenance, "")
    flat = flatten(values)

    findings: set[LintFinding] = set()
    _secret_rule(flat, provenance, findings)
    if environment is not None and environment.lower() in PRODUCTION_NAMES:
        _production_debug_rule(flat, provenance, findings)
    _missing_rule(values, schema_map, findings)
    _unused_override_rule(order, layers, flat, provenance, schema_map, findings)
    return tuple(sorted(findings, key=lambda f: (f.key, f.rule, f.layer, f.message)))


def _is_secret_key(key: str) -> bool:
    compact = re.sub(r"[^a-z0-9]", "", key.rsplit(".", 1)[-1].lower())
    return any(fragment in compact for fragment in _SECRET_FRAGMENTS)


def _secret_rule(flat: Mapping[str, Any], provenance: Mapping[str, str], findings: set[LintFinding]) -> None:
    for key, value in flat.items():
        if not _is_secret_key(key) or not isinstance(value, str):
            continue
        if value == "" or _PURE_REF.fullmatch(value):
            continue
        findings.add(
            LintFinding(
                "secret-plaintext",
                "error",
                key,
                provenance.get(key, ""),
                "secret-like key holds a plaintext value; use a ${VAR} reference",
            )
        )


def _production_debug_rule(flat: Mapping[str, Any], provenance: Mapping[str, str], findings: set[LintFinding]) -> None:
    for key, value in flat.items():
        if key.rsplit(".", 1)[-1].lower() != "debug":
            continue
        enabled = value is True or (isinstance(value, str) and value.strip().lower() in _TRUTHY)
        if enabled:
            findings.add(
                LintFinding(
                    "production-debug",
                    "error",
                    key,
                    provenance.get(key, ""),
                    "debug flag is enabled in a production environment",
                )
            )


def _missing_rule(values: Mapping[str, Any], schema: Mapping[str, FieldSpec], findings: set[LintFinding]) -> None:
    for issue in check_schema(values, schema):
        if issue.code == "missing":
            findings.add(LintFinding("missing-required", "error", issue.key, "", "required key is not set by any layer"))


def _unused_override_rule(
    order: list[str],
    layers: Mapping[str, Mapping[str, Any]],
    flat: Mapping[str, Any],
    provenance: Mapping[str, str],
    schema: Mapping[str, FieldSpec],
    findings: set[LintFinding],
) -> None:
    if len(order) < 2:
        return
    base_keys = set(flatten(layers[order[0]]))
    for key in flat:
        if provenance.get(key) in (None, order[0]):
            continue
        if key in base_keys or key in schema:
            continue
        findings.add(
            LintFinding(
                "unused-override",
                "warning",
                key,
                provenance[key],
                "override key is not defined by the base layer or the schema",
            )
        )
