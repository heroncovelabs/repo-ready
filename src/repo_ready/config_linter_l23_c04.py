"""Lint a merged configuration chain against deployment policy.

``lint_config(layers, target, schema=...)`` merges the inheritance chain of
``target`` (see ``config_resolver_l23_c04``) without interpolating it, so
values are judged as written in the layers, and reports:

- ``secret-plaintext`` (error): a secret-named key (``password``, ``api_key``,
  ``token``, ...) holding a literal value instead of a ``${VAR}`` reference or
  placeholder, or any value shaped like an AWS access key id or private key;
- ``production-debug`` (error): a ``debug`` flag switched on when any layer of
  the chain is a production layer;
- ``missing-required-key`` (error): a key the schema marks required that no
  layer sets;
- ``unused-override-key`` (warning): a key a child layer sets that no earlier
  layer in the chain defines and the schema does not declare, so it overrides
  nothing (usually a typo).

Findings carry the exact dotted key path, the layer that set the key and a
severity, and are sorted by ``(path, rule, layer)``. Secret values never
appear in messages.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

from repo_ready.config_resolver_l23_c04 import FieldSpec, Layer, flatten, merge_layers

__all__ = ["LintFinding", "PRODUCTION_LAYERS", "lint_config"]

ERROR = "error"
WARNING = "warning"
PRODUCTION_LAYERS = ("prod", "production")

# Fragments of a compacted (lower-cased, alphanumeric-only) key name that mark it as secret.
_SECRET_NAME_FRAGMENTS = ("accesskey", "apikey", "credential", "passwd", "password", "privatekey", "secret", "token")
_PLACEHOLDER = re.compile(r"^(?:\$\{[A-Za-z_][A-Za-z0-9_]*\}|<[^<>]*>|changeme|(.)\1*)$", re.IGNORECASE)
_SECRET_SHAPES = (
    re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b"),
    re.compile(r"-----BEGIN (?:[A-Z0-9]+ )*PRIVATE KEY-----"),
)
_TRUTHY = frozenset({"1", "on", "true", "yes"})


@dataclass(frozen=True)
class LintFinding:
    path: str
    rule: str
    severity: str
    layer: str | None
    message: str


def lint_config(
    layers: Mapping[str, Layer],
    target: str,
    *,
    schema: Mapping[str, FieldSpec] | None = None,
    production_layers: Iterable[str] = PRODUCTION_LAYERS,
) -> list[LintFinding]:
    """Return sorted policy findings for the merged chain of ``target``."""
    schema = schema or {}
    config = merge_layers(layers, target)
    production = {name.lower() for name in production_layers}
    is_production = any(name.lower() in production for name in config.chain)

    findings: list[LintFinding] = []
    for path, value in flatten(config.values):
        layer = config.provenance[path]
        if _is_plaintext_secret(path, value):
            findings.append(LintFinding(path, "secret-plaintext", ERROR, layer, "secret-like value stored in plaintext; use a ${VAR} reference"))
        if is_production and _is_enabled_debug(path, value):
            findings.append(LintFinding(path, "production-debug", ERROR, layer, "debug flag is enabled in a production chain"))

    leaves = config.leaves()
    for path, spec in schema.items():
        if spec.required and path not in leaves:
            findings.append(LintFinding(path, "missing-required-key", ERROR, None, "required key is not set by any layer"))

    defined = {path for path, _ in flatten(layers[config.chain[0]].values)}
    for name in config.chain[1:]:
        layer_paths = {path for path, _ in flatten(layers[name].values)}
        for path in layer_paths - defined - set(schema):
            findings.append(LintFinding(path, "unused-override-key", WARNING, name, f"override key is not defined by any layer below {name!r}"))
        defined |= layer_paths

    return sorted(findings, key=lambda finding: (finding.path, finding.rule, finding.layer or ""))


def _leaf_name(path: str) -> str:
    return re.sub(r"[^a-z0-9]", "", path.rsplit(".", 1)[-1].lower())


def _is_plaintext_secret(path: str, value: Any) -> bool:
    if not isinstance(value, str) or not value:
        return False
    if any(shape.search(value) for shape in _SECRET_SHAPES):
        return True
    return any(fragment in _leaf_name(path) for fragment in _SECRET_NAME_FRAGMENTS) and not _PLACEHOLDER.match(value)


def _is_enabled_debug(path: str, value: Any) -> bool:
    if "debug" not in _leaf_name(path):
        return False
    if isinstance(value, str):
        return value.strip().lower() in _TRUTHY
    return value is True or (type(value) is int and value == 1)
