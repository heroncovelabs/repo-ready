"""Lint a layered configuration against deployment policy.

``lint_config(layers, target, schema=None)`` merges the inheritance chain for
``target`` (without interpolating variables, so ``${VAR}`` references count as
indirection rather than plaintext) and reports:

- ``secret-plaintext`` (error): a secret-named key (``password``, ``api_key``,
  ``token``, ...) holding a literal string, or any string shaped like an AWS
  access key id or a private key block;
- ``production-debug`` (error): a truthy debug flag when the chain contains a
  production layer;
- ``missing-required`` (error): a schema key marked required that no layer sets;
- ``unused-override`` (warning): a leaf key in an ``override`` layer that
  neither overrides an inherited key nor is declared in the schema.

Findings carry the exact dotted key path, the layer that set the value and a
severity, and are sorted deterministically. Secret values are never echoed.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from repo_ready.config_resolver_l23_b04 import ConfigLayer, FieldSpec, get_path, merge_layers, resolve_chain

__all__ = ["SEVERITIES", "LintFinding", "lint_config"]

SEVERITIES = ("error", "warning")
DEFAULT_PRODUCTION_LAYERS = frozenset({"prod", "production"})

# Fragments of a compacted (lower-cased, alphanumeric-only) key name that mark it as secret.
_SECRET_NAME_FRAGMENTS = ("accesskey", "apikey", "passwd", "password", "privatekey", "secret", "token")
_SECRET_SHAPES = (
    re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b"),
    re.compile(r"-----BEGIN (?:[A-Z0-9]+ )*PRIVATE KEY-----"),
)
_REFERENCE = re.compile(r"\$\{[A-Za-z_][A-Za-z0-9_]*\}")
_TRUTHY_STRINGS = frozenset({"1", "on", "true", "yes"})


@dataclass(frozen=True)
class LintFinding:
    severity: str
    rule: str
    path: str
    layer: str | None
    message: str

    def sort_key(self) -> tuple[int, str, str, str]:
        return (SEVERITIES.index(self.severity), self.path, self.rule, self.layer or "")


def _leaves(data: Mapping[str, Any], prefix: str = "") -> dict[str, Any]:
    leaves: dict[str, Any] = {}
    for key, value in data.items():
        path = f"{prefix}{key}"
        if isinstance(value, Mapping):
            leaves.update(_leaves(value, f"{path}."))
        else:
            leaves[path] = value
    return leaves


def _compact(path: str) -> str:
    return re.sub(r"[^a-z0-9]", "", path.rsplit(".", 1)[-1].lower())


def _is_plaintext_secret(path: str, value: Any) -> bool:
    if not isinstance(value, str):
        return False
    if any(shape.search(value) for shape in _SECRET_SHAPES):
        return True
    name = _compact(path)
    return bool(value) and not _REFERENCE.search(value) and any(f in name for f in _SECRET_NAME_FRAGMENTS)


def _is_truthy(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    return isinstance(value, str) and value.strip().lower() in _TRUTHY_STRINGS


def lint_config(
    layers: list[ConfigLayer],
    target: str,
    schema: Mapping[str, FieldSpec] | None = None,
    production_layers: frozenset[str] = DEFAULT_PRODUCTION_LAYERS,
) -> list[LintFinding]:
    """Return sorted policy findings for the configuration resolved for ``target``."""
    schema = schema or {}
    merged = merge_layers(layers, target)
    leaves = _leaves(merged.values)
    production = any(name in production_layers for name in merged.chain)
    findings: list[LintFinding] = []

    for path, value in leaves.items():
        layer = merged.provenance[path]
        if _is_plaintext_secret(path, value):
            findings.append(LintFinding("error", "secret-plaintext", path, layer, "secret-like value stored in plaintext; use a ${VAR} reference"))
        if production and "debug" in _compact(path) and _is_truthy(value):
            findings.append(LintFinding("error", "production-debug", path, layer, "debug flag is enabled in a production environment"))

    for path, spec in schema.items():
        if not spec.required:
            continue
        try:
            get_path(merged.values, path)
        except KeyError:
            findings.append(LintFinding("error", "missing-required", path, None, "required key is not set by any layer"))

    inherited: set[str] = set()
    for layer in resolve_chain(layers, target):
        own = _leaves(layer.data)
        if layer.kind == "override":
            for path in own:
                if path not in inherited and path not in schema:
                    findings.append(LintFinding("warning", "unused-override", path, layer.name, "override key does not override any inherited or declared key"))
        inherited.update(own)

    return sorted(findings, key=LintFinding.sort_key)
