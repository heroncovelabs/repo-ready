"""Policy linter for resolved multi-environment configuration.

``lint_config(resolved, environment, schema=None, layers=None)`` checks a
:class:`~repo_ready.config_resolver_l23_c04.ResolvedConfig` against four rules:

- ``secret-plaintext`` (high): a secret-named key (password, token, secret,
  api key, ...) holds a plaintext string instead of a ``${VAR}`` reference;
- ``debug-enabled-prod`` (high): a ``debug`` key is ``True`` in a production
  environment (``prod`` or ``production``);
- ``missing-required`` (high): a schema field marked ``required`` is absent;
- ``unused-override`` (low): the ``override`` layer sets a leaf path that
  neither the ``base`` nor the environment layer sets, so it overrides nothing.

Findings carry the exact dotted key path, the layer that provided the value
(empty when the key is absent) and a severity. The result is sorted by
``(path, rule, layer, message)`` so output is deterministic. Values are never
included in findings.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from repo_ready.config_resolver_l23_c04 import FieldSpec, ResolvedConfig

__all__ = ["LintFinding", "SEVERITIES", "lint_config"]

SEVERITIES = ("high", "medium", "low")
PRODUCTION_ENVIRONMENTS = frozenset({"prod", "production"})
OVERRIDE_LAYER = "override"
BASE_LAYER = "base"

_SECRET_NAME_FRAGMENTS = ("accesskey", "apikey", "passwd", "password", "privatekey", "secret", "token")
_VAR_REF = re.compile(r"^\$\{[A-Za-z_][A-Za-z0-9_]*\}$")


@dataclass(frozen=True)
class LintFinding:
    """One policy violation at dotted ``path``; ``layer`` is the provenance layer."""

    path: str
    rule: str
    severity: str
    message: str
    layer: str = ""


def _leaves(prefix: str, value: Mapping[str, Any], out: dict[str, Any]) -> None:
    for key, item in value.items():
        path = f"{prefix}.{key}" if prefix else str(key)
        if isinstance(item, Mapping) and item:
            _leaves(path, item, out)
        else:
            out[path] = item


def _leaf_paths(layer: Mapping[str, Any] | None) -> set[str]:
    out: dict[str, Any] = {}
    if layer:
        _leaves("", {k: v for k, v in layer.items() if k != "extends"}, out)
    return set(out)


def _is_secret_name(key: str) -> bool:
    compact = re.sub(r"[^a-z0-9]", "", key.lower())
    return any(fragment in compact for fragment in _SECRET_NAME_FRAGMENTS)


def _is_plaintext_secret(value: Any) -> bool:
    return isinstance(value, str) and bool(value) and not _VAR_REF.match(value)


def lint_config(
    resolved: ResolvedConfig,
    environment: str,
    schema: Mapping[str, FieldSpec] | None = None,
    layers: Mapping[str, Mapping[str, Any]] | None = None,
) -> list[LintFinding]:
    """Lint ``resolved`` for ``environment`` and return sorted findings.

    ``schema`` supplies required keys for ``missing-required``. ``layers`` (the
    raw layer mapping given to the resolver) enables ``unused-override``; without
    it that rule is skipped. Raises :class:`ValueError` for an empty environment.
    """
    if not isinstance(environment, str) or not environment.strip():
        raise ValueError("environment must be a non-empty string")
    env_name = environment.strip().lower()

    leaves: dict[str, Any] = {}
    _leaves("", resolved.values, leaves)
    findings: list[LintFinding] = []

    for path in sorted(leaves):
        value = leaves[path]
        layer = resolved.provenance.get(path, "")
        last = path.rsplit(".", 1)[-1]
        raw = _raw_value(layers, layer, path)
        text = raw if isinstance(raw, str) else value
        if _is_secret_name(last) and _is_plaintext_secret(text):
            findings.append(
                LintFinding(path, "secret-plaintext", "high", "secret-named key holds a plaintext value", layer)
            )
        if env_name in PRODUCTION_ENVIRONMENTS and re.sub(r"[^a-z0-9]", "", last.lower()) == "debug" and value is True:
            findings.append(LintFinding(path, "debug-enabled-prod", "high", "debug flag is enabled in production", layer))

    for path in sorted(schema or {}):
        spec = schema[path]
        if spec.required and path not in leaves and not _has_mapping_path(resolved.values, path):
            findings.append(LintFinding(path, "missing-required", "high", "required key is missing", ""))

    if layers is not None and OVERRIDE_LAYER in layers:
        lower = _leaf_paths(layers.get(BASE_LAYER))
        if environment != OVERRIDE_LAYER:
            lower |= _leaf_paths(layers.get(environment))
        for path in sorted(_leaf_paths(layers[OVERRIDE_LAYER]) - lower):
            findings.append(
                LintFinding(path, "unused-override", "low", "override sets a key no lower layer defines", OVERRIDE_LAYER)
            )

    return sorted(findings, key=lambda f: (f.path, f.rule, f.layer, f.message))


def _raw_value(layers: Mapping[str, Mapping[str, Any]] | None, layer: str, path: str) -> Any:
    """Return the un-interpolated value at ``path`` in ``layer``, or ``None`` if unavailable."""
    if layers is None or layer not in layers:
        return None
    node: Any = layers[layer]
    for part in path.split("."):
        if not isinstance(node, Mapping) or part not in node:
            return None
        node = node[part]
    return node


def _has_mapping_path(values: Mapping[str, Any], path: str) -> bool:
    node: Any = values
    for part in path.split("."):
        if not isinstance(node, Mapping) or part not in node:
            return False
        node = node[part]
    return isinstance(node, Mapping)
