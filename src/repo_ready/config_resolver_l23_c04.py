"""Multi-environment configuration inheritance resolver.

``resolve_config(layers, environment, schema=None, env=None)`` merges a base
layer, an environment layer and an override layer (in that order, later layers
win) using a recursive deep merge. Nested mappings are merged key by key;
any other value replaces the earlier one.

Layers are given as a mapping of layer name to mapping, and each layer may
declare ``extends`` (a string or a list of layer names) to inherit from other
layers first. Inheritance cycles and unknown parents raise
:class:`ConfigResolutionError`.

The result records provenance: for every leaf dotted key path, the name of the
layer that last set it.

Optional ``schema`` is a mapping of dotted key path to :class:`FieldSpec`;
values are type-checked and required keys are enforced. String values may
contain ``${VAR}`` references, which are interpolated from ``env``. Unresolved
references are an error (fail closed).

Only the Python standard library is used; results are deterministic.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

__all__ = [
    "ConfigResolutionError",
    "FieldSpec",
    "ResolvedConfig",
    "ValidationIssue",
    "deep_merge",
    "interpolate",
    "resolve_config",
]

EXTENDS_KEY = "extends"
_VALID_TYPES = frozenset({"str", "int", "float", "bool", "enum", "range"})
_VAR_RE = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")


class ConfigResolutionError(ValueError):
    """Raised for malformed layers, inheritance cycles, unknown parents,
    unresolved interpolation variables and invalid schema specs."""


@dataclass(frozen=True)
class FieldSpec:
    """Typed schema entry for one dotted key path.

    ``kind`` is one of ``str``, ``int``, ``float``, ``bool``, ``enum``, ``range``.
    ``enum`` requires ``choices``; ``range`` requires numeric ``minimum`` and/or
    ``maximum`` (inclusive). ``required`` keys must be present after merging.
    """

    kind: str
    required: bool = False
    choices: tuple[Any, ...] = ()
    minimum: float | None = None
    maximum: float | None = None

    def __post_init__(self) -> None:
        if self.kind not in _VALID_TYPES:
            raise ConfigResolutionError(f"unknown field kind: {self.kind!r}")
        if self.kind == "enum" and not self.choices:
            raise ConfigResolutionError("enum field needs at least one choice")
        if self.kind == "range":
            if self.minimum is None and self.maximum is None:
                raise ConfigResolutionError("range field needs minimum or maximum")
            for bound in (self.minimum, self.maximum):
                if bound is not None and (isinstance(bound, bool) or not isinstance(bound, (int, float))):
                    raise ConfigResolutionError("range bounds must be numbers")
            if self.minimum is not None and self.maximum is not None and self.minimum > self.maximum:
                raise ConfigResolutionError("range minimum is greater than maximum")


@dataclass(frozen=True)
class ValidationIssue:
    """A schema problem: ``path`` is the dotted key path, ``layer`` the provenance."""

    path: str
    layer: str
    message: str


@dataclass(frozen=True)
class ResolvedConfig:
    """Merged values, per-leaf provenance and schema issues (sorted by path)."""

    values: dict[str, Any]
    provenance: dict[str, str]
    issues: tuple[ValidationIssue, ...] = field(default=())

    @property
    def ok(self) -> bool:
        """``True`` when no schema issues were found."""
        return not self.issues


def deep_merge(base: Mapping[str, Any], override: Mapping[str, Any]) -> dict[str, Any]:
    """Return a new dict: nested mappings merge recursively, other values are replaced."""
    merged: dict[str, Any] = {key: _copy(value) for key, value in base.items()}
    for key, value in override.items():
        existing = merged.get(key)
        if isinstance(existing, Mapping) and isinstance(value, Mapping):
            merged[key] = deep_merge(existing, value)
        else:
            merged[key] = _copy(value)
    return merged


def _copy(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {k: _copy(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_copy(v) for v in value]
    return value


def _parents(layer_name: str, layer: Mapping[str, Any]) -> list[str]:
    if EXTENDS_KEY not in layer:
        return []
    raw = layer[EXTENDS_KEY]
    if isinstance(raw, str):
        parents = [raw]
    elif isinstance(raw, (list, tuple)) and all(isinstance(p, str) for p in raw):
        parents = list(raw)
    else:
        raise ConfigResolutionError(f"layer {layer_name!r}: 'extends' must be a string or list of strings")
    if any(not p for p in parents):
        raise ConfigResolutionError(f"layer {layer_name!r}: empty parent name in 'extends'")
    return parents


def _flatten_leaves(prefix: str, value: Mapping[str, Any], out: dict[str, Any]) -> None:
    for key, item in value.items():
        path = f"{prefix}.{key}" if prefix else str(key)
        if isinstance(item, Mapping) and item:
            _flatten_leaves(path, item, out)
        else:
            out[path] = item


def _resolve_layer(
    name: str,
    layers: Mapping[str, Mapping[str, Any]],
    stack: tuple[str, ...],
    cache: dict[str, tuple[dict[str, Any], dict[str, str]]],
) -> tuple[dict[str, Any], dict[str, str]]:
    """Return ``(values, provenance)`` for layer ``name`` including its ``extends`` parents."""
    if name in stack:
        cycle = " -> ".join((*stack, name))
        raise ConfigResolutionError(f"inheritance cycle: {cycle}")
    if name in cache:
        return cache[name]
    if name not in layers:
        raise ConfigResolutionError(f"unknown layer: {name!r}")
    layer = layers[name]
    if not isinstance(layer, Mapping):
        raise ConfigResolutionError(f"layer {name!r} must be a mapping")
    result: dict[str, Any] = {}
    provenance: dict[str, str] = {}
    for parent in _parents(name, layer):
        parent_values, parent_prov = _resolve_layer(parent, layers, (*stack, name), cache)
        result = deep_merge(result, parent_values)
        provenance.update(parent_prov)
    own = {k: v for k, v in layer.items() if k != EXTENDS_KEY}
    result = deep_merge(result, own)
    own_leaves: dict[str, Any] = {}
    _flatten_leaves("", own, own_leaves)
    provenance.update(dict.fromkeys(own_leaves, name))
    cache[name] = (result, provenance)
    return result, provenance


def interpolate(value: str, env: Mapping[str, str]) -> str:
    """Replace every ``${VAR}`` in ``value`` with ``env[VAR]``.

    Raises :class:`ConfigResolutionError` if a referenced variable is missing.
    """
    missing = sorted({m.group(1) for m in _VAR_RE.finditer(value) if m.group(1) not in env})
    if missing:
        raise ConfigResolutionError(f"unresolved variable(s): {', '.join(missing)}")
    return _VAR_RE.sub(lambda m: str(env[m.group(1)]), value)


def _interpolate_tree(values: Mapping[str, Any], env: Mapping[str, str]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in values.items():
        if isinstance(value, Mapping):
            out[key] = _interpolate_tree(value, env)
        elif isinstance(value, str):
            out[key] = interpolate(value, env)
        else:
            out[key] = value
    return out


def _lookup(values: Mapping[str, Any], path: str) -> tuple[bool, Any]:
    node: Any = values
    for part in path.split("."):
        if not isinstance(node, Mapping) or part not in node:
            return False, None
        node = node[part]
    return True, node


def _type_problem(spec: FieldSpec, value: Any) -> str | None:
    kind = spec.kind
    if kind == "str":
        return None if isinstance(value, str) else f"expected str, got {type(value).__name__}"
    if kind == "bool":
        return None if isinstance(value, bool) else f"expected bool, got {type(value).__name__}"
    if kind == "int":
        if isinstance(value, bool) or not isinstance(value, int):
            return f"expected int, got {type(value).__name__}"
        return None
    if kind in ("float", "range"):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return f"expected number, got {type(value).__name__}"
        if kind == "range":
            if spec.minimum is not None and value < spec.minimum:
                return f"value {value} below minimum {spec.minimum}"
            if spec.maximum is not None and value > spec.maximum:
                return f"value {value} above maximum {spec.maximum}"
        return None
    if kind == "enum":
        if value not in spec.choices:
            return f"value {value!r} not one of {list(spec.choices)!r}"
        return None
    return None


def _validate(
    values: Mapping[str, Any],
    provenance: Mapping[str, str],
    schema: Mapping[str, FieldSpec],
) -> tuple[ValidationIssue, ...]:
    issues: list[ValidationIssue] = []
    for path in sorted(schema):
        spec = schema[path]
        if not isinstance(spec, FieldSpec):
            raise ConfigResolutionError(f"schema entry {path!r} must be a FieldSpec")
        found, value = _lookup(values, path)
        if not found:
            if spec.required:
                issues.append(ValidationIssue(path, "", "required key is missing"))
            continue
        if isinstance(value, Mapping):
            issues.append(ValidationIssue(path, provenance.get(path, ""), "expected a leaf value, got a mapping"))
            continue
        problem = _type_problem(spec, value)
        if problem:
            issues.append(ValidationIssue(path, provenance.get(path, ""), problem))
    return tuple(sorted(issues, key=lambda i: (i.path, i.message)))


def resolve_config(
    layers: Mapping[str, Mapping[str, Any]],
    environment: str,
    schema: Mapping[str, FieldSpec] | None = None,
    env: Mapping[str, str] | None = None,
) -> ResolvedConfig:
    """Resolve ``environment`` from ``layers`` with a base -> environment -> override chain.

    The chain is ``base``, then ``environment`` (if it is a layer name, else an error),
    then ``override``; the ``base`` and ``override`` layers are optional. Each
    layer's own ``extends`` parents are merged in before the layer itself.
    Raises :class:`ConfigResolutionError` for malformed input, cycles, unknown
    layers, unresolved ``${VAR}`` references and invalid schema specs.
    """
    if not isinstance(layers, Mapping):
        raise ConfigResolutionError("layers must be a mapping")
    if not isinstance(environment, str) or not environment:
        raise ConfigResolutionError("environment must be a non-empty string")
    if environment not in layers:
        raise ConfigResolutionError(f"unknown environment layer: {environment!r}")
    chain_names = ["base"] if environment != "base" and "base" in layers else []
    chain_names.append(environment)
    if "override" in layers and "override" not in chain_names:
        chain_names.append("override")

    cache: dict[str, tuple[dict[str, Any], dict[str, str]]] = {}
    merged: dict[str, Any] = {}
    all_provenance: dict[str, str] = {}
    for name in chain_names:
        values_part, prov_part = _resolve_layer(name, layers, (), cache)
        merged = deep_merge(merged, values_part)
        all_provenance.update(prov_part)

    leaves: dict[str, Any] = {}
    _flatten_leaves("", merged, leaves)
    provenance = {path: all_provenance[path] for path in sorted(leaves) if path in all_provenance}
    values = _interpolate_tree(merged, env or {})
    issues = _validate(values, provenance, schema or {})
    return ResolvedConfig(values=values, provenance=provenance, issues=issues)
