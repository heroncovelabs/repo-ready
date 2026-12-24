"""Resolve multi-environment configuration through layered inheritance.

A configuration is described by named :class:`Layer` objects.  Each layer may
``extends`` another layer, forming a chain such as ``base -> production ->
production-override``.  :func:`resolve_config` walks the chain from the target
layer to its root, rejects inheritance cycles with
:class:`InheritanceCycleError`, then deep-merges the layers from the root to
the target:

- two mappings at the same path are merged key by key;
- any other value (scalars, lists, an empty mapping) is a *leaf* and replaces
  whatever the lower layer held at that path, including a whole subtree.

Every leaf of the merged result carries provenance: the name of the layer that
set it, keyed by its exact dotted path (``"db.pool.size"``).  Keys must be
non-empty strings without ``"."`` so dotted paths are unambiguous.

After merging, ``${VAR}`` references inside string leaves are interpolated
from a variables mapping.  Interpolation fails closed: any reference that
cannot be resolved raises :class:`UnresolvedVariableError` naming every
offending path and variable.  ``$${`` escapes a literal ``${``.

:func:`validate_schema` checks a configuration against a typed schema of
:class:`FieldSpec` entries (``str``, ``int``, ``float``, ``bool``, ``enum``,
numeric ranges and ``required``) and returns sorted :class:`SchemaIssue`
records.

Only the standard library is used.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any

__all__ = [
    "ConfigResolveError",
    "FieldSpec",
    "InheritanceCycleError",
    "Layer",
    "ResolvedConfig",
    "SchemaIssue",
    "UnknownLayerError",
    "UnresolvedVariableError",
    "flatten",
    "get_path",
    "interpolate",
    "merge_layers",
    "resolve_chain",
    "resolve_config",
    "resolve_environment",
    "validate_schema",
]

FIELD_TYPES = ("str", "int", "float", "bool", "enum")

_VAR_PATTERN = re.compile(r"\$\$\{|\$\{([^}]*)\}")
_VAR_NAME = re.compile(r"^[A-Za-z_][A-Za-z0-9_.]*$")


class ConfigResolveError(ValueError):
    """Base error for configuration resolution failures."""


class UnknownLayerError(ConfigResolveError):
    """A layer name (target or ``extends`` reference) is not defined."""

    def __init__(self, name: str, referenced_by: str | None = None) -> None:
        self.name = name
        self.referenced_by = referenced_by
        if referenced_by is None:
            message = f"unknown layer {name!r}"
        else:
            message = f"layer {referenced_by!r} extends unknown layer {name!r}"
        super().__init__(message)


class InheritanceCycleError(ConfigResolveError):
    """The ``extends`` references form a cycle.

    ``cycle`` lists the layer names along the cycle, starting and ending with
    the same name, e.g. ``("a", "b", "a")``.
    """

    def __init__(self, cycle: tuple[str, ...]) -> None:
        self.cycle = cycle
        super().__init__("inheritance cycle: " + " -> ".join(cycle))


class UnresolvedVariableError(ConfigResolveError):
    """One or more ``${VAR}`` references could not be resolved.

    ``unresolved`` is a sorted tuple of ``(dotted_path, variable)`` pairs.
    """

    def __init__(self, unresolved: Iterable[tuple[str, str]]) -> None:
        self.unresolved = tuple(sorted(set(unresolved)))
        details = ", ".join(f"{path}: ${{{var}}}" for path, var in self.unresolved)
        super().__init__(f"unresolved variables: {details}")


@dataclass(frozen=True)
class Layer:
    """One named configuration layer, optionally extending a parent layer."""

    name: str
    values: Mapping[str, Any] = field(default_factory=dict)
    extends: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name:
            raise ValueError("layer name must be a non-empty string")
        if not isinstance(self.values, Mapping):
            raise TypeError(f"layer {self.name!r} values must be a mapping")
        if self.extends is not None and (not isinstance(self.extends, str) or not self.extends):
            raise ValueError(f"layer {self.name!r} extends must be a non-empty string or None")
        _check_keys(self.values, (), self.name)


@dataclass(frozen=True)
class ResolvedConfig:
    """The result of resolving a layer chain.

    ``chain`` lists layer names root first.  ``raw`` is the merged mapping
    before interpolation and ``values`` after it.  ``provenance`` maps every
    leaf's dotted path to the layer that set it.
    """

    target: str
    chain: tuple[str, ...]
    layers: tuple[Layer, ...]
    raw: Mapping[str, Any]
    values: Mapping[str, Any]
    provenance: Mapping[str, str]

    def get(self, path: str, default: Any = None) -> Any:
        return get_path(self.values, path, default)

    def layer_of(self, path: str) -> str | None:
        return self.provenance.get(path)


@dataclass(frozen=True)
class FieldSpec:
    """Typed schema entry for one dotted path."""

    type: str
    required: bool = False
    choices: tuple[Any, ...] | None = None
    minimum: float | None = None
    maximum: float | None = None

    def __post_init__(self) -> None:
        if self.type not in FIELD_TYPES:
            raise ValueError(f"unknown field type {self.type!r}; expected one of {FIELD_TYPES}")
        if self.type == "enum":
            if not self.choices:
                raise ValueError("enum field requires non-empty choices")
            object.__setattr__(self, "choices", tuple(self.choices))
        elif self.choices is not None:
            raise ValueError("choices are only valid for enum fields")
        if (self.minimum is not None or self.maximum is not None) and self.type not in ("int", "float"):
            raise ValueError("minimum/maximum are only valid for int and float fields")
        if self.minimum is not None and self.maximum is not None and self.minimum > self.maximum:
            raise ValueError("minimum must not exceed maximum")


@dataclass(frozen=True, order=True)
class SchemaIssue:
    """One schema violation at a dotted path."""

    path: str
    code: str
    message: str


# ---------------------------------------------------------------------------
# helpers


def _check_keys(values: Mapping[str, Any], prefix: tuple[str, ...], layer: str) -> None:
    for key, value in values.items():
        if not isinstance(key, str) or not key or "." in key:
            where = ".".join(prefix) or "<root>"
            raise ValueError(f"layer {layer!r}: invalid key {key!r} under {where}")
        if isinstance(value, Mapping):
            _check_keys(value, prefix + (key,), layer)


def _is_branch(value: Any) -> bool:
    return isinstance(value, Mapping) and len(value) > 0


def flatten(values: Mapping[str, Any], prefix: str = "") -> dict[str, Any]:
    """Return ``{dotted_path: leaf}`` for every leaf in ``values``."""
    out: dict[str, Any] = {}
    for key in sorted(values):
        value = values[key]
        path = f"{prefix}.{key}" if prefix else key
        if _is_branch(value):
            out.update(flatten(value, path))
        else:
            out[path] = value
    return out


_MISSING = object()


def get_path(values: Mapping[str, Any], path: str, default: Any = None) -> Any:
    """Look up a dotted ``path`` in nested ``values``."""
    current: Any = values
    for part in path.split("."):
        if not isinstance(current, Mapping) or part not in current:
            return default
        current = current[part]
    return current


def _copy(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {k: _copy(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_copy(v) for v in value]
    return value


def _merge_into(
    target: dict[str, Any],
    source: Mapping[str, Any],
    layer: str,
    provenance: dict[str, str],
    prefix: str,
) -> None:
    for key, value in source.items():
        path = f"{prefix}.{key}" if prefix else key
        existing = target.get(key, _MISSING)
        if _is_branch(value) and isinstance(existing, dict) and existing:
            _merge_into(existing, value, layer, provenance, path)
            continue
        # Replacement: drop provenance of whatever lived at or below this path.
        stale = [p for p in provenance if p == path or p.startswith(path + ".")]
        for p in stale:
            del provenance[p]
        if _is_branch(value):
            target[key] = {}
            _merge_into(target[key], value, layer, provenance, path)
        else:
            target[key] = _copy(value)
            provenance[path] = layer


def merge_layers(layers: Iterable[Layer]) -> tuple[dict[str, Any], dict[str, str]]:
    """Deep-merge ``layers`` in order; return ``(merged, provenance)``."""
    merged: dict[str, Any] = {}
    provenance: dict[str, str] = {}
    for layer in layers:
        _merge_into(merged, layer.values, layer.name, provenance, "")
    return merged, dict(sorted(provenance.items()))


def _index(layers: Mapping[str, Layer] | Iterable[Layer]) -> dict[str, Layer]:
    if isinstance(layers, Mapping):
        index: dict[str, Layer] = {}
        for name, layer in layers.items():
            if layer.name != name:
                raise ValueError(f"layer registered as {name!r} is named {layer.name!r}")
            index[name] = layer
        return index
    index = {}
    for layer in layers:
        if layer.name in index:
            raise ValueError(f"duplicate layer name {layer.name!r}")
        index[layer.name] = layer
    return index


def resolve_chain(layers: Mapping[str, Layer] | Iterable[Layer], target: str) -> tuple[Layer, ...]:
    """Return the inheritance chain for ``target``, root first.

    Raises :class:`UnknownLayerError` for an undefined name and
    :class:`InheritanceCycleError` when ``extends`` references loop.
    """
    index = _index(layers)
    if target not in index:
        raise UnknownLayerError(target)
    seen: list[str] = []
    name: str | None = target
    referenced_by: str | None = None
    while name is not None:
        if name in seen:
            start = seen.index(name)
            raise InheritanceCycleError(tuple(seen[start:]) + (name,))
        if name not in index:
            raise UnknownLayerError(name, referenced_by)
        seen.append(name)
        referenced_by = name
        name = index[name].extends
    return tuple(index[n] for n in reversed(seen))


def _interpolate_str(text: str, path: str, variables: Mapping[str, Any], missing: list[tuple[str, str]]) -> str:
    def replace(match: re.Match[str]) -> str:
        if match.group(0) == "$${":
            return "${"
        name = match.group(1).strip()
        if not _VAR_NAME.match(name) or name not in variables or variables[name] is None:
            missing.append((path, name))
            return match.group(0)
        value = variables[name]
        if isinstance(value, bool):
            return "true" if value else "false"
        return str(value)

    return _VAR_PATTERN.sub(replace, text)


def _interpolate_value(value: Any, path: str, variables: Mapping[str, Any], missing: list[tuple[str, str]]) -> Any:
    if isinstance(value, str):
        return _interpolate_str(value, path, variables, missing)
    if isinstance(value, Mapping):
        return {
            k: _interpolate_value(v, f"{path}.{k}" if path else k, variables, missing)
            for k, v in value.items()
        }
    if isinstance(value, list):
        return [_interpolate_value(v, f"{path}[{i}]", variables, missing) for i, v in enumerate(value)]
    return value


def interpolate(values: Mapping[str, Any], variables: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Return a copy of ``values`` with ``${VAR}`` references substituted.

    Fails closed: raises :class:`UnresolvedVariableError` listing every
    reference whose variable is undefined, ``None`` or malformed.
    """
    missing: list[tuple[str, str]] = []
    result = _interpolate_value(values, "", dict(variables or {}), missing)
    if missing:
        raise UnresolvedVariableError(missing)
    return result


def resolve_config(
    layers: Mapping[str, Layer] | Iterable[Layer],
    target: str,
    *,
    variables: Mapping[str, Any] | None = None,
    interpolate_values: bool = True,
) -> ResolvedConfig:
    """Resolve ``target`` through its ``extends`` chain."""
    chain = resolve_chain(layers, target)
    merged, provenance = merge_layers(chain)
    values = interpolate(merged, variables) if interpolate_values else _copy(merged)
    return ResolvedConfig(
        target=target,
        chain=tuple(layer.name for layer in chain),
        layers=chain,
        raw=merged,
        values=values,
        provenance=provenance,
    )


def resolve_environment(
    base: Mapping[str, Any],
    environment: Mapping[str, Any],
    override: Mapping[str, Any] | None = None,
    *,
    environment_name: str = "environment",
    variables: Mapping[str, Any] | None = None,
) -> ResolvedConfig:
    """Resolve the standard ``base -> environment -> override`` chain."""
    layers = [Layer("base", base), Layer(environment_name, environment, extends="base")]
    target = environment_name
    if override is not None:
        layers.append(Layer("override", override, extends=environment_name))
        target = "override"
    return resolve_config(layers, target, variables=variables)


# ---------------------------------------------------------------------------
# schema validation


def _type_issue(path: str, spec: FieldSpec, value: Any) -> SchemaIssue | None:
    kind = spec.type
    if kind == "str":
        ok = isinstance(value, str)
    elif kind == "bool":
        ok = isinstance(value, bool)
    elif kind == "int":
        ok = isinstance(value, int) and not isinstance(value, bool)
    elif kind == "float":
        ok = isinstance(value, (int, float)) and not isinstance(value, bool)
    else:  # enum
        assert spec.choices is not None
        if not any(type(value) is type(c) and value == c for c in spec.choices):
            return SchemaIssue(path, "enum", f"{value!r} is not one of {list(spec.choices)!r}")
        return None
    if not ok:
        return SchemaIssue(path, "type", f"expected {kind}, got {type(value).__name__}")
    if spec.minimum is not None and value < spec.minimum:
        return SchemaIssue(path, "range", f"{value!r} is below minimum {spec.minimum!r}")
    if spec.maximum is not None and value > spec.maximum:
        return SchemaIssue(path, "range", f"{value!r} is above maximum {spec.maximum!r}")
    return None


def validate_schema(values: Mapping[str, Any], schema: Mapping[str, FieldSpec]) -> list[SchemaIssue]:
    """Validate ``values`` against ``schema`` (dotted path -> :class:`FieldSpec`).

    Returns issues sorted by path then code.  Codes: ``required``, ``type``,
    ``enum`` and ``range``.
    """
    issues: list[SchemaIssue] = []
    for path in sorted(schema):
        spec = schema[path]
        value = get_path(values, path, _MISSING)
        if value is _MISSING:
            if spec.required:
                issues.append(SchemaIssue(path, "required", "required key is missing"))
            continue
        issue = _type_issue(path, spec, value)
        if issue is not None:
            issues.append(issue)
    return sorted(issues)
