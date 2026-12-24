"""Multi-environment configuration inheritance with provenance and schema checks.

``resolve(layers, environment, env_vars, schema)`` builds the effective
configuration for one environment:

- every :class:`ConfigLayer` names an optional ``parent``; the chain from the
  requested environment up to its root is merged root first, so later layers
  override earlier ones (base -> environment -> override);
- dictionaries are deep-merged, any other value (scalars, lists) is replaced;
- inheritance cycles, unknown or duplicate layers and malformed keys raise;
- ``provenance`` maps every leaf's dotted key path to the layer that last set it;
- string values may reference ``${VAR}``; an unknown or malformed reference
  fails closed with an exception, never leaving the placeholder in place;
- an optional schema (``FieldSpec`` per dotted path) is checked after
  interpolation and raises :class:`SchemaValidationError` on any issue.

Inputs are never mutated. Only the Python standard library is used.
"""

from __future__ import annotations

import copy
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

__all__ = [
    "SCHEMA_TYPES",
    "ConfigError",
    "ConfigLayer",
    "FieldSpec",
    "InheritanceCycleError",
    "InterpolationError",
    "LayerError",
    "ResolvedConfig",
    "SchemaError",
    "SchemaIssue",
    "SchemaValidationError",
    "UnresolvedVariableError",
    "resolve",
    "validate_values",
]

SCHEMA_TYPES = frozenset({"str", "int", "float", "bool", "enum"})

_IDENTIFIER = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_VARIABLE = re.compile(r"\$\{([^{}]*)\}")


class ConfigError(ValueError):
    """Base class for every configuration resolution error."""


class LayerError(ConfigError):
    """A layer is malformed, duplicated, or refers to an unknown layer."""


class InheritanceCycleError(ConfigError):
    """The parent chain of a layer loops back on itself."""


class InterpolationError(ConfigError):
    """A ``${VAR}`` reference is malformed."""


class UnresolvedVariableError(InterpolationError):
    """A ``${VAR}`` reference has no value in ``env_vars``; ``path`` and ``names`` say where."""

    def __init__(self, path: str, names: tuple[str, ...]) -> None:
        self.path = path
        self.names = names
        super().__init__(f"unresolved variable(s) {', '.join(names)} at {path!r}")


class SchemaError(ConfigError):
    """A schema definition itself is invalid."""


@dataclass(frozen=True)
class SchemaIssue:
    """One schema violation. ``code`` is ``missing``, ``type``, ``choice`` or ``range``."""

    path: str
    code: str
    message: str


class SchemaValidationError(ConfigError):
    """Raised by :func:`resolve` when the resolved values violate the schema."""

    def __init__(self, issues: tuple[SchemaIssue, ...]) -> None:
        self.issues = issues
        super().__init__("; ".join(f"{issue.path}: {issue.message}" for issue in issues))


@dataclass(frozen=True)
class ConfigLayer:
    """A named configuration layer; ``parent`` is the name of the layer it extends."""

    name: str
    values: Mapping[str, Any]
    parent: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name:
            raise LayerError("layer name must be a non-empty string")
        if not isinstance(self.values, Mapping):
            raise LayerError(f"layer {self.name!r} values must be a mapping")
        if self.parent is not None and (not isinstance(self.parent, str) or not self.parent):
            raise LayerError(f"layer {self.name!r} parent must be a non-empty string or None")
        if self.parent == self.name:
            raise InheritanceCycleError(f"layer {self.name!r} extends itself")


@dataclass(frozen=True)
class FieldSpec:
    """Type rule for one dotted key path.

    ``type`` is one of ``str``, ``int``, ``float``, ``bool`` or ``enum``. ``enum``
    requires non-empty ``choices``. ``minimum``/``maximum`` (inclusive, the range
    rule) apply to ``int`` and ``float`` only. ``required`` keys must be present.
    """

    type: str
    required: bool = False
    choices: tuple[str, ...] = ()
    minimum: float | None = None
    maximum: float | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "choices", tuple(self.choices))
        if self.type not in SCHEMA_TYPES:
            raise SchemaError(f"unknown field type {self.type!r}")
        if self.type == "enum":
            if not self.choices or any(not isinstance(c, str) or not c for c in self.choices):
                raise SchemaError("enum fields need one or more non-empty string choices")
        elif self.choices:
            raise SchemaError(f"choices are only valid for enum fields, not {self.type!r}")
        has_range = self.minimum is not None or self.maximum is not None
        if has_range and self.type not in ("int", "float"):
            raise SchemaError(f"range bounds are only valid for int or float fields, not {self.type!r}")
        for bound in (self.minimum, self.maximum):
            if bound is not None and (isinstance(bound, bool) or not isinstance(bound, (int, float))):
                raise SchemaError("range bounds must be numbers")
        if self.minimum is not None and self.maximum is not None and self.minimum > self.maximum:
            raise SchemaError("minimum must not exceed maximum")


@dataclass(frozen=True)
class ResolvedConfig:
    """Effective configuration for one environment.

    ``chain`` is the layer names root first; ``provenance`` maps each leaf's
    dotted path to the layer that set it; ``references`` maps each path whose
    value used ``${VAR}`` to the sorted variable names it referenced.
    """

    environment: str
    chain: tuple[str, ...]
    values: Mapping[str, Any]
    provenance: Mapping[str, str]
    references: Mapping[str, tuple[str, ...]]

    def get(self, path: str, default: Any = None) -> Any:
        """Return the value at dotted ``path`` or ``default`` when absent."""
        found, value = _lookup(self.values, path)
        return value if found else default


def _join(prefix: str, key: str) -> str:
    return f"{prefix}.{key}" if prefix else key


def _check_key(key: Any, where: str) -> None:
    if not isinstance(key, str) or not key or "." in key:
        raise ConfigError(f"invalid key {key!r} in {where}: keys must be non-empty and contain no '.'")


def _lookup(values: Mapping[str, Any], path: str) -> tuple[bool, Any]:
    node: Any = values
    for segment in path.split("."):
        if not isinstance(node, Mapping) or segment not in node:
            return False, None
        node = node[segment]
    return True, node


def _drop_subtree(provenance: dict[str, str], path: str) -> None:
    provenance.pop(path, None)
    for key in [k for k in provenance if k.startswith(path + ".")]:
        del provenance[key]


def _merge(target: dict[str, Any], source: Mapping[str, Any], layer: str, provenance: dict[str, str], prefix: str) -> None:
    for key, value in source.items():
        _check_key(key, f"layer {layer!r}")
        path = _join(prefix, key)
        if isinstance(value, Mapping):
            existing = target.get(key)
            if not isinstance(existing, dict):
                _drop_subtree(provenance, path)
                existing = {}
                target[key] = existing
            _merge(existing, value, layer, provenance, path)
        else:
            _drop_subtree(provenance, path)
            target[key] = copy.deepcopy(value)
            provenance[path] = layer


def _chain(table: Mapping[str, ConfigLayer], environment: str) -> tuple[str, ...]:
    path: list[str] = []
    current: str | None = environment
    while current is not None:
        if current not in table:
            raise LayerError(f"unknown layer {current!r}")
        if current in path:
            cycle = path[path.index(current) :] + [current]
            raise InheritanceCycleError("inheritance cycle: " + " -> ".join(cycle))
        path.append(current)
        current = table[current].parent
    return tuple(reversed(path))


def _interpolate(value: str, env_vars: Mapping[str, str], path: str) -> tuple[str, tuple[str, ...]]:
    """Replace every ``${VAR}`` in ``value``; fail closed on malformed or unknown names."""
    if value.count("${") != len(_VARIABLE.findall(value)):
        # Some "${" has no closing brace, or a brace sits inside the reference.
        raise InterpolationError(f"malformed variable reference at {path!r}")
    names: list[str] = []
    for match in _VARIABLE.finditer(value):
        name = match.group(1)
        if not _IDENTIFIER.fullmatch(name):
            raise InterpolationError(f"malformed variable name {name!r} at {path!r}")
        names.append(name)
    if not names:
        return value, ()
    missing = tuple(sorted({name for name in names if name not in env_vars}))
    if missing:
        raise UnresolvedVariableError(path, missing)
    replaced = _VARIABLE.sub(lambda m: str(env_vars[m.group(1)]), value)
    return replaced, tuple(sorted(set(names)))


def _interpolate_tree(
    node: Mapping[str, Any],
    env_vars: Mapping[str, str],
    prefix: str,
    references: dict[str, tuple[str, ...]],
) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in node.items():
        path = _join(prefix, key)
        if isinstance(value, Mapping):
            result[key] = _interpolate_tree(value, env_vars, path, references)
        elif isinstance(value, str):
            text, names = _interpolate(value, env_vars, path)
            if names:
                references[path] = names
            result[key] = text
        else:
            result[key] = value
    return result


def _type_ok(value: Any, spec: FieldSpec) -> bool:
    if spec.type == "str":
        return isinstance(value, str)
    if spec.type == "bool":
        return isinstance(value, bool)
    if spec.type == "int":
        return isinstance(value, int) and not isinstance(value, bool)
    if spec.type == "float":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    return isinstance(value, str) and value in spec.choices


def validate_values(values: Mapping[str, Any], schema: Mapping[str, FieldSpec]) -> tuple[SchemaIssue, ...]:
    """Return every schema violation in ``values``, sorted by dotted path.

    Missing required keys, wrong types, values outside ``enum`` choices and
    numbers outside ``[minimum, maximum]`` are reported. Optional missing keys
    are not reported.
    """
    issues: list[SchemaIssue] = []
    for path in sorted(schema):
        spec = schema[path]
        found, value = _lookup(values, path)
        if not found:
            if spec.required:
                issues.append(SchemaIssue(path, "missing", "required key is missing"))
            continue
        if not _type_ok(value, spec):
            expected = f"one of {list(spec.choices)}" if spec.type == "enum" else spec.type
            issues.append(SchemaIssue(path, "choice" if spec.type == "enum" else "type", f"expected {expected}, got {type(value).__name__}"))
            continue
        if spec.type in ("int", "float"):
            if spec.minimum is not None and value < spec.minimum:
                issues.append(SchemaIssue(path, "range", f"{value} is below minimum {spec.minimum}"))
            elif spec.maximum is not None and value > spec.maximum:
                issues.append(SchemaIssue(path, "range", f"{value} is above maximum {spec.maximum}"))
    return tuple(issues)


def resolve(
    layers: Iterable[ConfigLayer],
    environment: str,
    env_vars: Mapping[str, str] | None = None,
    schema: Mapping[str, FieldSpec] | None = None,
) -> ResolvedConfig:
    """Resolve ``environment`` from ``layers``.

    Raises :class:`LayerError` for duplicate or unknown layers,
    :class:`InheritanceCycleError` for parent loops, :class:`ConfigError` for
    malformed keys, :class:`InterpolationError` / :class:`UnresolvedVariableError`
    for bad ``${VAR}`` references and :class:`SchemaValidationError` when the
    schema is violated. The input layers and mappings are never modified.
    """
    if not isinstance(environment, str) or not environment:
        raise LayerError("environment must be a non-empty string")
    table: dict[str, ConfigLayer] = {}
    for layer in layers:
        if not isinstance(layer, ConfigLayer):
            raise LayerError("layers must be ConfigLayer instances")
        if layer.name in table:
            raise LayerError(f"duplicate layer {layer.name!r}")
        table[layer.name] = layer
    chain = _chain(table, environment)

    merged: dict[str, Any] = {}
    provenance: dict[str, str] = {}
    for name in chain:
        _merge(merged, table[name].values, name, provenance, "")

    variables = dict(env_vars or {})
    references: dict[str, tuple[str, ...]] = {}
    values = _interpolate_tree(merged, variables, "", references)

    if schema:
        for path, spec in schema.items():
            if not isinstance(spec, FieldSpec):
                raise SchemaError(f"schema entry {path!r} must be a FieldSpec")
            if not isinstance(path, str) or not path or any(not part for part in path.split(".")):
                raise SchemaError(f"invalid schema path {path!r}")
        issues = validate_values(values, schema)
        if issues:
            raise SchemaValidationError(issues)

    return ResolvedConfig(
        environment=environment,
        chain=chain,
        values=values,
        provenance=dict(sorted(provenance.items())),
        references=dict(sorted(references.items())),
    )
