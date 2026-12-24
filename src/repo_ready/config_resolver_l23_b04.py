"""Multi-environment configuration inheritance resolver.

``resolve_config(documents, environment, overrides, schema=..., variables=...)``
builds the effective configuration for one environment:

- ``documents`` maps layer names to plain mappings. A document may declare
  ``"extends"`` (a layer name or a list of layer names). Parents are merged
  first, depth-first in the listed order, so the layer order is
  base -> environment -> override. A layer that is reached twice is merged once.
- Inheritance cycles and references to unknown layers raise an error.
- Merging is deep for mappings; lists and scalars are replaced as a whole.
- ``provenance`` records, for every leaf key (dotted path), the name of the
  layer that set its final value. Overrides are recorded under ``"override"``.
- ``unmatched_override_keys`` lists override leaves that no inherited layer set.
- ``${NAME}`` placeholders in string leaves are replaced from ``variables``.
  An unknown variable raises :class:`UnresolvedVariableError` (fail-closed).
  Only the explicit mapping is consulted, never the process environment.
- Optional ``schema`` maps dotted paths to :class:`FieldSpec`. Every value that
  is present is type-checked; all problems are reported together in
  :class:`ConfigValidationError`. Missing required keys are reported by the
  linter in ``config_linter_l23_b04`` instead of raising here.

Only the Python standard library is used and results are deterministic.
"""

from __future__ import annotations

import copy
import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

__all__ = [
    "EXTENDS_KEY",
    "FIELD_KINDS",
    "OVERRIDE_LAYER",
    "ConfigError",
    "ConfigValidationError",
    "CyclicInheritanceError",
    "FieldSpec",
    "ResolvedConfig",
    "UnresolvedVariableError",
    "resolve_config",
]

EXTENDS_KEY = "extends"
OVERRIDE_LAYER = "override"
FIELD_KINDS = frozenset({"str", "int", "float", "bool", "enum", "range"})

_VARIABLE = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")


class ConfigError(ValueError):
    """Base class for malformed configuration input."""


class CyclicInheritanceError(ConfigError):
    """Raised when layers extend each other in a loop; ``cycle`` lists the loop."""

    def __init__(self, cycle: tuple[str, ...]) -> None:
        self.cycle = cycle
        super().__init__("inheritance cycle: " + " -> ".join(cycle))


class UnresolvedVariableError(ConfigError):
    """Raised when ``${NAME}`` has no value in the variables mapping."""

    def __init__(self, path: str, variable: str) -> None:
        self.path = path
        self.variable = variable
        super().__init__(f"unresolved variable ${{{variable}}} at {path!r}")


class ConfigValidationError(ConfigError):
    """Raised when present values do not match the schema; ``issues`` is sorted."""

    def __init__(self, issues: list[str]) -> None:
        self.issues = tuple(sorted(issues))
        super().__init__("; ".join(self.issues))


@dataclass(frozen=True)
class FieldSpec:
    """Schema entry for one dotted key path.

    ``kind`` is one of ``str``, ``int``, ``float``, ``bool``, ``enum`` (value must
    be one of ``choices``) or ``range`` (number within ``minimum``..``maximum``,
    inclusive). ``int`` and ``float`` reject bools; ``float`` accepts ints.
    """

    kind: str
    required: bool = False
    choices: tuple[Any, ...] = ()
    minimum: float | None = None
    maximum: float | None = None

    def __post_init__(self) -> None:
        if self.kind not in FIELD_KINDS:
            raise ValueError(f"unknown field kind {self.kind!r}")
        if not isinstance(self.required, bool):
            raise ValueError("required must be a bool")
        object.__setattr__(self, "choices", tuple(self.choices))
        if self.kind == "enum" and not self.choices:
            raise ValueError("enum fields need at least one choice")
        if self.kind != "enum" and self.choices:
            raise ValueError("choices only apply to enum fields")
        if self.kind == "range":
            if not (_is_number(self.minimum) and _is_number(self.maximum)):
                raise ValueError("range fields need numeric minimum and maximum")
            if self.minimum > self.maximum:
                raise ValueError("range minimum is greater than maximum")
        elif self.minimum is not None or self.maximum is not None:
            raise ValueError("bounds only apply to range fields")


@dataclass(frozen=True)
class ResolvedConfig:
    """Effective configuration for one environment.

    ``values`` is the nested configuration, ``provenance`` maps each leaf dotted
    path to the layer that set it, ``layers`` is the merge order, and
    ``interpolated_keys`` lists leaves whose value came from ``${NAME}``.
    """

    environment: str
    values: dict[str, Any]
    provenance: dict[str, str]
    layers: tuple[str, ...]
    interpolated_keys: tuple[str, ...]
    unmatched_override_keys: tuple[str, ...]

    def get(self, path: str) -> Any:
        """Return the value at dotted ``path``; raises ``KeyError`` if absent."""
        found, value = _lookup(self.values, path)
        if not found:
            raise KeyError(path)
        return value

    def layer_of(self, path: str) -> str:
        """Return the layer that set leaf ``path``; raises ``KeyError`` if absent."""
        return self.provenance[path]


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _check_name(name: Any, what: str) -> str:
    if not isinstance(name, str) or not name.strip():
        raise ConfigError(f"{what} must be a non-empty string")
    return name


def _check_key(key: Any, parent: str) -> str:
    if not isinstance(key, str) or not key or "." in key:
        raise ConfigError(f"invalid key {key!r} under {parent or '<root>'!r}")
    return key


def _lookup(values: Mapping[str, Any], path: str) -> tuple[bool, Any]:
    node: Any = values
    for part in path.split("."):
        if not isinstance(node, Mapping) or part not in node:
            return False, None
        node = node[part]
    return True, node


def _forget(provenance: dict[str, str], path: str) -> None:
    for key in [k for k in provenance if k == path or k.startswith(path + ".")]:
        del provenance[key]


def _merge(values: dict[str, Any], provenance: dict[str, str], incoming: Mapping[str, Any], layer: str, prefix: str = "") -> None:
    """Deep-merge ``incoming`` into ``values`` in place, recording leaf provenance."""
    for raw_key, value in incoming.items():
        key = _check_key(raw_key, prefix.rstrip("."))
        path = f"{prefix}{key}"
        if isinstance(value, Mapping):
            if not isinstance(values.get(key), dict):
                _forget(provenance, path)
                values[key] = {}
            _merge(values[key], provenance, value, layer, path + ".")
        else:
            _forget(provenance, path)
            values[key] = copy.deepcopy(value)
            provenance[path] = layer


def _leaf_paths(mapping: Mapping[str, Any], prefix: str = "") -> list[str]:
    paths: list[str] = []
    for key, value in mapping.items():
        path = f"{prefix}{key}"
        if isinstance(value, Mapping):
            paths.extend(_leaf_paths(value, path + "."))
        else:
            paths.append(path)
    return paths


def _parents(name: str, document: Mapping[str, Any]) -> list[str]:
    raw = document.get(EXTENDS_KEY, [])
    if isinstance(raw, str):
        raw = [raw]
    if not isinstance(raw, (list, tuple)):
        raise ConfigError(f"'extends' of layer {name!r} must be a string or a list of strings")
    return [_check_name(parent, f"parent of layer {name!r}") for parent in raw]


def _layer_order(documents: Mapping[str, Mapping[str, Any]], environment: str) -> list[str]:
    order: list[str] = []
    done: set[str] = set()

    def visit(name: str, stack: list[str]) -> None:
        if name in stack:
            cycle = stack[stack.index(name) :] + [name]
            raise CyclicInheritanceError(tuple(cycle))
        if name in done:
            return
        if name not in documents:
            raise ConfigError(f"unknown layer {name!r}")
        for parent in _parents(name, documents[name]):
            visit(parent, stack + [name])
        done.add(name)
        order.append(name)

    visit(environment, [])
    return order


def _interpolate(node: Any, variables: Mapping[str, str], path: str, interpolated: list[str]) -> Any:
    if isinstance(node, dict):
        return {key: _interpolate(value, variables, f"{path}{key}.", interpolated) for key, value in node.items()}
    if not isinstance(node, str):
        return node
    key = path[:-1]
    missing: list[str] = []

    def substitute(match: re.Match[str]) -> str:
        name = match.group(1)
        if name not in variables:
            missing.append(name)
            return match.group(0)
        return str(variables[name])

    result = _VARIABLE.sub(substitute, node)
    if missing:
        raise UnresolvedVariableError(key, missing[0])
    if result != node:
        interpolated.append(key)
    return result


def _type_issue(path: str, spec: FieldSpec, value: Any) -> str | None:
    kind = spec.kind
    if kind == "str":
        ok = isinstance(value, str)
    elif kind == "int":
        ok = isinstance(value, int) and not isinstance(value, bool)
    elif kind == "float":
        ok = _is_number(value)
    elif kind == "bool":
        ok = isinstance(value, bool)
    elif kind == "enum":
        ok = any(type(value) is type(choice) and value == choice for choice in spec.choices)
        if not ok:
            return f"{path}: value {value!r} is not one of {list(spec.choices)!r}"
        return None
    else:
        ok = _is_number(value) and spec.minimum <= value <= spec.maximum
        if not ok and _is_number(value):
            return f"{path}: {value!r} is outside {spec.minimum}..{spec.maximum}"
    if ok:
        return None
    return f"{path}: expected {kind}, got {type(value).__name__}"


def _validate(values: Mapping[str, Any], schema: Mapping[str, FieldSpec]) -> None:
    issues: list[str] = []
    for path, spec in schema.items():
        found, value = _lookup(values, path)
        if not found:
            continue
        issue = _type_issue(path, spec, value)
        if issue:
            issues.append(issue)
    if issues:
        raise ConfigValidationError(issues)


def _check_schema(schema: Mapping[str, FieldSpec]) -> None:
    for path, spec in schema.items():
        if not isinstance(path, str) or not path or any(not part for part in path.split(".")):
            raise ConfigError(f"invalid schema path {path!r}")
        if not isinstance(spec, FieldSpec):
            raise ConfigError(f"schema entry {path!r} must be a FieldSpec")


def resolve_config(
    documents: Mapping[str, Mapping[str, Any]],
    environment: str,
    overrides: Mapping[str, Any] | None = None,
    *,
    schema: Mapping[str, FieldSpec] | None = None,
    variables: Mapping[str, str] | None = None,
) -> ResolvedConfig:
    """Resolve the effective configuration of ``environment``.

    Raises :class:`ConfigError` for malformed input, :class:`CyclicInheritanceError`
    for inheritance loops, :class:`UnresolvedVariableError` for unknown ``${NAME}``
    placeholders and :class:`ConfigValidationError` for schema type problems.
    """
    if not isinstance(documents, Mapping):
        raise ConfigError("documents must be a mapping of layer name to document")
    for name, document in documents.items():
        _check_name(name, "layer name")
        if name == OVERRIDE_LAYER:
            raise ConfigError(f"{OVERRIDE_LAYER!r} is reserved for overrides")
        if not isinstance(document, Mapping):
            raise ConfigError(f"layer {name!r} must be a mapping")
    _check_name(environment, "environment")
    if overrides is not None:
        if not isinstance(overrides, Mapping):
            raise ConfigError("overrides must be a mapping or None")
        if EXTENDS_KEY in overrides:
            raise ConfigError("overrides cannot use 'extends'")
    if variables is not None:
        if not isinstance(variables, Mapping):
            raise ConfigError("variables must be a mapping or None")
        for name, value in variables.items():
            _check_name(name, "variable name")
            if not isinstance(value, str):
                raise ConfigError(f"variable {name!r} must have a string value")
    schema = {} if schema is None else schema
    if not isinstance(schema, Mapping):
        raise ConfigError("schema must be a mapping or None")
    _check_schema(schema)

    order = _layer_order(documents, environment)
    values: dict[str, Any] = {}
    provenance: dict[str, str] = {}
    for name in order:
        body = {key: value for key, value in documents[name].items() if key != EXTENDS_KEY}
        _merge(values, provenance, body, name)

    lower_leaves = set(provenance)
    layers = tuple(order)
    unmatched: tuple[str, ...] = ()
    if overrides is not None:
        _merge(values, provenance, overrides, OVERRIDE_LAYER)
        unmatched = tuple(sorted(p for p in _leaf_paths(overrides) if p not in lower_leaves))
        layers = layers + (OVERRIDE_LAYER,)

    interpolated: list[str] = []
    values = _interpolate(values, dict(variables or {}), "", interpolated)
    _validate(values, schema)
    return ResolvedConfig(
        environment=environment,
        values=values,
        provenance=dict(sorted(provenance.items())),
        layers=layers,
        interpolated_keys=tuple(sorted(interpolated)),
        unmatched_override_keys=unmatched,
    )
