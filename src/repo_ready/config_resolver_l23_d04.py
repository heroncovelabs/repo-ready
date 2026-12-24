"""Multi-environment configuration inheritance resolver.

A configuration is a set of named :class:`Layer` objects.  Each layer holds a
nested mapping of values and may ``extends`` one other layer (for example
``base`` -> ``staging`` -> ``production``).  :func:`resolve_config` walks the
``extends`` chain of a target layer, deep-merges the layers root first, applies
an optional final ``override`` layer, and interpolates ``${VAR}`` references in
string values.

Rules:

- Deep merge: mappings merge key by key; any other value (including lists)
  replaces the value from the layer below.  A scalar may replace a mapping and
  vice versa.
- Provenance: every leaf in the result records the name of the layer that set
  it (``"override"`` for the override layer).
- Cycles in ``extends`` raise :class:`InheritanceCycleError`; references to
  undefined layers raise :class:`UnknownLayerError`.
- Interpolation is fail-closed: a ``${NAME}`` reference without a value in
  ``variables`` raises :class:`UnresolvedVariableError`.
- Schema validation (:func:`validate_config`) checks types (``str``, ``int``,
  ``float``, ``bool``, ``enum``, ``range``) and required keys, and returns the
  issues sorted by dotted path.  Booleans are never accepted as numbers.
"""

from __future__ import annotations

import copy
import math
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

OVERRIDE_LAYER = "override"
FIELD_TYPES = frozenset({"str", "int", "float", "bool", "enum", "range"})

_LAYER_NAME_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_.-]*$")
_VAR_RE = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")
_MISSING = object()


class ConfigError(ValueError):
    """Base class for configuration resolution errors."""


class UnknownLayerError(ConfigError):
    """Raised when a target or ``extends`` reference names an undefined layer."""


class InheritanceCycleError(ConfigError):
    """Raised when the ``extends`` chain of a layer loops back on itself."""


class UnresolvedVariableError(ConfigError):
    """Raised when a ``${VAR}`` reference has no value (fail-closed)."""


class SchemaSpecError(ConfigError):
    """Raised when a :class:`FieldSpec` is malformed."""


@dataclass(frozen=True)
class Layer:
    """A named configuration layer; ``extends`` names its parent layer or ``None``."""

    name: str
    values: Mapping[str, Any]
    extends: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not _LAYER_NAME_RE.match(self.name):
            raise ConfigError(f"invalid layer name: {self.name!r}")
        if self.name == OVERRIDE_LAYER:
            raise ConfigError(f"layer name {OVERRIDE_LAYER!r} is reserved")
        if not isinstance(self.values, Mapping):
            raise ConfigError(f"layer {self.name!r} values must be a mapping")
        if self.extends is not None and (
            not isinstance(self.extends, str) or not _LAYER_NAME_RE.match(self.extends)
        ):
            raise ConfigError(f"layer {self.name!r} has invalid extends: {self.extends!r}")


@dataclass(frozen=True)
class FieldSpec:
    """Type constraint for one dotted key path.

    ``enum`` needs non-empty ``choices``; ``range`` needs numeric ``minimum`` and
    ``maximum`` with ``minimum <= maximum`` (both inclusive).  Other types accept
    neither.
    """

    type: str
    required: bool = False
    choices: tuple[Any, ...] = ()
    minimum: float | None = None
    maximum: float | None = None

    def __post_init__(self) -> None:
        if self.type not in FIELD_TYPES:
            raise SchemaSpecError(f"unknown field type: {self.type!r}")
        if not isinstance(self.required, bool):
            raise SchemaSpecError("required must be a bool")
        if self.type == "enum":
            if not isinstance(self.choices, (tuple, list)) or not self.choices:
                raise SchemaSpecError("enum field needs at least one choice")
        elif self.choices:
            raise SchemaSpecError("choices are only allowed for enum fields")
        if self.type == "range":
            for bound in (self.minimum, self.maximum):
                if not _is_number(bound):
                    raise SchemaSpecError("range field needs numeric minimum and maximum")
            if self.minimum > self.maximum:  # type: ignore[operator]
                raise SchemaSpecError("range minimum must not exceed maximum")
        elif self.minimum is not None or self.maximum is not None:
            raise SchemaSpecError("bounds are only allowed for range fields")


@dataclass(frozen=True)
class SchemaIssue:
    """One schema violation at a dotted key path."""

    path: str
    message: str


@dataclass(frozen=True)
class ResolvedConfig:
    """Result of :func:`resolve_config`.

    ``values`` is the nested merged mapping, ``provenance`` maps every dotted
    leaf path to the layer that set it, ``chain`` lists the layers root first,
    and ``unused_override_keys`` lists override leaf paths that overlap no value
    from a lower layer (they override nothing).
    """

    target: str
    chain: tuple[str, ...]
    values: dict[str, Any] = field(default_factory=dict)
    provenance: dict[str, str] = field(default_factory=dict)
    unused_override_keys: tuple[str, ...] = ()


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def flatten_leaves(values: Mapping[str, Any], prefix: str = "") -> list[tuple[str, Any]]:
    """Return ``(dotted_path, value)`` pairs for every leaf of nested ``values``.

    Empty mappings are leaves.  Keys must be non-empty strings without dots.
    """
    if not isinstance(values, Mapping):
        raise ConfigError(f"values under {prefix or 'root'!r} must be a mapping")
    out: list[tuple[str, Any]] = []
    for key, value in values.items():
        if not isinstance(key, str) or not key or "." in key:
            raise ConfigError(f"invalid key {key!r} under {prefix or 'root'!r}")
        path = f"{prefix}.{key}" if prefix else key
        if isinstance(value, Mapping) and value:
            out.extend(flatten_leaves(value, path))
        else:
            out.append((path, copy.deepcopy(value)))
    return out


def _overlaps(a: str, b: str) -> bool:
    return a == b or a.startswith(b + ".") or b.startswith(a + ".")


def _set_leaf(flat: dict[str, tuple[Any, str]], path: str, value: Any, layer: str) -> None:
    """Set ``path`` in ``flat``, dropping any leaf it replaces or is replaced by."""
    parts = path.split(".")
    for i in range(1, len(parts)):
        flat.pop(".".join(parts[:i]), None)
    for key in [k for k in flat if k.startswith(path + ".")]:
        del flat[key]
    flat[path] = (value, layer)


def _nest(flat: Mapping[str, Any]) -> dict[str, Any]:
    root: dict[str, Any] = {}
    for path in sorted(flat):
        parts = path.split(".")
        node = root
        for part in parts[:-1]:
            node = node.setdefault(part, {})
        node[parts[-1]] = flat[path]
    return root


def interpolate(text: str, variables: Mapping[str, Any], path: str = "<value>") -> str:
    """Replace each ``${NAME}`` in ``text`` with ``variables[NAME]``.

    Raises :class:`UnresolvedVariableError` naming ``path`` and the variable if
    ``NAME`` is not in ``variables``.
    """

    def _replace(match: re.Match[str]) -> str:
        name = match.group(1)
        if name not in variables:
            raise UnresolvedVariableError(f"{path}: unresolved variable ${{{name}}}")
        return str(variables[name])

    return _VAR_RE.sub(_replace, text)


def resolve_config(
    layers: Mapping[str, Layer],
    target: str,
    *,
    overrides: Mapping[str, Any] | None = None,
    variables: Mapping[str, Any] | None = None,
) -> ResolvedConfig:
    """Resolve layer ``target`` by merging its ``extends`` chain and ``overrides``.

    Raises :class:`UnknownLayerError` for undefined layers,
    :class:`InheritanceCycleError` for cyclic ``extends`` chains and
    :class:`UnresolvedVariableError` for unresolved ``${VAR}`` references.
    """
    if not isinstance(target, str) or target not in layers:
        raise UnknownLayerError(f"layer {target!r} is not defined")

    names: list[str] = []
    name: str | None = target
    while name is not None:
        if name in names:
            cycle = names[names.index(name):] + [name]
            raise InheritanceCycleError("inheritance cycle: " + " -> ".join(cycle))
        if name not in layers:
            raise UnknownLayerError(f"layer {name!r} is not defined")
        names.append(name)
        name = layers[name].extends
    chain = tuple(reversed(names))

    flat: dict[str, tuple[Any, str]] = {}
    for layer_name in chain:
        for path, value in flatten_leaves(layers[layer_name].values):
            _set_leaf(flat, path, value, layer_name)

    lower_paths = list(flat)
    unused: list[str] = []
    if overrides is not None:
        for path, value in flatten_leaves(overrides):
            if not any(_overlaps(path, lower) for lower in lower_paths):
                unused.append(path)
            _set_leaf(flat, path, value, OVERRIDE_LAYER)

    scope = dict(variables or {})
    values: dict[str, Any] = {}
    provenance: dict[str, str] = {}
    for path in sorted(flat):
        value, layer_name = flat[path]
        if isinstance(value, str):
            value = interpolate(value, scope, path)
        values[path] = value
        provenance[path] = layer_name

    return ResolvedConfig(
        target=target,
        chain=chain,
        values=_nest(values),
        provenance=provenance,
        unused_override_keys=tuple(sorted(unused)),
    )


def validate_config(values: Mapping[str, Any], schema: Mapping[str, FieldSpec]) -> tuple[SchemaIssue, ...]:
    """Check nested ``values`` against ``schema`` (dotted path -> :class:`FieldSpec`).

    Returns issues sorted by path.  Keys not in the schema are ignored.
    """
    issues: list[SchemaIssue] = []
    for path in sorted(schema):
        spec = schema[path]
        if not isinstance(spec, FieldSpec):
            raise SchemaSpecError(f"schema entry {path!r} must be a FieldSpec")
        value = _lookup(values, path)
        if value is _MISSING:
            if spec.required:
                issues.append(SchemaIssue(path, "required key is missing"))
            continue
        message = _type_error(spec, value)
        if message is not None:
            issues.append(SchemaIssue(path, message))
    return tuple(issues)


def _lookup(values: Mapping[str, Any], path: str) -> Any:
    node: Any = values
    for part in path.split("."):
        if not isinstance(node, Mapping) or part not in node:
            return _MISSING
        node = node[part]
    return node


def _type_error(spec: FieldSpec, value: Any) -> str | None:
    if isinstance(value, Mapping):
        return f"expected {spec.type}, got a mapping"
    if spec.type == "str":
        ok = isinstance(value, str)
    elif spec.type == "int":
        ok = isinstance(value, int) and not isinstance(value, bool)
    elif spec.type == "float":
        ok = _is_number(value)
    elif spec.type == "bool":
        ok = isinstance(value, bool)
    elif spec.type == "enum":
        if value in spec.choices:
            return None
        return f"must be one of {list(spec.choices)!r}, got {value!r}"
    else:  # range
        if not _is_number(value):
            return f"expected a number in [{spec.minimum}, {spec.maximum}], got {value!r}"
        if spec.minimum <= value <= spec.maximum:  # type: ignore[operator]
            return None
        return f"must be within [{spec.minimum}, {spec.maximum}], got {value!r}"
    if ok:
        return None
    return f"expected {spec.type}, got {type(value).__name__}"
