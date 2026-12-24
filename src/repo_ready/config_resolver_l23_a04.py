"""Resolve multi-environment configuration with inheritance and provenance.

Pure standard library.  A *layer set* maps layer names to layers, each with
optional parents and values (as parsed from JSON, TOML or YAML)::

    {"base": {"values": {"db": {"host": "localhost", "port": 5432}}},
     "prod": {"extends": "base", "values": {"db": {"host": "${DB_HOST}"}}}}

:func:`resolve_config` applies the ancestors of one environment (parents before
children, listed parents left to right, each layer once) and then the optional
``overrides`` mapping, as a final layer named ``override``.  Mappings are
merged recursively; every other value, lists included, replaces what it
inherits.  Keys are non-empty strings without dots, so dotted paths are exact.

String values may use ``${NAME}``, where ``NAME`` is a key of ``variables`` or,
failing that, the dotted path of another config value.  ``$${`` is a literal
``${``.  A value that is exactly one reference keeps the referenced type.  The
process environment is never read; pass it as ``variables`` if wanted.

A schema maps dotted paths to a spec such as ``{"type": "int", "required":
True, "min": 1}``.  Types are ``str``, ``int``, ``float``, ``bool``, ``enum``
(needs ``choices``) and ``range`` (a number; needs ``min`` or ``max``).  A
string supplied wholly by a variable is parsed to the declared numeric or
boolean type, since environment variables are always strings.

Everything fails closed with a :class:`ConfigError`.  Error messages name keys,
layers and variables but never include config values.
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping
from dataclasses import dataclass

__all__ = [
    "OVERRIDE_LAYER",
    "ConfigCycleError",
    "ConfigError",
    "InterpolationError",
    "Layer",
    "ResolvedConfig",
    "SchemaValidationError",
    "SchemaViolation",
    "iter_leaves",
    "linearize",
    "merge_layer",
    "references",
    "resolve_config",
    "validate_schema",
]

#: Name of the layer built from the ``overrides`` argument.
OVERRIDE_LAYER = "override"

_TOKEN_RE = re.compile(r"\$\$\{|\$\{([A-Za-z_][A-Za-z0-9_.-]*)\}|\$\{")
_INT_RE = re.compile(r"[+-]?\d{1,18}")
_TYPES = frozenset({"str", "int", "float", "bool", "enum", "range"})
_SPEC_KEYS = frozenset({"type", "required", "choices", "min", "max"})
_MAX_LENGTH = 65536
_MAX_DEPTH = 64


class ConfigError(ValueError):
    """Invalid layers, values or schema."""


class ConfigCycleError(ConfigError):
    """Layers inherit from each other; ``cycle`` starts and ends on one layer."""

    def __init__(self, cycle: tuple[str, ...]) -> None:
        super().__init__("inheritance cycle: " + " -> ".join(cycle))
        self.cycle = cycle


class InterpolationError(ConfigError):
    """A ``${...}`` reference in the value at ``path`` cannot be resolved."""

    def __init__(self, path: str, layer: str, reason: str) -> None:
        super().__init__(f"{path} (layer {layer}): {reason}")
        self.path = path
        self.layer = layer


@dataclass(frozen=True, order=True)
class SchemaViolation:
    """One schema failure; ``code`` is ``missing``, ``type``, ``choice`` or ``range``."""

    path: str
    code: str
    message: str


class SchemaValidationError(ConfigError):
    """The resolved config violates its schema; see ``violations``."""

    def __init__(self, violations: tuple[SchemaViolation, ...]) -> None:
        super().__init__("; ".join(f"{v.path}: {v.message}" for v in violations))
        self.violations = violations


@dataclass(frozen=True)
class Layer:
    """One named layer with its parents and its own, unmerged values."""

    name: str
    extends: tuple[str, ...]
    values: Mapping[str, object]


@dataclass(frozen=True)
class ResolvedConfig:
    """The effective config of one environment.

    ``values`` is the merged and interpolated tree, ``provenance`` maps each
    leaf path to the layer that set it and ``layers`` is the applied chain in
    order.
    """

    environment: str
    values: dict[str, object]
    provenance: dict[str, str]
    layers: tuple[Layer, ...]


def _check_value(value: object, path: str) -> object:
    """Return a private copy of ``value``, rejecting unsupported content."""
    if isinstance(value, Mapping):
        for key in value:
            if not isinstance(key, str) or not key or "." in key:
                raise ConfigError(f"{path or '<root>'}: keys must be non-empty strings without dots")
        return {k: _check_value(v, f"{path}.{k}" if path else k) for k, v in value.items()}
    if isinstance(value, list):
        return [_check_value(item, f"{path}[{index}]") for index, item in enumerate(value)]
    if value is None or isinstance(value, (str, int, float)):
        return value
    raise ConfigError(f"{path}: unsupported value type {type(value).__name__}")


def _make_layer(name: str, spec: object) -> Layer:
    if not isinstance(spec, Mapping) or set(spec) - {"extends", "values"}:
        raise ConfigError(f"layer {name}: expected a mapping with 'extends' and/or 'values'")
    parents = spec.get("extends")
    if parents is None:
        parents = []
    elif isinstance(parents, str):
        parents = [parents]
    if not isinstance(parents, (list, tuple)) or not all(isinstance(p, str) for p in parents):
        raise ConfigError(f"layer {name}: 'extends' must be a name or a list of names")
    values = spec.get("values")
    if values is None:
        values = {}
    if not isinstance(values, Mapping):
        raise ConfigError(f"layer {name}: 'values' must be a mapping")
    return Layer(name, tuple(parents), _check_value(values, ""))


def linearize(layers: Mapping[str, object], environment: str) -> tuple[Layer, ...]:
    """Return ``environment`` and its ancestors in the order they are applied."""
    done: dict[str, Layer] = {}
    stack: list[str] = []

    def visit(name: str) -> None:
        if name in done:
            return
        if name in stack:
            raise ConfigCycleError((*stack[stack.index(name):], name))
        if name not in layers:
            origin = f" (extended by {stack[-1]})" if stack else ""
            raise ConfigError(f"unknown layer: {name}{origin}")
        if len(stack) >= _MAX_DEPTH:
            raise ConfigError(f"inheritance deeper than {_MAX_DEPTH} layers")
        layer = _make_layer(name, layers[name])
        stack.append(name)
        for parent in layer.extends:
            visit(parent)
        stack.pop()
        done[name] = layer

    visit(environment)
    return tuple(done.values())


def merge_layer(target: dict, values: Mapping, layer: str, provenance: dict, prefix: tuple = ()) -> None:
    """Deep-merge ``values`` into ``target``, recording who set each path.

    ``provenance`` is keyed by tuples of keys and may hold stale entries for
    replaced or non-leaf paths; only current leaf paths are meaningful.
    """
    for key, value in values.items():
        path = (*prefix, key)
        if isinstance(value, Mapping):
            current = target.get(key)
            if not isinstance(current, dict):
                current = target[key] = {}
                provenance[path] = layer
            elif not current and not value:
                provenance[path] = layer
            merge_layer(current, value, layer, provenance, path)
        else:
            target[key] = value
            provenance[path] = layer


def iter_leaves(tree: Mapping, prefix: tuple = ()):
    """Yield ``(path_tuple, value)`` for every leaf; an empty mapping is a leaf."""
    for key, value in tree.items():
        path = (*prefix, key)
        if isinstance(value, Mapping) and value:
            yield from iter_leaves(value, path)
        else:
            yield path, value


def references(text: str) -> list[str]:
    """Return the names referenced by ``text``, skipping escaped ``$${``."""
    return [match.group(1) for match in _TOKEN_RE.finditer(text) if match.group(1)]


def _scalar_text(value: object) -> str:
    return str(value).lower() if isinstance(value, bool) else str(value)


class _Interpolator:
    def __init__(self, tree: dict, variables: Mapping[str, object], provenance: Mapping[tuple, str]) -> None:
        self.tree = tree
        self.variables = variables
        self.provenance = provenance
        self.cache: dict[tuple, object] = {}
        self.active: list[tuple] = []
        #: Paths whose value is a string taken verbatim from one variable.
        self.from_variable: set[tuple] = set()

    def _fail(self, path: tuple, reason: str) -> InterpolationError:
        name = ".".join(path)
        layer = next(
            (self.provenance[path[:n]] for n in range(len(path), 0, -1) if path[:n] in self.provenance), "?"
        )
        return InterpolationError(name, layer, reason)

    def leaf(self, path: tuple, value: object) -> object:
        if path in self.cache:
            return self.cache[path]
        if path in self.active or len(self.active) >= _MAX_DEPTH:
            chain = " -> ".join(".".join(p) for p in (*self.active, path))
            raise self._fail(path, f"circular or too deep reference: {chain}")
        self.active.append(path)
        result = self._expand(path, value)
        self.active.pop()
        self.cache[path] = result
        return result

    def _lookup(self, path: tuple, name: str) -> tuple[object, bool]:
        """Return the referenced scalar and whether it came from a variable."""
        if name in self.variables:
            value, external = self.variables[name], True
        else:
            node: object = self.tree
            target = tuple(name.split("."))
            for key in target:
                if not isinstance(node, Mapping) or key not in node:
                    raise self._fail(path, f"unresolved variable ${{{name}}}")
                node = node[key]
            if isinstance(node, (Mapping, list)) or node is None:
                raise self._fail(path, f"${{{name}}} does not refer to a scalar value")
            value, external = self.leaf(target, node), False
            if target in self.from_variable:
                external = True
        if not isinstance(value, (str, int, float)):
            raise self._fail(path, f"variable ${{{name}}} is not a scalar")
        return value, external

    def _expand(self, path: tuple, value: object) -> object:
        if isinstance(value, Mapping):
            return {k: self._expand((*path, k), v) for k, v in value.items()}
        if isinstance(value, list):
            return [self._expand(path, item) for item in value]
        if not isinstance(value, str):
            return value
        whole = _TOKEN_RE.fullmatch(value)
        if whole and whole.group(1):
            result, external = self._lookup(path, whole.group(1))
            if external and isinstance(result, str) and self.active and self.active[-1] == path:
                self.from_variable.add(path)
            return result
        parts: list[str] = []
        end = 0
        for match in _TOKEN_RE.finditer(value):
            parts.append(value[end : match.start()])
            end = match.end()
            if match.group(1):
                parts.append(_scalar_text(self._lookup(path, match.group(1))[0]))
            elif match.group(0) == "$${":
                parts.append("${")
            else:
                raise self._fail(path, "malformed ${...} reference")
            if sum(map(len, parts)) > _MAX_LENGTH:
                raise self._fail(path, f"interpolated value exceeds {_MAX_LENGTH} characters")
        parts.append(value[end:])
        return "".join(parts)


def _is_number(value: object) -> bool:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    return isinstance(value, int) or math.isfinite(value)


def _parse(kind: str, text: str) -> object:
    """Parse a variable's string for a typed field, else return it unchanged."""
    if kind == "bool":
        return {"true": True, "false": False}.get(text.lower(), text)
    if kind in ("int", "float", "range") and _INT_RE.fullmatch(text):
        return int(text)
    if kind in ("float", "range"):
        try:
            number = float(text)
        except ValueError:
            return text
        return number if math.isfinite(number) else text
    return text


def _check_spec(path: str, spec: object) -> Mapping[str, object]:
    if not isinstance(spec, Mapping) or set(spec) - _SPEC_KEYS or spec.get("type") not in _TYPES:
        raise ConfigError(f"schema {path}: needs a 'type' of {sorted(_TYPES)} and only {sorted(_SPEC_KEYS)}")
    kind = spec["type"]
    if (kind == "enum") != ("choices" in spec) or (
        kind == "enum" and not (isinstance(spec["choices"], (list, tuple)) and spec["choices"])
    ):
        raise ConfigError(f"schema {path}: 'choices' is a non-empty list, required for and only for enum")
    bounds = [spec[key] for key in ("min", "max") if key in spec]
    if (bounds and kind not in ("int", "float", "range")) or (kind == "range" and not bounds):
        raise ConfigError(f"schema {path}: 'min'/'max' apply to numbers, and range needs one")
    if not all(map(_is_number, bounds)) or (len(bounds) == 2 and bounds[0] > bounds[1]):
        raise ConfigError(f"schema {path}: bounds must be finite numbers with min <= max")
    if not isinstance(spec.get("required", False), bool):
        raise ConfigError(f"schema {path}: 'required' must be a boolean")
    return spec


def _violation(path: str, spec: Mapping[str, object], value: object) -> SchemaViolation | None:
    kind = spec["type"]
    if kind == "enum":
        # Compare types too, so that True never matches the choice 1.
        if any(type(value) is type(choice) and value == choice for choice in spec["choices"]):
            return None
        allowed = ", ".join(map(repr, spec["choices"]))
        return SchemaViolation(path, "choice", f"must be one of {allowed}")
    valid = {
        "str": isinstance(value, str),
        "int": _is_number(value) and isinstance(value, int),
        "bool": isinstance(value, bool),
    }.get(kind, _is_number(value))
    if not valid:
        return SchemaViolation(path, "type", f"expected {kind}, got {type(value).__name__}")
    if "min" in spec and value < spec["min"]:
        return SchemaViolation(path, "range", f"must be >= {spec['min']}")
    if "max" in spec and value > spec["max"]:
        return SchemaViolation(path, "range", f"must be <= {spec['max']}")
    return None


def validate_schema(values: Mapping[str, object], schema: Mapping[str, object]) -> list[SchemaViolation]:
    """Return sorted violations of ``schema``; a ``None`` value counts as absent."""
    violations: list[SchemaViolation] = []
    for path, raw_spec in schema.items():
        spec = _check_spec(path, raw_spec)
        node: object = values
        for key in path.split("."):
            node = node.get(key) if isinstance(node, Mapping) else None
        if node is None:
            if spec.get("required", False):
                violations.append(SchemaViolation(path, "missing", "required key is missing"))
            continue
        found = _violation(path, spec, node)
        if found:
            violations.append(found)
    return sorted(violations)


def resolve_config(
    layers: Mapping[str, object],
    environment: str,
    *,
    overrides: Mapping[str, object] | None = None,
    variables: Mapping[str, object] | None = None,
    schema: Mapping[str, object] | None = None,
    validate: bool = True,
) -> ResolvedConfig:
    """Resolve ``environment`` from ``layers``.

    With ``validate=False`` the schema only drives the parsing of variables and
    violations are left to the caller.
    """
    chain = linearize(layers, environment)
    if overrides is not None:
        if any(layer.name == OVERRIDE_LAYER for layer in chain):
            raise ConfigError(f"layer name {OVERRIDE_LAYER!r} is reserved when overrides are given")
        extra = _make_layer(OVERRIDE_LAYER, {"extends": environment, "values": overrides})
        chain = (*chain, extra)

    merged: dict[str, object] = {}
    owners: dict[tuple, str] = {}
    for layer in chain:
        merge_layer(merged, layer.values, layer.name, owners)

    interpolator = _Interpolator(merged, variables or {}, owners)
    values: dict[str, object] = {}
    provenance: dict[str, str] = {}
    for path, raw in iter_leaves(merged):
        node = values
        for key in path[:-1]:
            node = node.setdefault(key, {})
        node[path[-1]] = interpolator.leaf(path, raw)
        provenance[".".join(path)] = owners[path]

    for dotted, raw_spec in (schema or {}).items():
        spec = _check_spec(dotted, raw_spec)
        path = tuple(dotted.split("."))
        if path in interpolator.from_variable:
            node = values
            for key in path[:-1]:
                node = node[key]
            if isinstance(node[path[-1]], str):  # list items are not typed
                node[path[-1]] = _parse(spec["type"], node[path[-1]])

    if schema and validate:
        violations = validate_schema(values, schema)
        if violations:
            raise SchemaValidationError(tuple(violations))
    return ResolvedConfig(environment, values, dict(sorted(provenance.items())), chain)
