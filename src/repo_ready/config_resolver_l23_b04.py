"""Resolve multi-environment configuration through layered inheritance.

Pure standard library.  A configuration is a set of :class:`Layer` objects,
each a nested mapping that may ``extends`` another layer by name, for
example ``base`` <- ``staging`` <- ``production``.  :func:`resolve_config`
follows the ``extends`` chain of an environment (raising
:class:`InheritanceCycleError` on a cycle), deep-merges the chain base first,
applies an optional override layer last and records, for every leaf key, the
dotted path and the name of the layer that set it.

Merging rules: mappings merge key by key; any other value (scalars and
lists) replaces what lower layers set, along with the provenance of any
subtree it replaces.

String values may reference variables as ``${NAME}``.  Interpolation fails
closed: every reference that is not supplied, and every malformed ``${``, is
reported together in one :class:`UnresolvedVariableError`.

:func:`validate_schema` checks resolved values against a mapping of dotted
path to :class:`FieldSpec` (types ``str``, ``int``, ``float``, ``bool`` and
``enum``, plus ``required`` and an inclusive ``minimum``/``maximum`` range).
Types are strict: ``"8080"`` is not an ``int`` and ``True`` is not a number.
"""

from __future__ import annotations

import copy
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field

__all__ = [
    "ConfigError",
    "FieldSpec",
    "InheritanceCycleError",
    "Layer",
    "ResolvedConfig",
    "SchemaViolation",
    "UnresolvedVariableError",
    "inheritance_chain",
    "interpolate",
    "lookup",
    "merge_layers",
    "resolve_config",
    "validate_schema",
]

FIELD_TYPES = frozenset({"str", "int", "float", "bool", "enum"})

_REFERENCE_RE = re.compile(r"\$\{([^{}]*)\}")
_NAME_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


class ConfigError(ValueError):
    """Invalid layer set: duplicate or unknown layer names."""


class InheritanceCycleError(ConfigError):
    """The ``extends`` chain loops; ``cycle`` lists it, e.g. ``(a, b, a)``."""

    def __init__(self, cycle: list[str]) -> None:
        self.cycle = tuple(cycle)
        super().__init__("inheritance cycle: " + " -> ".join(self.cycle))


class UnresolvedVariableError(ConfigError):
    """Interpolation failed; ``missing`` holds sorted ``(path, reference)`` pairs."""

    def __init__(self, missing: list[tuple[str, str]]) -> None:
        self.missing = tuple(sorted(set(missing)))
        details = ", ".join(f"{path}: {reference}" for path, reference in self.missing)
        super().__init__(f"unresolved variables: {details}")


@dataclass(frozen=True)
class Layer:
    """One named configuration layer, optionally inheriting from ``extends``."""

    name: str
    values: Mapping[str, object]
    extends: str | None = None


@dataclass(frozen=True)
class FieldSpec:
    """Schema entry for one dotted key path.

    ``choices`` lists the allowed values of an ``enum``; ``minimum`` and
    ``maximum`` bound ``int`` and ``float`` values inclusively.
    """

    type: str
    required: bool = False
    choices: tuple[object, ...] = ()
    minimum: float | None = None
    maximum: float | None = None

    def __post_init__(self) -> None:
        if self.type not in FIELD_TYPES:
            raise ValueError(f"unknown field type {self.type!r}")
        if self.type == "enum" and not self.choices:
            raise ValueError("enum fields need choices")


@dataclass(frozen=True)
class SchemaViolation:
    """One schema failure; ``code`` is ``required``, ``type``, ``enum`` or ``range``."""

    path: str
    code: str
    message: str


@dataclass(frozen=True)
class ResolvedConfig:
    """Outcome of :func:`resolve_config`.

    ``chain`` lists the applied layer names base first, ``raw`` holds the
    merged values before interpolation, ``values`` after it, and
    ``provenance`` maps each leaf's dotted path to the layer that set it.
    """

    environment: str
    chain: tuple[str, ...]
    raw: dict[str, object]
    values: dict[str, object]
    provenance: dict[str, str] = field(default_factory=dict)


def _index(layers: Iterable[Layer]) -> dict[str, Layer]:
    by_name: dict[str, Layer] = {}
    for layer in layers:
        if layer.name in by_name:
            raise ConfigError(f"duplicate layer {layer.name!r}")
        by_name[layer.name] = layer
    return by_name


def inheritance_chain(layers: Iterable[Layer], environment: str) -> list[Layer]:
    """Return the layers ``environment`` inherits from, base first.

    Raises :class:`InheritanceCycleError` when the ``extends`` chain loops
    and :class:`ConfigError` for duplicate or unknown layer names.
    """
    by_name = _index(layers)
    chain: list[Layer] = []
    positions: dict[str, int] = {}
    current: str | None = environment
    while current is not None:
        if current in positions:
            raise InheritanceCycleError([layer.name for layer in chain[positions[current]:]] + [current])
        layer = by_name.get(current)
        if layer is None:
            extended_by = f" (extended by {chain[-1].name!r})" if chain else ""
            raise ConfigError(f"unknown layer {current!r}{extended_by}")
        positions[current] = len(chain)
        chain.append(layer)
        current = layer.extends
    return chain[::-1]


def _forget(provenance: dict[str, str], path: str) -> None:
    """Drop provenance for ``path`` and every key below it."""
    for key in [k for k in provenance if k == path or k.startswith(path + ".")]:
        del provenance[key]


def _merge_into(
    target: dict[str, object],
    source: Mapping[str, object],
    layer: str,
    provenance: dict[str, str],
    prefix: str,
) -> None:
    for key, value in source.items():
        path = f"{prefix}{key}"
        if isinstance(value, Mapping):
            current = target.get(key)
            if not isinstance(current, dict):
                _forget(provenance, path)
                current = target[key] = {}
            _merge_into(current, value, layer, provenance, path + ".")
        else:
            _forget(provenance, path)
            target[key] = copy.deepcopy(value)
            provenance[path] = layer


def merge_layers(layers: Iterable[Layer]) -> tuple[dict[str, object], dict[str, str]]:
    """Deep-merge ``layers`` in order; return ``(values, provenance)``."""
    values: dict[str, object] = {}
    provenance: dict[str, str] = {}
    for layer in layers:
        _merge_into(values, layer.values, layer.name, provenance, "")
    return values, provenance


def _interpolate_string(
    text: str, path: str, variables: Mapping[str, object], missing: list[tuple[str, str]]
) -> str:
    def substitute(match: re.Match[str]) -> str:
        name = match.group(1)
        if _NAME_RE.match(name) and name in variables:
            return str(variables[name])
        missing.append((path, match.group(0)))
        return match.group(0)

    if "${" in _REFERENCE_RE.sub("", text):
        missing.append((path, text))
    return _REFERENCE_RE.sub(substitute, text)


def _interpolate_value(
    value: object, path: str, variables: Mapping[str, object], missing: list[tuple[str, str]]
) -> object:
    if isinstance(value, str):
        return _interpolate_string(value, path, variables, missing)
    if isinstance(value, Mapping):
        return {
            key: _interpolate_value(item, f"{path}.{key}" if path else str(key), variables, missing)
            for key, item in value.items()
        }
    if isinstance(value, list):
        return [_interpolate_value(item, f"{path}[{index}]", variables, missing) for index, item in enumerate(value)]
    return value


def interpolate(values: Mapping[str, object], variables: Mapping[str, object]) -> dict[str, object]:
    """Return a copy of ``values`` with every ``${NAME}`` substituted.

    Raises :class:`UnresolvedVariableError` listing every reference that
    ``variables`` does not supply and every malformed ``${``.
    """
    missing: list[tuple[str, str]] = []
    result = _interpolate_value(values, "", variables, missing)
    if missing:
        raise UnresolvedVariableError(missing)
    return result


def resolve_config(
    layers: Iterable[Layer],
    environment: str,
    override: Layer | None = None,
    variables: Mapping[str, object] | None = None,
) -> ResolvedConfig:
    """Resolve ``environment``: base -> ... -> environment -> ``override``.

    The override's own ``extends`` is ignored; it always applies last.
    """
    chain = inheritance_chain(layers, environment)
    if override is not None:
        chain.append(override)
    raw, provenance = merge_layers(chain)
    return ResolvedConfig(
        environment=environment,
        chain=tuple(layer.name for layer in chain),
        raw=raw,
        values=interpolate(raw, variables or {}),
        provenance=dict(sorted(provenance.items())),
    )


def lookup(values: Mapping[str, object], path: str) -> tuple[bool, object]:
    """Return ``(found, value)`` for the dotted ``path`` in ``values``."""
    current: object = values
    for part in path.split("."):
        if not isinstance(current, Mapping) or part not in current:
            return False, None
        current = current[part]
    return True, current


def _type_error(spec: FieldSpec, value: object) -> str | None:
    if spec.type == "enum":
        return None if value in spec.choices else f"must be one of {list(spec.choices)!r}"
    if spec.type == "bool":
        ok = isinstance(value, bool)
    elif spec.type == "int":
        ok = isinstance(value, int) and not isinstance(value, bool)
    elif spec.type == "float":
        ok = isinstance(value, (int, float)) and not isinstance(value, bool)
    else:
        ok = isinstance(value, str)
    return None if ok else f"expected {spec.type}, got {type(value).__name__}"


def _field_violations(path: str, spec: FieldSpec, value: object) -> list[SchemaViolation]:
    problem = _type_error(spec, value)
    if problem is not None:
        return [SchemaViolation(path, "enum" if spec.type == "enum" else "type", problem)]
    if spec.type in ("int", "float"):
        if spec.minimum is not None and value < spec.minimum:
            return [SchemaViolation(path, "range", f"{value} is below minimum {spec.minimum}")]
        if spec.maximum is not None and value > spec.maximum:
            return [SchemaViolation(path, "range", f"{value} is above maximum {spec.maximum}")]
    return []


def validate_schema(values: Mapping[str, object], schema: Mapping[str, FieldSpec]) -> list[SchemaViolation]:
    """Return violations of ``schema`` in ``values``, sorted by path then code.

    Absent optional keys are skipped; absent required keys are ``required``
    violations.
    """
    violations: list[SchemaViolation] = []
    for path, spec in schema.items():
        found, value = lookup(values, path)
        if not found:
            if spec.required:
                violations.append(SchemaViolation(path, "required", "required key is missing"))
            continue
        violations.extend(_field_violations(path, spec, value))
    return sorted(violations, key=lambda v: (v.path, v.code))
