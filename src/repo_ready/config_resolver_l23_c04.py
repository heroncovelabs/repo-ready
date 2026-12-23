"""Resolve multi-environment configuration through layered inheritance.

A configuration is a set of named ``Layer`` objects. Each layer may name a
``parent`` it extends, so a typical chain is ``base -> environment -> override``.
``merge_layers(layers, target)`` walks the ``parent`` links from ``target`` up
to the root (rejecting cycles and unknown parents), then deep-merges the chain
root-first: nested mappings merge key by key, any other value (scalars and
lists) replaces what an earlier layer set. Every leaf keeps the name of the
layer that set it, keyed by its exact dotted path (``database.pool.size``).

``interpolate(config, variables)`` expands ``${VAR}`` references in string
values and fails closed: unknown, malformed or unterminated references raise
``InterpolationError`` listing every problem. A value that is exactly one
reference takes the variable's value as-is, so typed values survive.

``validate_config(config, schema)`` checks leaves against ``FieldSpec`` rules
(``str``, ``int``, ``float``, ``bool`` and ``enum`` types, ``minimum`` /
``maximum`` ranges and ``required``) and returns sorted ``SchemaIssue`` items.
Only the Python standard library is used and all output is deterministic.
"""

from __future__ import annotations

import re
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field
from typing import Any

__all__ = [
    "ConfigError",
    "ConfigCycleError",
    "FieldSpec",
    "InterpolationError",
    "InterpolationIssue",
    "Layer",
    "ResolvedConfig",
    "SchemaIssue",
    "flatten",
    "interpolate",
    "merge_layers",
    "resolve",
    "resolve_chain",
    "validate_config",
]

FIELD_TYPES = frozenset({"bool", "enum", "float", "int", "str"})
_IDENTIFIER = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
# ``${`` followed by the name; an empty ``close`` group marks an unterminated reference.
_REFERENCE = re.compile(r"\$\{(?P<name>[^}]*)(?P<close>\}?)")


class ConfigError(ValueError):
    """Raised for structurally invalid layers or chains."""


class ConfigCycleError(ConfigError):
    """Raised when ``parent`` links loop back on themselves."""

    def __init__(self, cycle: tuple[str, ...]) -> None:
        self.cycle = cycle
        super().__init__("inheritance cycle: " + " -> ".join(cycle))


@dataclass(frozen=True)
class InterpolationIssue:
    path: str
    reference: str
    reason: str  # "unresolved", "invalid-name" or "unterminated"


class InterpolationError(ConfigError):
    """Raised when any ``${VAR}`` reference cannot be expanded."""

    def __init__(self, issues: list[InterpolationIssue]) -> None:
        self.issues = sorted(issues, key=lambda issue: (issue.path, issue.reference, issue.reason))
        details = "; ".join(f"{issue.path}: {issue.reason} ${{{issue.reference}}}" for issue in self.issues)
        super().__init__(f"interpolation failed: {details}")


@dataclass(frozen=True)
class Layer:
    name: str
    values: Mapping[str, Any]
    parent: str | None = None


@dataclass(frozen=True)
class ResolvedConfig:
    """Merged values plus the layer that set each leaf, keyed by dotted path."""

    chain: tuple[str, ...]
    values: dict[str, Any]
    provenance: dict[str, str] = field(default_factory=dict)

    def leaves(self) -> dict[str, Any]:
        return dict(flatten(self.values))


@dataclass(frozen=True)
class FieldSpec:
    type: str
    required: bool = False
    choices: tuple[Any, ...] = ()
    minimum: float | None = None
    maximum: float | None = None

    def __post_init__(self) -> None:
        if self.type not in FIELD_TYPES:
            raise ConfigError(f"unknown field type {self.type!r}")
        if (self.type == "enum") != bool(self.choices):
            raise ConfigError("choices are required for enum fields and only allowed there")
        if self.type not in ("int", "float") and (self.minimum is not None or self.maximum is not None):
            raise ConfigError(f"range bounds are not allowed for {self.type} fields")


@dataclass(frozen=True)
class SchemaIssue:
    path: str
    code: str  # "missing-required", "type", "enum" or "range"
    message: str
    layer: str | None = None


def flatten(values: Mapping[str, Any], prefix: str = "") -> Iterator[tuple[str, Any]]:
    """Yield ``(dotted_path, leaf)`` pairs in sorted key order."""
    for key in sorted(values):
        path = f"{prefix}{key}"
        value = values[key]
        if isinstance(value, Mapping):
            yield from flatten(value, f"{path}.")
        else:
            yield path, value


def resolve_chain(layers: Mapping[str, Layer], target: str) -> tuple[str, ...]:
    """Return layer names from the root down to ``target``."""
    chain: list[str] = []
    name: str | None = target
    while name is not None:
        if name in chain:
            raise ConfigCycleError(tuple(chain[chain.index(name) :]) + (name,))
        if name not in layers:
            referrer = f" (parent of {chain[-1]!r})" if chain else ""
            raise ConfigError(f"unknown layer {name!r}{referrer}")
        chain.append(name)
        name = layers[name].parent
    return tuple(reversed(chain))


def merge_layers(layers: Mapping[str, Layer], target: str) -> ResolvedConfig:
    """Deep-merge the inheritance chain of ``target`` and track provenance."""
    chain = resolve_chain(layers, target)
    values: dict[str, Any] = {}
    provenance: dict[str, str] = {}
    for name in chain:
        _merge_into(values, layers[name].values, name, "", provenance)
    return ResolvedConfig(chain=chain, values=values, provenance=dict(sorted(provenance.items())))


def _merge_into(dest: dict[str, Any], source: Mapping[str, Any], layer: str, prefix: str, provenance: dict[str, str]) -> None:
    for key, value in source.items():
        if not isinstance(key, str) or not key or "." in key:
            raise ConfigError(f"layer {layer!r}: invalid key {key!r} under {prefix or '<root>'!r}")
        path = f"{prefix}{key}"
        if isinstance(value, Mapping) and isinstance(dest.get(key), dict):
            _merge_into(dest[key], value, layer, f"{path}.", provenance)
            continue
        for stale in [p for p in provenance if p == path or p.startswith(f"{path}.")]:
            del provenance[stale]
        if isinstance(value, Mapping):
            dest[key] = {}
            _merge_into(dest[key], value, layer, f"{path}.", provenance)
        else:
            dest[key] = value
            provenance[path] = layer


def interpolate(config: ResolvedConfig, variables: Mapping[str, Any]) -> ResolvedConfig:
    """Expand ``${VAR}`` references, raising ``InterpolationError`` on any failure."""
    issues: list[InterpolationIssue] = []
    values = _interpolate_tree(config.values, variables, "", issues)
    if issues:
        raise InterpolationError(issues)
    return ResolvedConfig(chain=config.chain, values=values, provenance=dict(config.provenance))


def _interpolate_tree(values: Any, variables: Mapping[str, Any], path: str, issues: list[InterpolationIssue]) -> Any:
    if isinstance(values, Mapping):
        return {key: _interpolate_tree(value, variables, f"{path}.{key}" if path else key, issues) for key, value in values.items()}
    if isinstance(values, list):
        return [_interpolate_tree(item, variables, f"{path}[{index}]", issues) for index, item in enumerate(values)]
    if not isinstance(values, str):
        return values

    def substitute(match: re.Match[str]) -> str:
        name = match.group("name")
        if not match.group("close"):
            issues.append(InterpolationIssue(path, name, "unterminated"))
        elif not _IDENTIFIER.match(name):
            issues.append(InterpolationIssue(path, name, "invalid-name"))
        elif name not in variables:
            issues.append(InterpolationIssue(path, name, "unresolved"))
        else:
            return str(variables[name])
        return match.group(0)

    whole = _REFERENCE.fullmatch(values)
    if whole and whole.group("close") and _IDENTIFIER.match(whole.group("name")) and whole.group("name") in variables:
        return variables[whole.group("name")]
    return _REFERENCE.sub(substitute, values)


def resolve(layers: Mapping[str, Layer], target: str, variables: Mapping[str, Any] | None = None) -> ResolvedConfig:
    """Merge the chain of ``target`` and expand its ``${VAR}`` references."""
    return interpolate(merge_layers(layers, target), variables or {})


def validate_config(config: ResolvedConfig, schema: Mapping[str, FieldSpec]) -> list[SchemaIssue]:
    """Check leaves against ``schema`` (dotted path -> spec); return sorted issues."""
    leaves = config.leaves()
    issues: list[SchemaIssue] = []
    for path, spec in schema.items():
        if path not in leaves:
            if spec.required:
                issues.append(SchemaIssue(path, "missing-required", "required key is not set"))
            continue
        issue = _check_value(spec, leaves[path])
        if issue:
            code, message = issue
            issues.append(SchemaIssue(path, code, message, config.provenance.get(path)))
    return sorted(issues, key=lambda issue: (issue.path, issue.code))


def _check_value(spec: FieldSpec, value: Any) -> tuple[str, str] | None:
    if spec.type == "enum":
        return None if value in spec.choices else ("enum", f"{value!r} is not one of {list(spec.choices)!r}")
    # bool is a subclass of int, so it never satisfies the numeric types.
    accepted: dict[str, tuple[type, ...]] = {"str": (str,), "int": (int,), "float": (int, float), "bool": (bool,)}
    if not isinstance(value, accepted[spec.type]) or (spec.type in ("int", "float") and isinstance(value, bool)):
        return "type", f"expected {spec.type}, got {type(value).__name__}"
    if spec.minimum is not None and value < spec.minimum:
        return "range", f"{value!r} is below minimum {spec.minimum!r}"
    if spec.maximum is not None and value > spec.maximum:
        return "range", f"{value!r} is above maximum {spec.maximum!r}"
    return None
