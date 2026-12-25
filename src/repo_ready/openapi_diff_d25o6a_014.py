"""Compare two OpenAPI 3.x spec subsets and classify API changes.

Compared, per ``paths`` entry and HTTP method:

* removed paths and removed operations: breaking; added ones: non-breaking;
* parameters keyed by ``(in, name)``: removed or newly required parameters are
  breaking, a new optional parameter is non-breaking;
* request body ``application/json`` schema: a newly required field (or an
  optional field that became required) is breaking, an additive optional field
  is non-breaking, a removed field is non-breaking, and enum narrowing is
  breaking;
* response status codes: removed is breaking, added is non-breaking;
* response ``application/json`` schema: removed properties and enum narrowing
  are breaking, additive properties are non-breaking.

Nested object properties and array ``items`` are compared recursively.
Results are :class:`Change` records sorted deterministically, plus the
``has_breaking_changes`` gate verdict.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

HTTP_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")

BREAKING = "breaking"
NON_BREAKING = "non-breaking"

_MAX_DEPTH = 64


@dataclass(frozen=True)
class Change:
    """One detected difference between base and candidate specs."""

    severity: str
    kind: str
    path: str
    method: str
    location: str
    message: str


@dataclass(frozen=True)
class DiffResult:
    """Sorted change records plus the breaking-change gate verdict."""

    changes: tuple[Change, ...]
    has_breaking_changes: bool


def compare_openapi_specs(base: Mapping, candidate: Mapping) -> DiffResult:
    """Compare ``base`` to ``candidate`` and return classified changes.

    Both arguments must be mappings (parsed OpenAPI documents). Malformed
    sections raise ``ValueError``; a non-mapping spec raises ``TypeError``.
    """
    if not isinstance(base, Mapping):
        raise TypeError("base spec must be a mapping")
    if not isinstance(candidate, Mapping):
        raise TypeError("candidate spec must be a mapping")

    old_paths = _paths_of(base, "base")
    new_paths = _paths_of(candidate, "candidate")
    out: list[Change] = []

    for path in sorted(set(old_paths) | set(new_paths)):
        # Validate both sides' path items even when the path exists on one side only.
        old_ops = _operations_of(old_paths[path], "base", path) if path in old_paths else None
        new_ops = _operations_of(new_paths[path], "candidate", path) if path in new_paths else None
        if new_ops is None:
            out.append(Change(BREAKING, "path_removed", path, "", "paths", f"path '{path}' removed"))
            continue
        if old_ops is None:
            out.append(Change(NON_BREAKING, "path_added", path, "", "paths", f"path '{path}' added"))
            continue
        for method in sorted(set(old_ops) | set(new_ops), key=HTTP_METHODS.index):
            if method not in new_ops:
                out.append(Change(BREAKING, "operation_removed", path, method, "operation",
                                  f"operation {method.upper()} removed"))
            elif method not in old_ops:
                out.append(Change(NON_BREAKING, "operation_added", path, method, "operation",
                                  f"operation {method.upper()} added"))
            else:
                _compare_operation(old_ops[method], new_ops[method], path, method, out)

    changes = tuple(sorted(out, key=_sort_key))
    has_breaking = any(change.severity == BREAKING for change in changes)
    return DiffResult(changes=changes, has_breaking_changes=has_breaking)


def _sort_key(change: Change) -> tuple[str, str, str, str, str]:
    return (change.path, change.method, change.location, change.kind, change.message)


def _paths_of(spec: Mapping, name: str) -> Mapping:
    paths = spec.get("paths", {})
    if paths is None:
        return {}
    if not isinstance(paths, Mapping):
        raise ValueError(f"{name}: 'paths' must be a mapping")
    return paths


def _operations_of(path_item: object, name: str, path: str) -> dict[str, Mapping]:
    if not isinstance(path_item, Mapping):
        raise ValueError(f"{name}: path '{path}' must be a mapping")
    operations: dict[str, Mapping] = {}
    for method in HTTP_METHODS:
        if method in path_item:
            op = path_item[method]
            if not isinstance(op, Mapping):
                raise ValueError(
                    f"{name}: operation {method.upper()} {path} must be a mapping"
                )
            operations[method] = op
    return operations


def _parameters_of(operation: Mapping) -> dict[tuple[str, str], bool]:
    """Return ``{(location, name): required}`` for an operation's parameters."""
    params = operation.get("parameters", []) or []
    if not isinstance(params, (list, tuple)):
        raise ValueError("'parameters' must be a list")
    result: dict[tuple[str, str], bool] = {}
    for param in params:
        if not isinstance(param, Mapping):
            raise ValueError("each parameter must be a mapping")
        pname = param.get("name")
        loc = param.get("in")
        if not isinstance(pname, str) or not isinstance(loc, str):
            raise ValueError("parameter requires string 'name' and 'in'")
        result[(loc, pname)] = bool(param.get("required", False))
    return result


def _json_schema(media_holder: object) -> Mapping | None:
    """Return the ``application/json`` schema under a content holder, if any."""
    if not isinstance(media_holder, Mapping):
        return None
    content = media_holder.get("content", {})
    if not isinstance(content, Mapping):
        return None
    media = content.get("application/json")
    if not isinstance(media, Mapping):
        return None
    schema = media.get("schema")
    return schema if isinstance(schema, Mapping) else None


def _compare_operation(
    old_op: Mapping, new_op: Mapping, path: str, method: str, out: list[Change]
) -> None:
    _compare_parameters(old_op, new_op, path, method, out)
    _compare_request_body(old_op, new_op, path, method, out)
    _compare_responses(old_op, new_op, path, method, out)


def _compare_parameters(
    old_op: Mapping, new_op: Mapping, path: str, method: str, out: list[Change]
) -> None:
    old_params = _parameters_of(old_op)
    new_params = _parameters_of(new_op)
    for key in sorted(set(old_params) | set(new_params)):
        loc, pname = key
        location = f"parameters.{loc}.{pname}"
        if key not in new_params:
            out.append(Change(BREAKING, "parameter_removed", path, method, location,
                              f"parameter '{pname}' ({loc}) removed"))
        elif key not in old_params:
            if new_params[key]:
                out.append(Change(BREAKING, "parameter_required_added", path, method,
                                  location, f"required parameter '{pname}' ({loc}) added"))
            else:
                out.append(Change(NON_BREAKING, "parameter_added", path, method, location,
                                  f"optional parameter '{pname}' ({loc}) added"))
        elif new_params[key] and not old_params[key]:
            out.append(Change(BREAKING, "parameter_became_required", path, method, location,
                              f"parameter '{pname}' ({loc}) became required"))


def _compare_request_body(
    old_op: Mapping, new_op: Mapping, path: str, method: str, out: list[Change]
) -> None:
    old_schema = _json_schema(old_op.get("requestBody"))
    new_schema = _json_schema(new_op.get("requestBody"))
    if old_schema is None and new_schema is None:
        return
    if old_schema is None:
        out.append(Change(NON_BREAKING, "request_body_added", path, method, "requestBody",
                          "request body added"))
        return
    if new_schema is None:
        out.append(Change(BREAKING, "request_body_removed", path, method, "requestBody",
                          "request body removed"))
        return
    _compare_schema(old_schema, new_schema, "requestBody", path, method, "request", out, 0)


def _compare_responses(
    old_op: Mapping, new_op: Mapping, path: str, method: str, out: list[Change]
) -> None:
    old_responses = _responses_of(old_op)
    new_responses = _responses_of(new_op)
    for status in sorted(set(old_responses) | set(new_responses)):
        location = f"responses.{status}"
        if status not in new_responses:
            out.append(Change(BREAKING, "response_status_removed", path, method, location,
                              f"response status {status} removed"))
        elif status not in old_responses:
            out.append(Change(NON_BREAKING, "response_status_added", path, method, location,
                              f"response status {status} added"))
        else:
            old_schema = old_responses[status]
            new_schema = new_responses[status]
            if old_schema is not None and new_schema is not None:
                _compare_schema(old_schema, new_schema, location, path, method,
                                "response", out, 0)


def _responses_of(operation: Mapping) -> dict[str, Mapping | None]:
    """Map each status code to its ``application/json`` schema (or None)."""
    responses = operation.get("responses", {}) or {}
    if not isinstance(responses, Mapping):
        raise ValueError("'responses' must be a mapping")
    return {str(status): _json_schema(response) for status, response in responses.items()}


def _enum_of(schema: Mapping) -> frozenset | None:
    values = schema.get("enum")
    if not isinstance(values, (list, tuple)):
        return None
    return frozenset(repr(value) for value in values)


def _properties_of(schema: Mapping) -> dict[str, Mapping]:
    props = schema.get("properties", {})
    if not isinstance(props, Mapping):
        return {}
    return {str(name): value for name, value in props.items() if isinstance(value, Mapping)}


def _required_of(schema: Mapping) -> set[str]:
    required = schema.get("required", [])
    if not isinstance(required, (list, tuple)):
        return set()
    return {name for name in required if isinstance(name, str)}


def _compare_schema(
    old: Mapping,
    new: Mapping,
    location: str,
    path: str,
    method: str,
    direction: str,
    out: list[Change],
    depth: int,
) -> None:
    """Recursively diff two schemas. ``direction`` is 'request' or 'response'."""
    if depth > _MAX_DEPTH:
        raise ValueError("schema nesting exceeds maximum depth")

    old_enum = _enum_of(old)
    new_enum = _enum_of(new)
    # Narrowing: a value accepted before is no longer accepted.
    if old_enum is not None and new_enum is not None and not old_enum <= new_enum:
        out.append(Change(BREAKING, "enum_narrowed", path, method, location,
                          f"enum at '{location}' narrowed"))

    old_props = _properties_of(old)
    new_props = _properties_of(new)
    old_required = _required_of(old)
    new_required = _required_of(new)

    for name in sorted(old_props):
        child = f"{location}.{name}"
        if name not in new_props:
            if direction == "response":
                out.append(Change(BREAKING, "response_property_removed", path, method, child,
                                  f"response property '{name}' removed"))
            else:
                out.append(Change(NON_BREAKING, "request_field_removed", path, method, child,
                                  f"request field '{name}' removed"))
            continue
        _compare_schema(old_props[name], new_props[name], child, path, method,
                        direction, out, depth + 1)

    for name in sorted(new_props):
        if name in old_props:
            continue
        child = f"{location}.{name}"
        if direction == "response":
            out.append(Change(NON_BREAKING, "response_property_added", path, method, child,
                              f"response property '{name}' added"))
        elif name in new_required:
            out.append(Change(BREAKING, "request_field_required_added", path, method, child,
                              f"required request field '{name}' added"))
        else:
            out.append(Change(NON_BREAKING, "request_field_optional_added", path, method, child,
                              f"optional request field '{name}' added"))

    if direction == "request":
        for name in sorted((new_required - old_required) & set(old_props)):
            out.append(Change(BREAKING, "request_field_became_required", path, method,
                              f"{location}.{name}",
                              f"request field '{name}' became required"))

    old_items = old.get("items")
    new_items = new.get("items")
    if isinstance(old_items, Mapping) and isinstance(new_items, Mapping):
        _compare_schema(old_items, new_items, f"{location}[]", path, method,
                        direction, out, depth + 1)
