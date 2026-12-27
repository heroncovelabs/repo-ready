"""Compare two OpenAPI 3.x spec subsets and classify changes as breaking or not.

Only the subset of the OpenAPI document model needed for compatibility checks
is read: ``paths`` -> HTTP method operations -> ``parameters`` (name/in/required),
``requestBody`` JSON schemas, and ``responses`` keyed by status code with JSON
schemas.  Schemas are compared recursively through ``properties``, ``items``,
``enum`` and ``required``.

Classification rules (base -> candidate):

* removed path, removed operation, removed response status: breaking
* new required parameter, or an existing parameter becoming required: breaking
* new required request body field, or an optional field becoming required: breaking
* removed request body field that was required: breaking (clients may omit
  nothing they used to send, but the server no longer accepts it)
* narrowed enum (values removed from an enum): breaking
* removed response property: breaking
* added optional request/response fields, new paths, new operations, new
  responses, new optional parameters, widened enums: non-breaking

Output is deterministic: changes are sorted by ``(path, method, kind, location)``.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

HTTP_METHODS = ("delete", "get", "head", "options", "patch", "post", "put", "trace")

BREAKING = "breaking"
NON_BREAKING = "non-breaking"


@dataclass(frozen=True)
class ChangeRecord:
    """One detected difference between base and candidate specs."""

    severity: str
    kind: str
    path: str
    method: str
    location: str
    detail: str

    @property
    def breaking(self) -> bool:
        return self.severity == BREAKING

    def sort_key(self) -> tuple[str, str, str, str, str]:
        return (self.path, self.method, self.kind, self.location, self.detail)


@dataclass(frozen=True)
class DiffReport:
    """Sorted change records plus the gate verdict."""

    changes: tuple[ChangeRecord, ...]

    @property
    def has_breaking_changes(self) -> bool:
        return any(change.breaking for change in self.changes)

    @property
    def breaking_changes(self) -> tuple[ChangeRecord, ...]:
        return tuple(change for change in self.changes if change.breaking)

    @property
    def non_breaking_changes(self) -> tuple[ChangeRecord, ...]:
        return tuple(change for change in self.changes if not change.breaking)


def compare_openapi(base: Mapping[str, Any], candidate: Mapping[str, Any]) -> DiffReport:
    """Compare two OpenAPI document dicts and return a :class:`DiffReport`.

    Raises ``TypeError`` when either argument is not a mapping and
    ``ValueError`` when ``paths`` is present but malformed.
    """
    base_paths = _paths_of(base, "base")
    cand_paths = _paths_of(candidate, "candidate")
    changes: list[ChangeRecord] = []

    for path in sorted(set(base_paths) | set(cand_paths)):
        if path not in cand_paths:
            changes.append(_rec(BREAKING, "path.removed", path, "", "path", "removed"))
            continue
        if path not in base_paths:
            changes.append(_rec(NON_BREAKING, "path.added", path, "", "path", "added"))
            continue
        changes.extend(_compare_path(path, base_paths[path], cand_paths[path]))

    changes.sort(key=ChangeRecord.sort_key)
    return DiffReport(changes=tuple(changes))


def _paths_of(spec: Mapping[str, Any], label: str) -> Mapping[str, Any]:
    if not isinstance(spec, Mapping):
        raise TypeError(f"{label} spec must be a mapping")
    paths = spec.get("paths", {})
    if paths is None:
        paths = {}
    if not isinstance(paths, Mapping):
        raise ValueError(f"{label} 'paths' must be a mapping")
    return paths


def _rec(
    severity: str,
    kind: str,
    path: str,
    method: str,
    location: str,
    detail: str,
) -> ChangeRecord:
    return ChangeRecord(severity, kind, path, method, location, detail)


def _operations(path_item: Any, path: str) -> dict[str, Mapping[str, Any]]:
    if not isinstance(path_item, Mapping):
        raise ValueError(f"path item for {path!r} must be a mapping")
    ops: dict[str, Mapping[str, Any]] = {}
    for method in HTTP_METHODS:
        if method in path_item:
            op = path_item[method]
            if not isinstance(op, Mapping):
                raise ValueError(f"operation {method.upper()} {path} must be a mapping")
            ops[method] = op
    return ops


def _compare_path(path: str, base_item: Any, cand_item: Any) -> list[ChangeRecord]:
    base_ops = _operations(base_item, path)
    cand_ops = _operations(cand_item, path)
    changes: list[ChangeRecord] = []
    for method in sorted(set(base_ops) | set(cand_ops)):
        if method not in cand_ops:
            changes.append(_rec(BREAKING, "operation.removed", path, method, "operation", "removed"))
            continue
        if method not in base_ops:
            changes.append(_rec(NON_BREAKING, "operation.added", path, method, "operation", "added"))
            continue
        changes.extend(_compare_operation(path, method, base_ops[method], cand_ops[method]))
    return changes



def _compare_operation(
    path: str, method: str, base_op: Mapping[str, Any], cand_op: Mapping[str, Any]
) -> list[ChangeRecord]:
    changes: list[ChangeRecord] = []
    changes.extend(_compare_parameters(path, method, base_op, cand_op))
    changes.extend(_compare_request_body(path, method, base_op, cand_op))
    changes.extend(_compare_responses(path, method, base_op, cand_op))
    return changes


def _parameters(op: Mapping[str, Any], path: str, method: str) -> dict[tuple[str, str], Mapping[str, Any]]:
    raw = op.get("parameters", []) or []
    if not isinstance(raw, list):
        raise ValueError(f"parameters of {method.upper()} {path} must be a list")
    params: dict[tuple[str, str], Mapping[str, Any]] = {}
    for item in raw:
        if not isinstance(item, Mapping):
            raise ValueError(f"parameter of {method.upper()} {path} must be a mapping")
        name = item.get("name")
        location = item.get("in")
        if not isinstance(name, str) or not isinstance(location, str):
            raise ValueError(f"parameter of {method.upper()} {path} needs string name and in")
        params[(location, name)] = item
    return params


def _compare_parameters(
    path: str, method: str, base_op: Mapping[str, Any], cand_op: Mapping[str, Any]
) -> list[ChangeRecord]:
    base_params = _parameters(base_op, path, method)
    cand_params = _parameters(cand_op, path, method)
    changes: list[ChangeRecord] = []
    for key in sorted(set(base_params) | set(cand_params)):
        location = f"param:{key[0]}:{key[1]}"
        in_base = key in base_params
        in_cand = key in cand_params
        if in_base and not in_cand:
            if base_params[key].get("required") is True:
                changes.append(_rec(BREAKING, "parameter.removed", path, method, location, "required parameter removed"))
            else:
                changes.append(_rec(NON_BREAKING, "parameter.removed", path, method, location, "optional parameter removed"))
            continue
        if in_cand and not in_base:
            if cand_params[key].get("required") is True:
                changes.append(_rec(BREAKING, "parameter.required_added", path, method, location, "new required parameter"))
            else:
                changes.append(_rec(NON_BREAKING, "parameter.added", path, method, location, "new optional parameter"))
            continue
        was_required = base_params[key].get("required") is True
        now_required = cand_params[key].get("required") is True
        if now_required and not was_required:
            changes.append(_rec(BREAKING, "parameter.became_required", path, method, location, "parameter became required"))
        elif was_required and not now_required:
            changes.append(_rec(NON_BREAKING, "parameter.became_optional", path, method, location, "parameter became optional"))
        changes.extend(
            _compare_schema(
                path, method, location,
                _param_schema(base_params[key]), _param_schema(cand_params[key]),
                direction="request",
            )
        )
    return changes


def _param_schema(param: Mapping[str, Any]) -> Any:
    schema = param.get("schema")
    return schema if isinstance(schema, Mapping) else {}


def _json_schema(container: Any, label: str) -> Mapping[str, Any]:
    """Return the application/json schema of a requestBody/response, or {}."""
    if not isinstance(container, Mapping):
        return {}
    content = container.get("content")
    if not isinstance(content, Mapping):
        return {}
    media = content.get("application/json")
    if not isinstance(media, Mapping):
        return {}
    schema = media.get("schema")
    return schema if isinstance(schema, Mapping) else {}


def _compare_request_body(
    path: str, method: str, base_op: Mapping[str, Any], cand_op: Mapping[str, Any]
) -> list[ChangeRecord]:
    base_schema = _json_schema(base_op.get("requestBody"), "requestBody")
    cand_schema = _json_schema(cand_op.get("requestBody"), "requestBody")
    return _compare_schema(path, method, "requestBody", base_schema, cand_schema, direction="request")


def _compare_responses(
    path: str, method: str, base_op: Mapping[str, Any], cand_op: Mapping[str, Any]
) -> list[ChangeRecord]:
    base_resp = _responses(base_op, path, method)
    cand_resp = _responses(cand_op, path, method)
    changes: list[ChangeRecord] = []
    for status in sorted(set(base_resp) | set(cand_resp)):
        location = f"response:{status}"
        if status not in cand_resp:
            changes.append(_rec(BREAKING, "response.removed", path, method, location, "response status removed"))
            continue
        if status not in base_resp:
            changes.append(_rec(NON_BREAKING, "response.added", path, method, location, "response status added"))
            continue
        changes.extend(
            _compare_schema(
                path, method, location,
                _json_schema(base_resp[status], "response"),
                _json_schema(cand_resp[status], "response"),
                direction="response",
            )
        )
    return changes


def _responses(op: Mapping[str, Any], path: str, method: str) -> dict[str, Mapping[str, Any]]:
    raw = op.get("responses", {}) or {}
    if not isinstance(raw, Mapping):
        raise ValueError(f"responses of {method.upper()} {path} must be a mapping")
    result: dict[str, Mapping[str, Any]] = {}
    for status, body in raw.items():
        if not isinstance(body, Mapping):
            raise ValueError(f"response {status} of {method.upper()} {path} must be a mapping")
        result[str(status)] = body
    return result


def _required_set(schema: Mapping[str, Any]) -> frozenset[str]:
    raw = schema.get("required", []) or []
    if not isinstance(raw, list) or not all(isinstance(item, str) for item in raw):
        raise ValueError("schema 'required' must be a list of strings")
    return frozenset(raw)


def _properties(schema: Mapping[str, Any]) -> dict[str, Mapping[str, Any]]:
    raw = schema.get("properties", {}) or {}
    if not isinstance(raw, Mapping):
        raise ValueError("schema 'properties' must be a mapping")
    props: dict[str, Mapping[str, Any]] = {}
    for name, sub in raw.items():
        if not isinstance(sub, Mapping):
            raise ValueError(f"schema property {name!r} must be a mapping")
        props[str(name)] = sub
    return props


def _enum_values(schema: Mapping[str, Any]) -> frozenset[str] | None:
    raw = schema.get("enum")
    if raw is None:
        return None
    if not isinstance(raw, list):
        raise ValueError("schema 'enum' must be a list")
    # repr keeps unhashable or mixed-type values comparable without raising.
    return frozenset(repr(item) for item in raw)


def _compare_schema(
    path: str,
    method: str,
    location: str,
    base: Mapping[str, Any],
    cand: Mapping[str, Any],
    direction: str,
) -> list[ChangeRecord]:
    """Compare two schemas recursively.

    ``direction`` is ``"request"`` (the client sends the value) or
    ``"response"`` (the client reads it).  Requests break when a field becomes
    required or a required field disappears; responses break when a property
    they may read disappears.  Enum narrowing breaks in both directions.
    """
    changes: list[ChangeRecord] = []

    base_enum = _enum_values(base)
    cand_enum = _enum_values(cand)
    if base_enum is not None and cand_enum is not None and not cand_enum >= base_enum:
        removed = sorted(base_enum - cand_enum)
        changes.append(
            _rec(BREAKING, "enum.narrowed", path, method, location, f"values removed: {removed}")
        )

    base_req = _required_set(base)
    cand_req = _required_set(cand)
    base_props = _properties(base)
    cand_props = _properties(cand)

    for name in sorted(set(base_props) | set(cand_props)):
        prop_loc = f"{location}.{name}"
        if name not in cand_props:
            if direction == "response":
                changes.append(_rec(BREAKING, "property.removed", path, method, prop_loc, "response property removed"))
            elif name in base_req:
                changes.append(_rec(BREAKING, "property.removed", path, method, prop_loc, "required request field removed"))
            else:
                changes.append(_rec(NON_BREAKING, "property.removed", path, method, prop_loc, "optional request field removed"))
            continue
        if name not in base_props:
            if direction == "request" and name in cand_req:
                changes.append(_rec(BREAKING, "property.required_added", path, method, prop_loc, "new required request field"))
            else:
                changes.append(_rec(NON_BREAKING, "property.added", path, method, prop_loc, "new optional field"))
            continue
        if direction == "request" and name in cand_req and name not in base_req:
            changes.append(_rec(BREAKING, "property.became_required", path, method, prop_loc, "field became required"))
        elif name in base_req and name not in cand_req:
            changes.append(_rec(NON_BREAKING, "property.became_optional", path, method, prop_loc, "field became optional"))
        changes.extend(
            _compare_schema(path, method, prop_loc, base_props[name], cand_props[name], direction)
        )

    base_items = base.get("items")
    cand_items = cand.get("items")
    if isinstance(base_items, Mapping) and isinstance(cand_items, Mapping):
        changes.extend(
            _compare_schema(path, method, f"{location}[]", base_items, cand_items, direction)
        )
    return changes
