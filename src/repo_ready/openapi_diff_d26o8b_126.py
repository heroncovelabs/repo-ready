"""Compare two OpenAPI 3.x spec subsets and classify changes as breaking or not.

The comparator walks ``paths`` -> HTTP methods -> parameters, request body
schema fields, and responses.  It produces deterministic, sorted
:class:`Change` records and a :class:`DiffReport` whose ``has_breaking_changes``
flag is the gate verdict.

Breaking classifications:

* removed path or removed operation (method) on a path;
* a parameter or request-body field that becomes required, or a newly added
  required parameter / request-body field;
* a removed response status code;
* an enum that loses values (narrowed);
* a response-schema property that is removed.

Non-breaking classifications: added paths, operations, responses, optional
parameters, optional request fields and response properties, and enums that
gain values.

Malformed input (non-mapping specs or sections, non-string keys where a
name is required) raises :class:`ValueError` or :class:`TypeError` with a
clear message.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

HTTP_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")

BREAKING = "breaking"
NON_BREAKING = "non-breaking"

_PARAM_LOCATIONS = ("query", "path", "header", "cookie")


@dataclass(frozen=True, order=True)
class Change:
    """One detected difference between base and candidate specs.

    ``location`` is a JSON-pointer-like string (for example
    ``paths./pets.get.parameters.limit``); ``kind`` is a short machine code;
    ``severity`` is :data:`BREAKING` or :data:`NON_BREAKING`.
    """

    location: str
    kind: str
    severity: str
    message: str


@dataclass(frozen=True)
class DiffReport:
    """Sorted change records plus the boolean breaking-change gate verdict."""

    changes: tuple[Change, ...] = ()

    @property
    def breaking(self) -> tuple[Change, ...]:
        return tuple(c for c in self.changes if c.severity == BREAKING)

    @property
    def non_breaking(self) -> tuple[Change, ...]:
        return tuple(c for c in self.changes if c.severity == NON_BREAKING)

    @property
    def has_breaking_changes(self) -> bool:
        return any(c.severity == BREAKING for c in self.changes)


def _require_mapping(value: object, where: str) -> Mapping:
    if not isinstance(value, Mapping):
        raise TypeError(f"{where} must be a mapping, got {type(value).__name__}")
    return value


def _optional_mapping(value: object, where: str) -> Mapping:
    if value is None:
        return {}
    return _require_mapping(value, where)


def _names(mapping: Mapping, where: str) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in mapping.items():
        if not isinstance(key, str) or not key:
            raise ValueError(f"{where} keys must be non-empty strings, got {key!r}")
        result[key] = value
    return result


def _make(
    changes: list[Change],
    location: str,
    kind: str,
    severity: str,
    message: str,
) -> None:
    changes.append(Change(location, kind, severity, message))


def _schema_props(schema: object, where: str) -> tuple[dict[str, object], frozenset[str]]:
    """Return (properties, required-names) for an object schema, recursively not applied."""
    schema = _optional_mapping(schema, where)
    props_raw = _optional_mapping(schema.get("properties"), f"{where}.properties")
    props = _names(props_raw, f"{where}.properties")
    required_raw = schema.get("required") or []
    if not isinstance(required_raw, (list, tuple)):
        raise TypeError(f"{where}.required must be a list")
    required = frozenset(str(item) for item in required_raw)
    return props, required


def _enum_values(schema: Mapping) -> frozenset | None:
    values = schema.get("enum")
    if values is None:
        return None
    if not isinstance(values, (list, tuple)):
        return None
    return frozenset(repr(v) for v in values)

def _diff_enum(
    base: Mapping, cand: Mapping, location: str, changes: list[Change]
) -> None:
    base_vals = _enum_values(base)
    cand_vals = _enum_values(cand)
    if cand_vals is None:
        if base_vals is not None:
            _make(changes, location, "enum.removed", NON_BREAKING,
                  "enum constraint removed")
        return
    if base_vals is None:
        _make(changes, location, "enum.narrowed", BREAKING,
              "enum constraint added to a previously unconstrained value")
        return
    removed = base_vals - cand_vals
    added = cand_vals - base_vals
    if removed:
        _make(changes, location, "enum.narrowed", BREAKING,
              f"enum values removed: {sorted(removed)}")
    if added:
        _make(changes, location, "enum.widened", NON_BREAKING,
              f"enum values added: {sorted(added)}")


def _diff_schema(
    base: object,
    cand: object,
    location: str,
    direction: str,
    changes: list[Change],
) -> None:
    """Diff two schema nodes.

    ``direction`` is ``"request"`` (fields are consumed from clients) or
    ``"response"`` (fields are produced for clients).  Requests break when a
    field becomes required; responses break when a property disappears.
    """
    base_map = _optional_mapping(base, location)
    cand_map = _optional_mapping(cand, location)
    _diff_enum(base_map, cand_map, location, changes)

    base_props, base_req = _schema_props(base_map, location)
    cand_props, cand_req = _schema_props(cand_map, location)

    for name in sorted(set(base_props) - set(cand_props)):
        if direction == "response":
            _make(changes, f"{location}.{name}", "response.property.removed",
                  BREAKING, f"response property '{name}' removed")
        else:
            _make(changes, f"{location}.{name}", "request.field.removed",
                  NON_BREAKING, f"request field '{name}' removed")

    for name in sorted(set(cand_props) - set(base_props)):
        child_loc = f"{location}.{name}"
        if name in cand_req and direction == "request":
            _make(changes, child_loc, "request.field.required_added", BREAKING,
                  f"new required request field '{name}'")
        elif direction == "response":
            _make(changes, child_loc, "response.property.added", NON_BREAKING,
                  f"response property '{name}' added")
        else:
            _make(changes, child_loc, "request.field.optional_added", NON_BREAKING,
                  f"new optional request field '{name}'")

    for name in sorted(set(base_props) & set(cand_props)):
        child_loc = f"{location}.{name}"
        if direction == "request" and name in cand_req and name not in base_req:
            _make(changes, child_loc, "request.field.became_required", BREAKING,
                  f"request field '{name}' became required")
        _diff_schema(base_props[name], cand_props[name], child_loc, direction,
                     changes)

    base_items = base_map.get("items")
    cand_items = cand_map.get("items")
    if isinstance(base_items, Mapping) and isinstance(cand_items, Mapping):
        _diff_schema(base_items, cand_items, f"{location}.items", direction,
                     changes)


def _diff_parameters(
    base_op: Mapping, cand_op: Mapping, location: str, changes: list[Change]
) -> None:
    base_params = _param_index(base_op, location)
    cand_params = _param_index(cand_op, location)

    for key in sorted(set(base_params) - set(cand_params)):
        _make(changes, f"{location}.parameters.{key}", "parameter.removed",
              NON_BREAKING, f"parameter '{key}' removed")

    for key in sorted(set(cand_params) - set(base_params)):
        loc = f"{location}.parameters.{key}"
        if cand_params[key]:
            _make(changes, loc, "parameter.required_added", BREAKING,
                  f"new required parameter '{key}'")
        else:
            _make(changes, loc, "parameter.optional_added", NON_BREAKING,
                  f"new optional parameter '{key}'")

    for key in sorted(set(base_params) & set(cand_params)):
        if cand_params[key] and not base_params[key]:
            _make(changes, f"{location}.parameters.{key}",
                  "parameter.became_required", BREAKING,
                  f"parameter '{key}' became required")


def _param_index(op: Mapping, location: str) -> dict[str, bool]:
    """Map ``"name:in"`` to its required flag."""
    raw = op.get("parameters") or []
    if not isinstance(raw, (list, tuple)):
        raise TypeError(f"{location}.parameters must be a list")
    index: dict[str, bool] = {}
    for item in raw:
        param = _require_mapping(item, f"{location}.parameters[]")
        name = param.get("name")
        where = param.get("in")
        if not isinstance(name, str) or not name:
            raise ValueError(f"{location}: parameter name must be a non-empty string")
        if where not in _PARAM_LOCATIONS:
            raise ValueError(
                f"{location}: parameter '{name}' has invalid location {where!r}"
            )
        key = f"{name}:{where}"
        if key in index:
            raise ValueError(f"{location}: duplicate parameter '{key}'")
        index[key] = bool(param.get("required", where == "path"))
    return index


def _media_schema(op: Mapping, section: str, location: str) -> object:
    """Return the JSON schema for ``requestBody`` or a response, or None."""
    if section == "requestBody":
        body = _optional_mapping(op.get("requestBody"), f"{location}.requestBody")
    else:
        body = _optional_mapping(op, location)
    content = _optional_mapping(body.get("content"), f"{location}.content")
    json_media = content.get("application/json")
    if json_media is None:
        return None
    return _optional_mapping(json_media, f"{location}.content").get("schema")


def _diff_responses(
    base_op: Mapping, cand_op: Mapping, location: str, changes: list[Change]
) -> None:
    base_resp = _names(
        _optional_mapping(base_op.get("responses"), f"{location}.responses"),
        f"{location}.responses",
    )
    cand_resp = _names(
        _optional_mapping(cand_op.get("responses"), f"{location}.responses"),
        f"{location}.responses",
    )
    for code in sorted(set(base_resp) - set(cand_resp)):
        _make(changes, f"{location}.responses.{code}", "response.removed",
              BREAKING, f"response status '{code}' removed")
    for code in sorted(set(cand_resp) - set(base_resp)):
        _make(changes, f"{location}.responses.{code}", "response.added",
              NON_BREAKING, f"response status '{code}' added")
    for code in sorted(set(base_resp) & set(cand_resp)):
        loc = f"{location}.responses.{code}"
        _diff_schema(
            _media_schema(_require_mapping(base_resp[code], loc), "response", loc),
            _media_schema(_require_mapping(cand_resp[code], loc), "response", loc),
            loc,
            "response",
            changes,
        )


def _diff_operation(
    base_op: Mapping, cand_op: Mapping, location: str, changes: list[Change]
) -> None:
    _diff_parameters(base_op, cand_op, location, changes)
    _diff_schema(
        _media_schema(base_op, "requestBody", location),
        _media_schema(cand_op, "requestBody", location),
        f"{location}.requestBody",
        "request",
        changes,
    )
    _diff_responses(base_op, cand_op, location, changes)


def _diff_paths(base_paths: Mapping, cand_paths: Mapping, changes: list[Change]) -> None:
    for path in sorted(set(base_paths) - set(cand_paths)):
        _make(changes, f"paths.{path}", "path.removed", BREAKING,
              f"path '{path}' removed")
    for path in sorted(set(cand_paths) - set(base_paths)):
        _make(changes, f"paths.{path}", "path.added", NON_BREAKING,
              f"path '{path}' added")
    for path in sorted(set(base_paths) & set(cand_paths)):
        base_item = _require_mapping(base_paths[path], f"paths.{path}")
        cand_item = _require_mapping(cand_paths[path], f"paths.{path}")
        for method in HTTP_METHODS:
            loc = f"paths.{path}.{method}"
            in_base = method in base_item
            in_cand = method in cand_item
            if in_base and not in_cand:
                _make(changes, loc, "operation.removed", BREAKING,
                      f"operation {method.upper()} {path} removed")
            elif in_cand and not in_base:
                _make(changes, loc, "operation.added", NON_BREAKING,
                      f"operation {method.upper()} {path} added")
            elif in_base and in_cand:
                _diff_operation(
                    _require_mapping(base_item[method], loc),
                    _require_mapping(cand_item[method], loc),
                    loc,
                    changes,
                )


def compare_specs(base: Mapping, candidate: Mapping) -> DiffReport:
    """Compare two OpenAPI 3.x spec subsets and return a :class:`DiffReport`.

    Both arguments must be mappings with an optional ``paths`` mapping.
    Changes are returned sorted by ``(location, kind, severity, message)``.
    """
    base_spec = _require_mapping(base, "base spec")
    cand_spec = _require_mapping(candidate, "candidate spec")
    base_paths = _names(_optional_mapping(base_spec.get("paths"), "paths"), "paths")
    cand_paths = _names(_optional_mapping(cand_spec.get("paths"), "paths"), "paths")
    changes: list[Change] = []
    _diff_paths(base_paths, cand_paths, changes)
    return DiffReport(changes=tuple(sorted(changes)))
