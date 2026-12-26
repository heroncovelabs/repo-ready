"""Compare two OpenAPI 3.x spec subsets and classify breaking changes.

The comparator understands a deliberately small slice of OpenAPI:

* ``paths`` -> path item -> HTTP method operations,
* operation ``parameters`` (``in``/``name``/``required``),
* operation ``requestBody`` JSON schemas (object properties, ``required``,
  ``enum`` and nested object/array ``items`` schemas),
* operation ``responses`` status codes and JSON response schema properties.

Breaking changes (``BREAKING``):

* a removed path, a removed method, or a removed response status code,
* a newly added required parameter or required request body field,
* an existing parameter or request field that becomes required,
* a removed request-body field is NOT breaking for clients (it is reported
  as non-breaking), but a removed response property IS breaking,
* a narrowed enum (values removed from an ``enum`` list).

Non-breaking changes (``NON_BREAKING``): added paths, methods, responses,
optional parameters, optional request fields, and widened enums.

``compare_openapi_specs`` returns a :class:`DiffReport` whose ``changes`` are
sorted deterministically and whose ``has_breaking_changes`` is the gate
verdict.  Malformed input raises :class:`OpenAPIDiffError`.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

BREAKING = "breaking"
NON_BREAKING = "non-breaking"

_HTTP_METHODS = (
    "get",
    "put",
    "post",
    "delete",
    "options",
    "head",
    "patch",
    "trace",
)


class OpenAPIDiffError(ValueError):
    """Raised when a spec is malformed or not a mapping."""


@dataclass(frozen=True, order=True)
class ChangeRecord:
    """One detected difference between base and candidate specs.

    ``location`` is a stable string such as ``"GET /pets/{id}"`` or
    ``"GET /pets body.name"``; ``kind`` is a short machine-readable tag.
    """

    severity: str
    kind: str
    location: str
    message: str


@dataclass(frozen=True)
class DiffReport:
    """Sorted change records plus the boolean gate verdict."""

    changes: tuple[ChangeRecord, ...] = ()
    has_breaking_changes: bool = False
    breaking_count: int = 0
    non_breaking_count: int = 0


def _require_mapping(value: object, where: str) -> Mapping:
    if not isinstance(value, Mapping):
        raise OpenAPIDiffError(f"{where} must be a mapping")
    return value


def _optional_mapping(value: object, where: str) -> Mapping:
    if value is None:
        return {}
    return _require_mapping(value, where)


def _operations(path_item: Mapping, where: str) -> dict[str, Mapping]:
    ops: dict[str, Mapping] = {}
    for method in _HTTP_METHODS:
        if method in path_item:
            ops[method] = _require_mapping(path_item[method], f"{where} {method}")
    return ops


def _parameters(operation: Mapping, where: str) -> dict[tuple[str, str], bool]:
    """Map ``(in, name)`` to ``required`` for an operation."""
    params: dict[tuple[str, str], bool] = {}
    raw = operation.get("parameters", []) or []
    if not isinstance(raw, list):
        raise OpenAPIDiffError(f"{where} parameters must be a list")
    for item in raw:
        param = _require_mapping(item, f"{where} parameter")
        location = param.get("in")
        name = param.get("name")
        if not isinstance(location, str) or not isinstance(name, str):
            raise OpenAPIDiffError(f"{where} parameter needs string 'in' and 'name'")
        params[(location, name)] = bool(param.get("required", False))
    return params


def _json_schema(container: Mapping | None, where: str) -> Mapping | None:
    """Return the ``application/json`` schema from a content mapping."""
    if container is None:
        return None
    content = _optional_mapping(container.get("content"), f"{where} content")
    media = content.get("application/json")
    if media is None:
        return None
    media = _require_mapping(media, f"{where} application/json")
    schema = media.get("schema")
    if schema is None:
        return None
    return _require_mapping(schema, f"{where} schema")


def _schema_required(schema: Mapping, where: str) -> frozenset[str]:
    raw = schema.get("required", []) or []
    if not isinstance(raw, list) or not all(isinstance(r, str) for r in raw):
        raise OpenAPIDiffError(f"{where} required must be a list of strings")
    return frozenset(raw)


def _schema_properties(schema: Mapping, where: str) -> dict[str, Mapping]:
    props = _optional_mapping(schema.get("properties"), f"{where} properties")
    return {
        str(name): _require_mapping(value, f"{where}.{name}")
        for name, value in props.items()
    }


def _enum_values(schema: Mapping, where: str) -> tuple | None:
    if "enum" not in schema:
        return None
    raw = schema["enum"]
    if not isinstance(raw, list):
        raise OpenAPIDiffError(f"{where} enum must be a list")
    return tuple(raw)


def _record(
    out: list[ChangeRecord], severity: str, kind: str, location: str, message: str
) -> None:
    out.append(ChangeRecord(severity, kind, location, message))


def _diff_enum(base: Mapping, cand: Mapping, where: str, out: list[ChangeRecord]) -> None:
    base_enum = _enum_values(base, where)
    cand_enum = _enum_values(cand, where)
    if base_enum is None or cand_enum is None:
        if base_enum is None and cand_enum is not None:
            # Introducing an enum restricts previously free-form values.
            _record(out, BREAKING, "enum_narrowed", where, "enum introduced")
        return
    removed = [value for value in base_enum if value not in cand_enum]
    if removed:
        _record(
            out,
            BREAKING,
            "enum_narrowed",
            where,
            f"enum values removed: {sorted(map(repr, removed))}",
        )
    added = [value for value in cand_enum if value not in base_enum]
    if added:
        _record(
            out,
            NON_BREAKING,
            "enum_widened",
            where,
            f"enum values added: {sorted(map(repr, added))}",
        )


def _diff_schema(
    base: Mapping, cand: Mapping, where: str, side: str, out: list[ChangeRecord]
) -> None:
    """Diff two JSON schemas.  ``side`` is ``"request"`` or ``"response"``.

    Request fields that become required are breaking; response properties
    that disappear are breaking.  Recurses into object properties and array
    items so nested schemas are classified by the same rules.
    """
    _diff_enum(base, cand, where, out)

    base_req = _schema_required(base, where)
    cand_req = _schema_required(cand, where)
    base_props = _schema_properties(base, where)
    cand_props = _schema_properties(cand, where)

    for name in sorted(set(base_props) | set(cand_props)):
        loc = f"{where}.{name}"
        if name not in cand_props:
            if side == "response":
                _record(out, BREAKING, "response_property_removed", loc,
                        "response property removed")
            else:
                _record(out, NON_BREAKING, "request_field_removed", loc,
                        "request field removed")
            continue
        if name not in base_props:
            if side == "request" and name in cand_req:
                _record(out, BREAKING, "required_field_added", loc,
                        "new required request field")
            else:
                _record(out, NON_BREAKING, "optional_field_added", loc,
                        "optional field added")
            continue
        if side == "request" and name in cand_req and name not in base_req:
            _record(out, BREAKING, "field_became_required", loc,
                    "request field became required")
        _diff_schema(base_props[name], cand_props[name], loc, side, out)

    base_items = base.get("items")
    cand_items = cand.get("items")
    if isinstance(base_items, Mapping) and isinstance(cand_items, Mapping):
        _diff_schema(base_items, cand_items, f"{where}[]", side, out)


def _diff_parameters(
    base_op: Mapping, cand_op: Mapping, where: str, out: list[ChangeRecord]
) -> None:
    base_params = _parameters(base_op, where)
    cand_params = _parameters(cand_op, where)
    for key in sorted(set(base_params) | set(cand_params)):
        location_in, name = key
        loc = f"{where} {location_in}.{name}"
        if key not in cand_params:
            if base_params[key]:
                _record(out, BREAKING, "required_parameter_removed", loc,
                        "required parameter removed")
            else:
                _record(out, NON_BREAKING, "optional_parameter_removed", loc,
                        "optional parameter removed")
        elif key not in base_params:
            if cand_params[key]:
                _record(out, BREAKING, "required_parameter_added", loc,
                        "new required parameter")
            else:
                _record(out, NON_BREAKING, "optional_parameter_added", loc,
                        "new optional parameter")
        elif cand_params[key] and not base_params[key]:
            _record(out, BREAKING, "parameter_became_required", loc,
                    "parameter became required")
        elif base_params[key] and not cand_params[key]:
            _record(out, NON_BREAKING, "parameter_became_optional", loc,
                    "parameter became optional")


def _diff_operation(
    base_op: Mapping, cand_op: Mapping, where: str, out: list[ChangeRecord]
) -> None:
    _diff_parameters(base_op, cand_op, where, out)

    base_body = _optional_mapping(base_op.get("requestBody"), f"{where} requestBody")
    cand_body = _optional_mapping(cand_op.get("requestBody"), f"{where} requestBody")
    base_schema = _json_schema(base_body or None, f"{where} requestBody")
    cand_schema = _json_schema(cand_body or None, f"{where} requestBody")
    if base_schema is None and cand_schema is not None:
        severity = BREAKING if cand_body.get("required") else NON_BREAKING
        _record(out, severity, "request_body_added", f"{where} body",
                "request body schema added")
    elif base_schema is not None and cand_schema is None:
        _record(out, NON_BREAKING, "request_body_removed", f"{where} body",
                "request body schema removed")
    elif base_schema is not None and cand_schema is not None:
        _diff_schema(base_schema, cand_schema, f"{where} body", "request", out)

    base_resp = _optional_mapping(base_op.get("responses"), f"{where} responses")
    cand_resp = _optional_mapping(cand_op.get("responses"), f"{where} responses")
    for status in sorted(set(base_resp) | set(cand_resp), key=str):
        loc = f"{where} response {status}"
        if status not in cand_resp:
            _record(out, BREAKING, "response_status_removed", loc,
                    "response status removed")
            continue
        if status not in base_resp:
            _record(out, NON_BREAKING, "response_status_added", loc,
                    "response status added")
            continue
        base_r = _require_mapping(base_resp[status], loc)
        cand_r = _require_mapping(cand_resp[status], loc)
        base_s = _json_schema(base_r, loc)
        cand_s = _json_schema(cand_r, loc)
        if base_s is not None and cand_s is not None:
            _diff_schema(base_s, cand_s, f"{loc} body", "response", out)
        elif base_s is not None:
            _record(out, BREAKING, "response_body_removed", f"{loc} body",
                    "response body schema removed")
        elif cand_s is not None:
            _record(out, NON_BREAKING, "response_body_added", f"{loc} body",
                    "response body schema added")


def _paths(spec: object, side: str) -> dict[str, Mapping]:
    _require_mapping(spec, f"{side} spec")
    return {
        str(path): _require_mapping(item, f"{side} path {path}")
        for path, item in _optional_mapping(spec.get("paths"), f"{side} paths").items()
    }


def compare_openapi_specs(base: Mapping, candidate: Mapping) -> DiffReport:
    """Compare two OpenAPI spec subsets and classify every difference.

    Returns a :class:`DiffReport` with changes sorted by
    ``(severity, kind, location, message)``.  ``has_breaking_changes`` is
    true when at least one change is breaking.  Raises
    :class:`OpenAPIDiffError` for malformed input.
    """
    base_paths = _paths(base, "base")
    cand_paths = _paths(candidate, "candidate")
    out: list[ChangeRecord] = []

    for path in sorted(set(base_paths) | set(cand_paths)):
        if path not in cand_paths:
            _record(out, BREAKING, "path_removed", path, "path removed")
            continue
        if path not in base_paths:
            _record(out, NON_BREAKING, "path_added", path, "path added")
            continue
        base_ops = _operations(base_paths[path], f"base path {path}")
        cand_ops = _operations(cand_paths[path], f"candidate path {path}")
        for method in sorted(set(base_ops) | set(cand_ops)):
            where = f"{method.upper()} {path}"
            if method not in cand_ops:
                _record(out, BREAKING, "operation_removed", where,
                        "operation removed")
            elif method not in base_ops:
                _record(out, NON_BREAKING, "operation_added", where,
                        "operation added")
            else:
                _diff_operation(base_ops[method], cand_ops[method], where, out)

    changes = tuple(sorted(out))
    breaking = sum(1 for c in changes if c.severity == BREAKING)
    return DiffReport(
        changes=changes,
        has_breaking_changes=breaking > 0,
        breaking_count=breaking,
        non_breaking_count=len(changes) - breaking,
    )
