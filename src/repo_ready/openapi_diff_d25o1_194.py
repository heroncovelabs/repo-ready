"""Compare two OpenAPI 3.x documents and classify changes as breaking or not.

Supported subset: ``paths`` -> path items -> HTTP operations, with operation
``parameters``, ``requestBody`` and ``responses`` whose media-type ``schema``
objects may use ``properties``, ``required``, ``enum``, ``items`` (recursively).
``$ref`` and composition keywords (``allOf``/``oneOf``/``anyOf``) are not
resolved and are ignored.

Classification rules (breaking changes are the ones that can break an
existing client):

* removed path or HTTP operation, removed response status code  -> breaking
* added path / operation / response status code                  -> non-breaking
* new required parameter, parameter becoming required            -> breaking
* added optional parameter, parameter becoming optional          -> non-breaking
* removed parameter                                              -> non-breaking
* request body becoming required                                 -> breaking
* request schema: new required field, existing field becoming
  required, narrowed ``enum``                                    -> breaking
* request schema: added optional field, removed field            -> non-breaking
  (removal is only flagged for responses, see below)
* response schema: removed property, narrowed ``enum``           -> breaking
* response schema: added property, widened ``enum``              -> non-breaking

Nested ``properties`` and ``items`` are compared recursively with the same
direction (request or response) as their parent.

``compare_openapi`` returns a :class:`DiffReport` whose ``changes`` are sorted
by ``(location, kind, severity, message)`` so output is deterministic.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

BREAKING = "breaking"
NON_BREAKING = "non-breaking"

HTTP_METHODS = ("delete", "get", "head", "options", "patch", "post", "put", "trace")

_REQUEST = "request"
_RESPONSE = "response"


@dataclass(frozen=True, order=True)
class ChangeRecord:
    """One detected difference between base and candidate documents.

    ``location`` is the path (for path-level changes) or ``"METHOD /path"``
    (for operation-level changes); ``message`` names the precise field.
    """

    location: str
    kind: str
    severity: str
    message: str

    @property
    def breaking(self) -> bool:
        return self.severity == BREAKING


@dataclass(frozen=True)
class DiffReport:
    """Sorted change records plus the gate verdict."""

    changes: tuple[ChangeRecord, ...] = field(default_factory=tuple)

    @property
    def breaking_changes(self) -> tuple[ChangeRecord, ...]:
        return tuple(change for change in self.changes if change.breaking)

    @property
    def has_breaking_changes(self) -> bool:
        return any(change.breaking for change in self.changes)


def compare_openapi(base: Mapping[str, Any], candidate: Mapping[str, Any]) -> DiffReport:
    """Compare ``base`` and ``candidate`` OpenAPI documents (parsed dicts).

    Raises ``TypeError`` if either document is not a mapping and ``ValueError``
    if ``paths`` or any nested structure in the supported subset is malformed.
    """
    base_paths = _paths_of(base, "base")
    cand_paths = _paths_of(candidate, "candidate")
    changes: list[ChangeRecord] = []

    for path in sorted(set(base_paths) - set(cand_paths)):
        _add(changes, path, "path-removed", BREAKING, f"path {path} was removed")
    for path in sorted(set(cand_paths) - set(base_paths)):
        _add(changes, path, "path-added", NON_BREAKING, f"path {path} was added")
    for path in sorted(set(base_paths) & set(cand_paths)):
        _compare_path_item(
            changes,
            path,
            _mapping(base_paths[path], f"paths.{path}"),
            _mapping(cand_paths[path], f"paths.{path}"),
        )
    return DiffReport(changes=tuple(sorted(changes)))


def _add(
    changes: list[ChangeRecord], location: str, kind: str, severity: str, message: str
) -> None:
    changes.append(ChangeRecord(location, kind, severity, message))


def _paths_of(document: Any, label: str) -> Mapping[str, Any]:
    if not isinstance(document, Mapping):
        raise TypeError(f"{label} document must be a mapping")
    if "paths" not in document:
        raise ValueError(f"{label} document has no 'paths' key")
    return _mapping(document["paths"], f"{label} paths")


def _mapping(value: Any, where: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{where} must be a mapping")
    return value


def _operations(item: Mapping[str, Any], path: str) -> dict[str, Mapping[str, Any]]:
    ops: dict[str, Mapping[str, Any]] = {}
    for method in HTTP_METHODS:
        if method in item:
            ops[method] = _mapping(item[method], f"operation {method.upper()} {path}")
    return ops


def _compare_path_item(
    changes: list[ChangeRecord],
    path: str,
    base_item: Mapping[str, Any],
    cand_item: Mapping[str, Any],
) -> None:
    base_ops = _operations(base_item, path)
    cand_ops = _operations(cand_item, path)
    for method in sorted(set(base_ops) - set(cand_ops)):
        loc = f"{method.upper()} {path}"
        _add(changes, loc, "operation-removed", BREAKING, f"operation {loc} was removed")
    for method in sorted(set(cand_ops) - set(base_ops)):
        loc = f"{method.upper()} {path}"
        _add(changes, loc, "operation-added", NON_BREAKING, f"operation {loc} was added")
    for method in sorted(set(base_ops) & set(cand_ops)):
        _compare_operation(
            changes, f"{method.upper()} {path}", base_ops[method], cand_ops[method]
        )


def _compare_operation(
    changes: list[ChangeRecord],
    loc: str,
    base_op: Mapping[str, Any],
    cand_op: Mapping[str, Any],
) -> None:
    _compare_parameters(changes, loc, base_op, cand_op)
    _compare_request_body(changes, loc, base_op, cand_op)
    _compare_responses(changes, loc, base_op, cand_op)


def _parameters(op: Mapping[str, Any], loc: str) -> dict[tuple[str, str], Mapping[str, Any]]:
    raw = op.get("parameters", [])
    if not isinstance(raw, list):
        raise ValueError(f"{loc} parameters must be a list")
    params: dict[tuple[str, str], Mapping[str, Any]] = {}
    for entry in raw:
        param = _mapping(entry, f"{loc} parameter")
        name, where = param.get("name"), param.get("in")
        if not isinstance(name, str) or not isinstance(where, str):
            raise ValueError(f"{loc} parameter needs string 'name' and 'in'")
        params[(where, name)] = param
    return params


def _compare_parameters(
    changes: list[ChangeRecord],
    loc: str,
    base_op: Mapping[str, Any],
    cand_op: Mapping[str, Any],
) -> None:
    base_params = _parameters(base_op, loc)
    cand_params = _parameters(cand_op, loc)
    for key in sorted(set(base_params) - set(cand_params)):
        where, name = key
        _add(changes, loc, "parameter-removed", NON_BREAKING,
             f"parameter {where}:{name} was removed")
    for key in sorted(set(cand_params) - set(base_params)):
        where, name = key
        required = _is_required(cand_params[key])
        severity = BREAKING if required else NON_BREAKING
        kind = "parameter-required-added" if required else "parameter-optional-added"
        _add(changes, loc, kind, severity,
             f"parameter {where}:{name} was added ({'required' if required else 'optional'})")
    for key in sorted(set(base_params) & set(cand_params)):
        where, name = key
        was = _is_required(base_params[key])
        now = _is_required(cand_params[key])
        if not was and now:
            _add(changes, loc, "parameter-became-required", BREAKING,
                 f"parameter {where}:{name} became required")
        elif was and not now:
            _add(changes, loc, "parameter-became-optional", NON_BREAKING,
                 f"parameter {where}:{name} became optional")


def _is_required(param: Mapping[str, Any]) -> bool:
    return param.get("required", False) is True


def _compare_request_body(
    changes: list[ChangeRecord],
    loc: str,
    base_op: Mapping[str, Any],
    cand_op: Mapping[str, Any],
) -> None:
    base_body = base_op.get("requestBody")
    cand_body = cand_op.get("requestBody")
    if base_body is None and cand_body is None:
        return
    if base_body is None:
        required = _is_required(_mapping(cand_body, f"{loc} requestBody"))
        severity = BREAKING if required else NON_BREAKING
        _add(changes, loc, "request-body-added", severity,
             f"request body was added ({'required' if required else 'optional'})")
        return
    if cand_body is None:
        _add(changes, loc, "request-body-removed", NON_BREAKING, "request body was removed")
        return
    base_b = _mapping(base_body, f"{loc} requestBody")
    cand_b = _mapping(cand_body, f"{loc} requestBody")
    if not _is_required(base_b) and _is_required(cand_b):
        _add(changes, loc, "request-body-became-required", BREAKING,
             "request body became required")
    elif _is_required(base_b) and not _is_required(cand_b):
        _add(changes, loc, "request-body-became-optional", NON_BREAKING,
             "request body became optional")
    _compare_content(changes, loc, base_b, cand_b, _REQUEST, "requestBody")


def _compare_responses(
    changes: list[ChangeRecord],
    loc: str,
    base_op: Mapping[str, Any],
    cand_op: Mapping[str, Any],
) -> None:
    base_resp = _responses(base_op, loc)
    cand_resp = _responses(cand_op, loc)
    for code in sorted(set(base_resp) - set(cand_resp)):
        _add(changes, loc, "response-removed", BREAKING, f"response {code} was removed")
    for code in sorted(set(cand_resp) - set(base_resp)):
        _add(changes, loc, "response-added", NON_BREAKING, f"response {code} was added")
    for code in sorted(set(base_resp) & set(cand_resp)):
        _compare_content(
            changes,
            loc,
            base_resp[code],
            cand_resp[code],
            _RESPONSE,
            f"response {code}",
        )


def _responses(op: Mapping[str, Any], loc: str) -> dict[str, Mapping[str, Any]]:
    raw = op.get("responses", {})
    responses = _mapping(raw, f"{loc} responses")
    return {str(code): _mapping(body, f"{loc} response {code}") for code, body in responses.items()}


def _compare_content(
    changes: list[ChangeRecord],
    loc: str,
    base_obj: Mapping[str, Any],
    cand_obj: Mapping[str, Any],
    direction: str,
    where: str,
) -> None:
    base_content = _content(base_obj, loc)
    cand_content = _content(cand_obj, loc)
    for media in sorted(set(base_content) & set(cand_content)):
        base_schema = _schema_of(base_content[media], f"{loc} {where} {media}")
        cand_schema = _schema_of(cand_content[media], f"{loc} {where} {media}")
        if base_schema is None or cand_schema is None:
            continue
        _compare_schema(changes, loc, f"{where} {media}", base_schema, cand_schema, direction)


def _content(obj: Mapping[str, Any], loc: str) -> Mapping[str, Mapping[str, Any]]:
    raw = obj.get("content", {})
    content = _mapping(raw, f"{loc} content")
    return {str(media): _mapping(body, f"{loc} media {media}") for media, body in content.items()}


def _schema_of(media: Mapping[str, Any], where: str) -> Mapping[str, Any] | None:
    if "schema" not in media:
        return None
    return _mapping(media["schema"], f"{where} schema")


def _compare_schema(
    changes: list[ChangeRecord],
    loc: str,
    where: str,
    base: Mapping[str, Any],
    cand: Mapping[str, Any],
    direction: str,
) -> None:
    base_props = _properties(base, f"{loc} {where}")
    cand_props = _properties(cand, f"{loc} {where}")
    base_req = _required_names(base, f"{loc} {where}")
    cand_req = _required_names(cand, f"{loc} {where}")
    is_request = direction == _REQUEST

    for name in sorted(set(base_props) - set(cand_props)):
        if is_request:
            _add(changes, loc, "request-field-removed", NON_BREAKING,
                 f"{where} field {name} was removed")
        else:
            _add(changes, loc, "response-field-removed", BREAKING,
                 f"{where} field {name} was removed")

    for name in sorted(set(cand_props) - set(base_props)):
        if name in cand_req and is_request:
            _add(changes, loc, "request-field-required-added", BREAKING,
                 f"{where} new required field {name} was added")
        else:
            _add(changes, loc, "field-added", NON_BREAKING,
                 f"{where} field {name} was added")

    for name in sorted(set(base_props) & set(cand_props)):
        if name in cand_req and name not in base_req and is_request:
            _add(changes, loc, "request-field-became-required", BREAKING,
                 f"{where} field {name} became required")
        elif name in base_req and name not in cand_req:
            _add(changes, loc, "field-became-optional", NON_BREAKING,
                 f"{where} field {name} became optional")
        _compare_nested(changes, loc, f"{where}.{name}", base_props[name],
                        cand_props[name], direction)


def _compare_nested(
    changes: list[ChangeRecord],
    loc: str,
    where: str,
    base: Mapping[str, Any],
    cand: Mapping[str, Any],
    direction: str,
) -> None:
    _compare_enum(changes, loc, where, base, cand)
    if "properties" in base or "properties" in cand or "required" in base or "required" in cand:
        _compare_schema(changes, loc, where, base, cand, direction)
    if "items" in base and "items" in cand:
        _compare_nested(
            changes,
            loc,
            f"{where}[]",
            _mapping(base["items"], f"{loc} {where} items"),
            _mapping(cand["items"], f"{loc} {where} items"),
            direction,
        )


def _compare_enum(
    changes: list[ChangeRecord],
    loc: str,
    where: str,
    base: Mapping[str, Any],
    cand: Mapping[str, Any],
) -> None:
    base_enum = _enum_values(base, f"{loc} {where}")
    cand_enum = _enum_values(cand, f"{loc} {where}")
    if base_enum is None or cand_enum is None:
        if base_enum is None and cand_enum is not None:
            _add(changes, loc, "enum-narrowed", BREAKING,
                 f"{where} enum was added (narrowed from unconstrained)")
        return
    removed = [value for value in base_enum if value not in cand_enum]
    if removed:
        _add(changes, loc, "enum-narrowed", BREAKING,
             f"{where} enum lost values {removed!r}")
    added = [value for value in cand_enum if value not in base_enum]
    if added:
        _add(changes, loc, "enum-widened", NON_BREAKING,
             f"{where} enum gained values {added!r}")


def _enum_values(schema: Mapping[str, Any], where: str) -> list[Any] | None:
    if "enum" not in schema:
        return None
    values = schema["enum"]
    if not isinstance(values, list):
        raise ValueError(f"{where} enum must be a list")
    return values


def _properties(schema: Mapping[str, Any], where: str) -> Mapping[str, Mapping[str, Any]]:
    raw = schema.get("properties", {})
    props = _mapping(raw, f"{where} properties")
    return {str(name): _mapping(body, f"{where} property {name}") for name, body in props.items()}


def _required_names(schema: Mapping[str, Any], where: str) -> frozenset[str]:
    raw = schema.get("required", [])
    if not isinstance(raw, list) or not all(isinstance(name, str) for name in raw):
        raise ValueError(f"{where} required must be a list of strings")
    return frozenset(raw)
