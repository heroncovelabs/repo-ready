"""Compare subsets of OpenAPI 3.x documents and classify API changes.

The comparator walks ``paths`` -> HTTP methods -> operations and reports:

* removed paths and operations (breaking); added ones (non-breaking);
* operation parameters: a newly required parameter, or an optional one that
  became required, is breaking; a new optional parameter is non-breaking;
  a removed parameter is non-breaking;
* request bodies: a body that became required (or was added as required) is
  breaking, removed media types are breaking, added ones are non-breaking;
* response status codes: removed codes are breaking, added codes are
  non-breaking;
* schemas (parameters, request bodies and responses), recursively through
  ``properties`` and ``items``:
  - request direction: a newly required field is breaking, an added optional
    field is non-breaking, a removed field is non-breaking;
  - response direction: a removed field is breaking, an added field is
    non-breaking;
  - in both directions: a changed ``type`` is breaking, a narrowed ``enum``
    (values dropped, or a constraint added) is breaking, and a dropped
    ``enum`` constraint is non-breaking.

Schemas are compared literally (``$ref`` values are not resolved), and a
schema absent on either side is not compared.

``compare_openapi`` returns a :class:`DiffReport` whose ``changes`` are sorted
deterministically and whose ``has_breaking_changes`` is the gate verdict.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

HTTP_METHODS: tuple[str, ...] = (
    "delete",
    "get",
    "head",
    "options",
    "patch",
    "post",
    "put",
    "trace",
)

_REQUEST = "request"
_RESPONSE = "response"


@dataclass(frozen=True, order=True)
class Change:
    """One classified difference between base and candidate documents.

    ``location`` is ``"<METHOD> <path>"`` for operation-level changes or the
    bare path for path-level changes. ``kind`` is a dotted identifier such as
    ``"parameter.required_added"``. ``detail`` names the element concerned.
    """

    location: str
    kind: str
    breaking: bool
    detail: str


@dataclass(frozen=True)
class DiffReport:
    """Sorted change records plus the boolean breaking-change gate verdict."""

    changes: tuple[Change, ...] = ()
    has_breaking_changes: bool = False


def compare_openapi(
    base: Mapping[str, Any], candidate: Mapping[str, Any]
) -> DiffReport:
    """Compare two OpenAPI dicts and classify every detected change.

    Raises ``TypeError`` if either document is not a mapping and ``ValueError``
    if a ``paths`` entry or an operation part is malformed.
    """
    base_paths = _paths_of(base, "base")
    cand_paths = _paths_of(candidate, "candidate")
    changes: list[Change] = []

    for path in sorted(set(base_paths) | set(cand_paths)):
        if path not in cand_paths:
            _methods(_mapping(base_paths[path], f"paths[{path!r}]"), f"base paths[{path!r}]")
            changes.append(Change(path, "path.removed", True, path))
            continue
        if path not in base_paths:
            _methods(_mapping(cand_paths[path], f"paths[{path!r}]"), f"candidate paths[{path!r}]")
            changes.append(Change(path, "path.added", False, path))
            continue
        base_item = _mapping(base_paths[path], f"paths[{path!r}]")
        cand_item = _mapping(cand_paths[path], f"paths[{path!r}]")
        base_methods = _methods(base_item, f"base paths[{path!r}]")
        cand_methods = _methods(cand_item, f"candidate paths[{path!r}]")
        for method in HTTP_METHODS:
            label = f"{method.upper()} {path}"
            if method in base_methods and method not in cand_methods:
                changes.append(Change(label, "operation.removed", True, method))
            elif method in cand_methods and method not in base_methods:
                changes.append(Change(label, "operation.added", False, method))
            elif method in base_methods:
                _diff_operation(
                    label,
                    base_methods[method],
                    cand_methods[method],
                    changes,
                )

    ordered = tuple(sorted(changes))
    return DiffReport(
        changes=ordered,
        has_breaking_changes=any(change.breaking for change in ordered),
    )


def _diff_operation(
    label: str, base_op: Any, cand_op: Any, changes: list[Change]
) -> None:
    base_op = _mapping(base_op, f"{label} operation")
    cand_op = _mapping(cand_op, f"{label} operation")
    _diff_parameters(label, base_op, cand_op, changes)
    _diff_request_body(label, base_op, cand_op, changes)
    _diff_responses(label, base_op, cand_op, changes)


def _diff_parameters(
    label: str, base_op: Mapping[str, Any], cand_op: Mapping[str, Any], changes: list[Change]
) -> None:
    base_params = _parameters(base_op, label)
    cand_params = _parameters(cand_op, label)
    for key in sorted(set(base_params) | set(cand_params)):
        where = f"{key[0]}:{key[1]}"
        if key not in cand_params:
            changes.append(Change(label, "parameter.removed", False, where))
            continue
        if key not in base_params:
            required = cand_params[key]["required"]
            kind = "parameter.required_added" if required else "parameter.added"
            changes.append(Change(label, kind, required, where))
            continue
        base_req = base_params[key]["required"]
        cand_req = cand_params[key]["required"]
        if not base_req and cand_req:
            changes.append(Change(label, "parameter.became_required", True, where))
        elif base_req and not cand_req:
            changes.append(Change(label, "parameter.became_optional", False, where))
        _diff_schema(
            base_params[key]["schema"],
            cand_params[key]["schema"],
            label,
            where,
            _REQUEST,
            changes,
        )


def _diff_request_body(
    label: str, base_op: Mapping[str, Any], cand_op: Mapping[str, Any], changes: list[Change]
) -> None:
    base_rb = _request_body(base_op, label)
    cand_rb = _request_body(cand_op, label)
    if base_rb is None and cand_rb is None:
        return
    if base_rb is None:
        kind = "request_body.required_added" if cand_rb["required"] else "request_body.added"
        changes.append(Change(label, kind, cand_rb["required"], "requestBody"))
        return
    if cand_rb is None:
        changes.append(Change(label, "request_body.removed", False, "requestBody"))
        return
    if not base_rb["required"] and cand_rb["required"]:
        changes.append(Change(label, "request_body.became_required", True, "requestBody"))
    _diff_content(label, base_rb["content"], cand_rb["content"], "requestBody", _REQUEST, changes)


def _diff_responses(
    label: str, base_op: Mapping[str, Any], cand_op: Mapping[str, Any], changes: list[Change]
) -> None:
    base_resps = _responses(base_op, label)
    cand_resps = _responses(cand_op, label)
    for status in sorted(set(base_resps) | set(cand_resps)):
        where = f"response {status}"
        if status not in cand_resps:
            changes.append(Change(label, "response.removed", True, where))
        elif status not in base_resps:
            changes.append(Change(label, "response.added", False, where))
        else:
            _diff_content(
                label,
                base_resps[status],
                cand_resps[status],
                where,
                _RESPONSE,
                changes,
            )


def _diff_content(
    label: str,
    base_content: Mapping[str, Any],
    cand_content: Mapping[str, Any],
    where: str,
    direction: str,
    changes: list[Change],
) -> None:
    for media in sorted(set(base_content) | set(cand_content)):
        media_where = f"{where} {media}"
        if media not in cand_content:
            changes.append(Change(label, "media_type.removed", True, media_where))
            continue
        if media not in base_content:
            changes.append(Change(label, "media_type.added", False, media_where))
            continue
        base_media = _mapping(base_content[media], f"{label} {media_where}")
        cand_media = _mapping(cand_content[media], f"{label} {media_where}")
        _diff_schema(
            base_media.get("schema"),
            cand_media.get("schema"),
            label,
            media_where,
            direction,
            changes,
        )


def _diff_schema(
    base: Mapping[str, Any] | None,
    cand: Mapping[str, Any] | None,
    label: str,
    where: str,
    direction: str,
    changes: list[Change],
) -> None:
    """Recursively diff two schemas; a missing schema on either side is skipped."""
    if base is None or cand is None:
        return
    base = _mapping(base, f"{label} schema {where}")
    cand = _mapping(cand, f"{label} schema {where}")

    base_type = base.get("type")
    cand_type = cand.get("type")
    if base_type is not None and cand_type is not None and base_type != cand_type:
        changes.append(Change(label, "schema.type_changed", True, where))

    if "enum" in base and "enum" in cand:
        base_enum = _enum_values(base["enum"], label, where)
        cand_enum = _enum_values(cand["enum"], label, where)
        if base_enum - cand_enum:
            changes.append(Change(label, "schema.enum_narrowed", True, where))
        elif cand_enum - base_enum:
            changes.append(Change(label, "schema.enum_widened", False, where))
    elif "enum" in cand:
        _enum_values(cand["enum"], label, where)
        changes.append(Change(label, "schema.enum_narrowed", True, where))
    elif "enum" in base:
        _enum_values(base["enum"], label, where)
        changes.append(Change(label, "schema.enum_widened", False, where))

    base_props = _properties(base, label, where)
    cand_props = _properties(cand, label, where)
    base_required = _required_names(base, label, where)
    cand_required = _required_names(cand, label, where)

    for name in sorted(set(base_props) | set(cand_props)):
        prop_where = f"{where}.{name}"
        if name not in cand_props:
            if direction == _RESPONSE:
                changes.append(Change(label, "property.removed", True, prop_where))
            else:
                changes.append(Change(label, "property.removed", False, prop_where))
            continue
        if name not in base_props:
            required = direction == _REQUEST and name in cand_required
            kind = "property.required_added" if required else "property.added"
            changes.append(Change(label, kind, required, prop_where))
            continue
        if (
            direction == _REQUEST
            and name in cand_required
            and name not in base_required
        ):
            changes.append(Change(label, "property.became_required", True, prop_where))
        _diff_schema(
            base_props[name], cand_props[name], label, prop_where, direction, changes
        )

    base_items = base.get("items")
    cand_items = cand.get("items")
    if base_items is not None and cand_items is not None:
        _diff_schema(base_items, cand_items, label, f"{where}[]", direction, changes)


def _enum_values(values: Any, label: str, where: str) -> set[str]:
    if not isinstance(values, list):
        raise ValueError(f"{label} {where}: enum must be a list")
    return {repr(value) for value in values}


def _properties(schema: Mapping[str, Any], label: str, where: str) -> Mapping[str, Any]:
    props = schema.get("properties", {})
    if not isinstance(props, Mapping):
        raise ValueError(f"{label} {where}: properties must be a mapping")
    return props


def _required_names(schema: Mapping[str, Any], label: str, where: str) -> set[str]:
    required = schema.get("required", [])
    if not isinstance(required, list) or not all(isinstance(n, str) for n in required):
        raise ValueError(f"{label} {where}: required must be a list of names")
    return set(required)


def _paths_of(doc: Mapping[str, Any], name: str) -> Mapping[str, Any]:
    if not isinstance(doc, Mapping):
        raise TypeError(f"{name} document must be a mapping")
    if "paths" not in doc:
        return {}
    paths = doc["paths"]
    if not isinstance(paths, Mapping):
        raise ValueError(f"{name} paths must be a mapping")
    return paths


def _mapping(value: Any, what: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{what} must be a mapping")
    return value


def _methods(item: Mapping[str, Any], what: str) -> dict[str, Any]:
    methods: dict[str, Any] = {}
    for key, value in item.items():
        if isinstance(key, str) and key in HTTP_METHODS:
            _mapping(value, f"{what} {key}")
            methods[key] = value
    return methods


def _parameters(op: Mapping[str, Any], label: str) -> dict[tuple[str, str], dict[str, Any]]:
    params = op.get("parameters", [])
    if not isinstance(params, list):
        raise ValueError(f"{label} parameters must be a list")
    result: dict[tuple[str, str], dict[str, Any]] = {}
    for param in params:
        param = _mapping(param, f"{label} parameter")
        name = param.get("name")
        location = param.get("in")
        if not isinstance(name, str) or not isinstance(location, str):
            raise ValueError(f"{label} parameter needs string name and in")
        schema = param.get("schema")
        if schema is not None:
            _mapping(schema, f"{label} parameter {name} schema")
        result[(location, name)] = {
            "required": bool(param.get("required", False)),
            "schema": schema,
        }
    return result


def _request_body(op: Mapping[str, Any], label: str) -> dict[str, Any] | None:
    body = op.get("requestBody")
    if body is None:
        return None
    body = _mapping(body, f"{label} requestBody")
    content = _mapping(body.get("content", {}), f"{label} requestBody content")
    return {"required": bool(body.get("required", False)), "content": content}


def _responses(op: Mapping[str, Any], label: str) -> dict[str, Mapping[str, Any]]:
    responses = _mapping(op.get("responses", {}), f"{label} responses")
    result: dict[str, Mapping[str, Any]] = {}
    for status, response in responses.items():
        response = _mapping(response, f"{label} response {status}")
        result[str(status)] = _mapping(
            response.get("content", {}), f"{label} response {status} content"
        )
    return result
