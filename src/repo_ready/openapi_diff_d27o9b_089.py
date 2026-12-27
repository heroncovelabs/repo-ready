"""Compare two OpenAPI 3.x documents and classify each change as breaking or not.

Pure standard library.  :func:`compare_openapi` walks a base and a candidate
document (already parsed into dicts) and returns an :class:`OpenApiDiffReport`
holding one :class:`OpenApiChange` per difference plus the
``has_breaking_changes`` gate verdict.

Compared: paths, HTTP operations, parameters (``in`` + ``name``), request
body and response schemas per media type, response status codes, and nested
schema properties, ``items`` and ``additionalProperties``.

Breaking kinds (see :data:`BREAKING_KINDS`) include removed endpoints,
operations, parameters, responses and response properties, newly required
request fields or parameters, and narrowed ``enum`` sets.  Additive optional
fields, added endpoints and similar changes are non-breaking.

``$ref`` is not resolved.  Changes are sorted by location, kind and detail so
the output depends only on the documents' contents.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Set, Tuple

HTTP_METHODS = ("delete", "get", "head", "options", "patch", "post", "put", "trace")

BREAKING_KINDS = frozenset(
    {
        "endpoint_removed",
        "operation_removed",
        "parameter_removed",
        "parameter_required_added",
        "request_body_required_added",
        "request_field_required_added",
        "response_removed",
        "response_property_removed",
        "enum_narrowed",
    }
)

NON_BREAKING_KINDS = frozenset(
    {
        "endpoint_added",
        "operation_added",
        "parameter_added",
        "parameter_became_optional",
        "request_field_added",
        "request_field_removed",
        "request_field_required_removed",
        "response_added",
        "response_property_added",
        "enum_widened",
    }
)


@dataclass(frozen=True)
class OpenApiChange:
    """One difference between the base and candidate documents."""

    kind: str
    location: str
    detail: str
    breaking: bool


@dataclass(frozen=True)
class OpenApiDiffReport:
    """Sorted changes plus the gate verdict."""

    changes: Tuple[OpenApiChange, ...]

    @property
    def has_breaking_changes(self) -> bool:
        return any(change.breaking for change in self.changes)


def compare_openapi(base: Any, candidate: Any) -> OpenApiDiffReport:
    """Return the changes needed to go from ``base`` to ``candidate``.

    Raises :class:`TypeError` if either argument is not a dict.
    """
    if not isinstance(base, dict):
        raise TypeError("base must be a dict")
    if not isinstance(candidate, dict):
        raise TypeError("candidate must be a dict")

    out: List[OpenApiChange] = []
    base_paths = _mapping(base.get("paths"))
    cand_paths = _mapping(candidate.get("paths"))

    for path in sorted(set(base_paths) | set(cand_paths)):
        if path not in cand_paths:
            _add(out, "endpoint_removed", path, "path removed")
            continue
        if path not in base_paths:
            _add(out, "endpoint_added", path, "path added")
            continue
        base_item = _mapping(base_paths[path])
        cand_item = _mapping(cand_paths[path])
        for method in HTTP_METHODS:
            location = f"{method.upper()} {path}"
            in_base = method in base_item
            in_cand = method in cand_item
            if in_base and not in_cand:
                _add(out, "operation_removed", location, "operation removed")
            elif in_cand and not in_base:
                _add(out, "operation_added", location, "operation added")
            elif in_base and in_cand:
                _diff_operation(
                    _mapping(base_item[method]), _mapping(cand_item[method]), location, out
                )

    changes = sorted(out, key=lambda c: (c.location, c.kind, c.detail))
    return OpenApiDiffReport(changes=tuple(changes))


def _add(out: List[OpenApiChange], kind: str, location: str, detail: str) -> None:
    out.append(OpenApiChange(kind, location, detail, kind in BREAKING_KINDS))


def _mapping(value: Any) -> Dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _key(value: Any) -> str:
    return json.dumps(value, sort_keys=True, default=str)


def _parameters(operation: Dict[str, Any]) -> Dict[Tuple[str, str], Dict[str, Any]]:
    result: Dict[Tuple[str, str], Dict[str, Any]] = {}
    params = operation.get("parameters")
    if not isinstance(params, list):
        return result
    for param in params:
        if isinstance(param, dict):
            result[(str(param.get("in")), str(param.get("name")))] = param
    return result


def _diff_operation(
    base_op: Dict[str, Any], cand_op: Dict[str, Any], location: str, out: List[OpenApiChange]
) -> None:
    base_params = _parameters(base_op)
    cand_params = _parameters(cand_op)
    for key in sorted(set(base_params) | set(cand_params)):
        param_loc = f"{location} parameters/{key[0]}/{key[1]}"
        if key not in cand_params:
            _add(out, "parameter_removed", param_loc, "parameter removed")
        elif key not in base_params:
            if cand_params[key].get("required") is True:
                _add(out, "parameter_required_added", param_loc, "new required parameter")
            else:
                _add(out, "parameter_added", param_loc, "new optional parameter")
        else:
            was_req = base_params[key].get("required") is True
            now_req = cand_params[key].get("required") is True
            if now_req and not was_req:
                _add(out, "parameter_required_added", param_loc, "parameter became required")
            elif was_req and not now_req:
                _add(out, "parameter_became_optional", param_loc, "parameter became optional")

    base_body = _mapping(base_op.get("requestBody"))
    cand_body = _mapping(cand_op.get("requestBody"))
    if cand_body.get("required") is True and base_body.get("required") is not True:
        _add(out, "request_body_required_added", location, "request body became required")
    _diff_media_types(base_body, cand_body, f"{location} requestBody", "request", out)

    base_resp = _mapping(base_op.get("responses"))
    cand_resp = _mapping(cand_op.get("responses"))
    for code in sorted(set(base_resp) | set(cand_resp), key=str):
        resp_loc = f"{location} responses/{code}"
        if code not in cand_resp:
            _add(out, "response_removed", resp_loc, "response status removed")
        elif code not in base_resp:
            _add(out, "response_added", resp_loc, "response status added")
        else:
            _diff_media_types(
                _mapping(base_resp[code]),
                _mapping(cand_resp[code]),
                resp_loc,
                "response",
                out,
            )


def _diff_media_types(
    base_obj: Dict[str, Any],
    cand_obj: Dict[str, Any],
    location: str,
    side: str,
    out: List[OpenApiChange],
) -> None:
    base_content = _mapping(base_obj.get("content"))
    cand_content = _mapping(cand_obj.get("content"))
    for media in sorted(set(base_content) & set(cand_content)):
        _diff_schema(
            _mapping(_mapping(base_content[media]).get("schema")),
            _mapping(_mapping(cand_content[media]).get("schema")),
            f"{location}/{media}",
            side,
            out,
        )


def _enum_keys(schema: Dict[str, Any]) -> Optional[Set[str]]:
    values = schema.get("enum")
    if not isinstance(values, list):
        return None
    return {_key(v) for v in values}


def _diff_schema(
    old: Dict[str, Any],
    new: Dict[str, Any],
    location: str,
    side: str,
    out: List[OpenApiChange],
) -> None:
    """Diff two schemas. ``side`` is ``"request"`` or ``"response"``."""
    old_enum = _enum_keys(old)
    new_enum = _enum_keys(new)
    if old_enum is None and new_enum is not None:
        _add(out, "enum_narrowed", location, "enum introduced")
    elif old_enum is not None and new_enum is None:
        _add(out, "enum_widened", location, "enum dropped")
    elif old_enum is not None and new_enum is not None:
        if old_enum - new_enum:
            _add(out, "enum_narrowed", location, f"enum values removed: {sorted(old_enum - new_enum)}")
        if new_enum - old_enum:
            _add(out, "enum_widened", location, f"enum values added: {sorted(new_enum - old_enum)}")

    old_props = _mapping(old.get("properties"))
    new_props = _mapping(new.get("properties"))
    old_req = set(old.get("required") or []) if isinstance(old.get("required"), list) else set()
    new_req = set(new.get("required") or []) if isinstance(new.get("required"), list) else set()

    for name in sorted(set(old_props) | set(new_props)):
        child = f"{location}/{name}"
        if name not in new_props:
            if side == "response":
                _add(out, "response_property_removed", child, "property removed")
            else:
                _add(out, "request_field_removed", child, "request field removed")
        elif name not in old_props:
            if side == "request" and name in new_req:
                _add(out, "request_field_required_added", child, "new required request field")
            elif side == "request":
                _add(out, "request_field_added", child, "new optional request field")
            else:
                _add(out, "response_property_added", child, "new response property")
        else:
            if side == "request" and name in new_req and name not in old_req:
                _add(out, "request_field_required_added", child, "request field became required")
            elif side == "request" and name in old_req and name not in new_req:
                _add(out, "request_field_required_removed", child, "request field became optional")
            _diff_schema(_mapping(old_props[name]), _mapping(new_props[name]), child, side, out)

    old_items = old.get("items")
    new_items = new.get("items")
    if isinstance(old_items, dict) and isinstance(new_items, dict):
        _diff_schema(old_items, new_items, f"{location}/items", side, out)

    old_add = old.get("additionalProperties")
    new_add = new.get("additionalProperties")
    if isinstance(old_add, dict) and isinstance(new_add, dict):
        _diff_schema(old_add, new_add, f"{location}/additionalProperties", side, out)
