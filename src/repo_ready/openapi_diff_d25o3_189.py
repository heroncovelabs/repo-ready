"""Breaking vs non-breaking comparison for a subset of OpenAPI 3.x documents.

``diff_openapi(base, candidate)`` compares two already-parsed OpenAPI dicts and
reports:

* removed paths/methods (breaking) and added ones (non-breaking);
* parameters: a newly required parameter (or an optional one becoming required)
  is breaking; a newly added optional parameter is non-breaking; a removed
  parameter is non-breaking;
* request bodies: newly required body, removed media types (breaking);
* request schema fields: a new required field, or an optional field becoming
  required, is breaking; a new optional field is non-breaking;
* response status codes: removed codes and removed response media types are
  breaking; added ones are non-breaking;
* response schema fields: a removed property is breaking; an added one is
  non-breaking;
* enums: any value removed from (or any enum introduced on) a schema is a
  narrowing and therefore breaking;
* a changed schema ``type`` is breaking;
* nested object properties and array ``items`` are compared recursively.

Only inline schemas are inspected; ``$ref`` pointers are not resolved.
Changes are returned sorted, so output is deterministic.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

HTTP_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")

REQUEST = "request"
RESPONSE = "response"


@dataclass(frozen=True)
class Change:
    """One detected difference between base and candidate."""

    kind: str
    path: str
    method: str
    location: str
    breaking: bool
    detail: str


@dataclass(frozen=True)
class OpenAPIDiffReport:
    """Sorted change records plus the gate verdict."""

    changes: tuple[Change, ...]
    has_breaking_changes: bool = field(init=False)

    def __post_init__(self) -> None:
        verdict = any(change.breaking for change in self.changes)
        object.__setattr__(self, "has_breaking_changes", verdict)

    @property
    def breaking_changes(self) -> tuple[Change, ...]:
        return tuple(change for change in self.changes if change.breaking)

    @property
    def non_breaking_changes(self) -> tuple[Change, ...]:
        return tuple(change for change in self.changes if not change.breaking)


def diff_openapi(base: Mapping[str, Any], candidate: Mapping[str, Any]) -> OpenAPIDiffReport:
    """Compare two OpenAPI documents and classify each change.

    Raises ``TypeError`` when a document or one of the structures the
    comparator reads (paths, path items, operations, parameters, schemas,
    ``required``/``enum`` lists) has the wrong shape.
    """
    base_paths = _paths_of(base, "base")
    cand_paths = _paths_of(candidate, "candidate")

    changes: list[Change] = []
    for path in sorted(set(base_paths) | set(cand_paths), key=str):
        base_item = _mapping(base_paths.get(path, {}), f"paths.{path}")
        cand_item = _mapping(cand_paths.get(path, {}), f"paths.{path}")
        base_ops = _operations(base_item, path)
        cand_ops = _operations(cand_item, path)

        if path not in cand_paths:
            for method in sorted(base_ops):
                changes.append(_change("endpoint.removed", path, method, "", True,
                                       f"{method.upper()} {path} was removed"))
            continue
        if path not in base_paths:
            for method in sorted(cand_ops):
                changes.append(_change("endpoint.added", path, method, "", False,
                                       f"{method.upper()} {path} was added"))
            continue

        for method in sorted(set(base_ops) | set(cand_ops)):
            if method not in cand_ops:
                changes.append(_change("endpoint.removed", path, method, "", True,
                                       f"{method.upper()} {path} was removed"))
            elif method not in base_ops:
                changes.append(_change("endpoint.added", path, method, "", False,
                                       f"{method.upper()} {path} was added"))
            else:
                changes.extend(_diff_operation(path, method, base_ops[method], cand_ops[method]))

    ordered = tuple(sorted(changes, key=_change_key))
    return OpenAPIDiffReport(changes=ordered)


def _change(kind: str, path: str, method: str, location: str, breaking: bool, detail: str) -> Change:
    return Change(kind=kind, path=path, method=method, location=location,
                  breaking=breaking, detail=detail)


def _change_key(change: Change) -> tuple[str, str, str, str, str, bool]:
    return (change.path, change.method, change.location, change.kind, change.detail, change.breaking)


def _mapping(value: Any, where: str) -> dict:
    if not isinstance(value, Mapping):
        raise TypeError(f"{where} must be a mapping, got {type(value).__name__}")
    return dict(value)


def _list(value: Any, where: str) -> list:
    if not isinstance(value, list):
        raise TypeError(f"{where} must be a list, got {type(value).__name__}")
    return value


def _operations(item: dict, path: str) -> dict[str, dict]:
    ops: dict[str, dict] = {}
    for method in HTTP_METHODS:
        if method in item:
            ops[method] = _mapping(item[method], f"paths.{path}.{method}")
    return ops


def _diff_operation(path: str, method: str, base_op: dict, cand_op: dict) -> list[Change]:
    out: list[Change] = []
    _diff_parameters(path, method, base_op, cand_op, out)
    _diff_request_body(path, method, base_op, cand_op, out)
    _diff_responses(path, method, base_op, cand_op, out)
    return out


def _diff_parameters(path: str, method: str, base_op: dict, cand_op: dict, out: list[Change]) -> None:
    base_params = _parameter_map(base_op, path, method)
    cand_params = _parameter_map(cand_op, path, method)
    for key in sorted(set(base_params) | set(cand_params)):
        location = f"parameters.{key[0]}.{key[1]}"
        if key not in cand_params:
            out.append(_change("parameter.removed", path, method, location, False,
                               f"parameter {key[1]!r} in {key[0]} was removed"))
        elif key not in base_params:
            if cand_params[key].get("required") is True:
                out.append(_change("parameter.required_added", path, method, location, True,
                                   f"required parameter {key[1]!r} in {key[0]} was added"))
            else:
                out.append(_change("parameter.added", path, method, location, False,
                                   f"optional parameter {key[1]!r} in {key[0]} was added"))
        elif _is_required(cand_params[key]) and not _is_required(base_params[key]):
            out.append(_change("parameter.became_required", path, method, location, True,
                               f"parameter {key[1]!r} in {key[0]} became required"))
        elif _is_required(base_params[key]) and not _is_required(cand_params[key]):
            out.append(_change("parameter.became_optional", path, method, location, False,
                               f"parameter {key[1]!r} in {key[0]} became optional"))


def _parameter_map(op: dict, path: str, method: str) -> dict[tuple[str, str], dict]:
    result: dict[tuple[str, str], dict] = {}
    raw = _list(op.get("parameters", []), f"paths.{path}.{method}.parameters")
    for entry in raw:
        param = _mapping(entry, f"paths.{path}.{method}.parameters[]")
        name = param.get("name")
        where = param.get("in")
        if not isinstance(name, str) or not isinstance(where, str):
            raise TypeError(f"paths.{path}.{method}: parameter needs string 'name' and 'in'")
        result[(where, name)] = param
    return result


def _is_required(param: dict) -> bool:
    return param.get("required") is True


def _paths_of(doc: Mapping[str, Any], label: str) -> dict:
    if not isinstance(doc, Mapping):
        raise TypeError(f"{label} document must be a mapping, got {type(doc).__name__}")
    paths = doc.get("paths")
    if paths is None:
        return {}
    return _mapping(paths, f"{label}.paths")


def _media_schema(content: Any, where: str) -> dict[str, dict]:
    """Map media type -> schema dict for a ``content`` object."""
    content = _mapping(content or {}, f"{where}.content")
    result: dict[str, dict] = {}
    for media, entry in content.items():
        entry = _mapping(entry or {}, f"{where}.content.{media}")
        schema = entry.get("schema")
        result[str(media)] = _mapping(schema, f"{where}.content.{media}.schema") if schema is not None else {}
    return result


def _diff_request_body(path: str, method: str, base_op: dict, cand_op: dict, out: list[Change]) -> None:
    base_body = _mapping(base_op.get("requestBody") or {}, f"paths.{path}.{method}.requestBody")
    cand_body = _mapping(cand_op.get("requestBody") or {}, f"paths.{path}.{method}.requestBody")
    base_required = base_body.get("required") is True
    cand_required = cand_body.get("required") is True
    if cand_required and not base_required:
        out.append(_change("request_body.became_required", path, method, "requestBody", True,
                           "request body became required"))
    elif base_required and not cand_required:
        out.append(_change("request_body.became_optional", path, method, "requestBody", False,
                           "request body became optional"))

    base_media = _media_schema(base_body.get("content"), f"paths.{path}.{method}.requestBody")
    cand_media = _media_schema(cand_body.get("content"), f"paths.{path}.{method}.requestBody")
    for media in sorted(set(base_media) | set(cand_media)):
        location = f"requestBody.{media}"
        if media not in cand_media:
            out.append(_change("request_body.media_removed", path, method, location, True,
                               f"request media type {media!r} was removed"))
        elif media not in base_media:
            out.append(_change("request_body.media_added", path, method, location, False,
                               f"request media type {media!r} was added"))
        else:
            _diff_schema(base_media[media], cand_media[media], path, method, location,
                         REQUEST, out)


def _diff_responses(path: str, method: str, base_op: dict, cand_op: dict, out: list[Change]) -> None:
    base_resp = _mapping(base_op.get("responses") or {}, f"paths.{path}.{method}.responses")
    cand_resp = _mapping(cand_op.get("responses") or {}, f"paths.{path}.{method}.responses")
    for code in sorted(set(base_resp) | set(cand_resp), key=str):
        location = f"responses.{code}"
        if code not in cand_resp:
            out.append(_change("response.removed", path, method, location, True,
                               f"response status {code} was removed"))
            continue
        if code not in base_resp:
            out.append(_change("response.added", path, method, location, False,
                               f"response status {code} was added"))
            continue
        base_media = _media_schema(_mapping(base_resp[code] or {}, location).get("content"), f"paths.{path}.{method}.{location}")
        cand_media = _media_schema(_mapping(cand_resp[code] or {}, location).get("content"), f"paths.{path}.{method}.{location}")
        for media in sorted(set(base_media) | set(cand_media)):
            loc = f"{location}.{media}"
            if media not in cand_media:
                out.append(_change("response.media_removed", path, method, loc, True,
                                   f"response media type {media!r} for status {code} was removed"))
            elif media not in base_media:
                out.append(_change("response.media_added", path, method, loc, False,
                                   f"response media type {media!r} for status {code} was added"))
            else:
                _diff_schema(base_media[media], cand_media[media], path, method, loc,
                             RESPONSE, out)


def _diff_schema(base_s: dict, cand_s: dict, path: str, method: str, location: str,
                 side: str, out: list[Change]) -> None:
    """Recursively compare inline schemas.

    ``side`` is REQUEST or RESPONSE and decides how property changes are read:
    requests break when a field becomes required, responses break when a
    property disappears.
    """
    base_type = base_s.get("type")
    cand_type = cand_s.get("type")
    if base_type is not None and cand_type is not None and base_type != cand_type:
        out.append(_change("schema.type_changed", path, method, location, True,
                           f"type changed from {base_type!r} to {cand_type!r}"))

    base_enum = _enum_values(base_s, location)
    cand_enum = _enum_values(cand_s, location)
    if cand_enum is not None:
        if base_enum is None:
            out.append(_change("schema.enum_narrowed", path, method, location, True,
                               "enum constraint was introduced"))
        else:
            removed = [v for v in base_enum if v not in cand_enum]
            if removed:
                out.append(_change("schema.enum_narrowed", path, method, location, True,
                                   f"enum values removed: {_fmt(removed)}"))
            added = [v for v in cand_enum if v not in base_enum]
            if added:
                out.append(_change("schema.enum_widened", path, method, location, False,
                                   f"enum values added: {_fmt(added)}"))

    base_props = _properties(base_s, location)
    cand_props = _properties(cand_s, location)
    base_req = _required_set(base_s, location)
    cand_req = _required_set(cand_s, location)

    for name in sorted(set(base_props) | set(cand_props)):
        loc = f"{location}.{name}"
        if name not in cand_props:
            if side == RESPONSE:
                out.append(_change("response.property_removed", path, method, loc, True,
                                   f"response property {name!r} was removed"))
            else:
                out.append(_change("request.property_removed", path, method, loc, False,
                                   f"request property {name!r} was removed"))
            continue
        if name not in base_props:
            if side == REQUEST and name in cand_req:
                out.append(_change("request.field_required_added", path, method, loc, True,
                                   f"new required field {name!r} was added"))
            elif side == REQUEST:
                out.append(_change("request.field_added", path, method, loc, False,
                                   f"optional field {name!r} was added"))
            else:
                out.append(_change("response.property_added", path, method, loc, False,
                                   f"response property {name!r} was added"))
            continue
        if name in cand_req and name not in base_req:
            if side == REQUEST:
                out.append(_change("request.field_became_required", path, method, loc, True,
                                   f"field {name!r} became required"))
            else:
                out.append(_change("response.property_became_required", path, method, loc, False,
                                   f"response property {name!r} became required"))
        elif name in base_req and name not in cand_req and side == RESPONSE:
            out.append(_change("response.property_became_optional", path, method, loc, True,
                               f"response property {name!r} became optional"))
        _diff_schema(base_props[name], cand_props[name], path, method, loc, side, out)

    base_items = base_s.get("items")
    cand_items = cand_s.get("items")
    if base_items is not None and cand_items is not None:
        _diff_schema(_mapping(base_items, f"{location}.items"),
                     _mapping(cand_items, f"{location}.items"),
                     path, method, f"{location}[]", side, out)


def _properties(schema: dict, location: str) -> dict[str, dict]:
    props = _mapping(schema.get("properties") or {}, f"{location}.properties")
    return {str(name): _mapping(value, f"{location}.properties.{name}") for name, value in props.items()}


def _required_set(schema: dict, location: str) -> set[str]:
    raw = schema.get("required") or []
    _list(raw, f"{location}.required")
    for item in raw:
        if not isinstance(item, str):
            raise TypeError(f"{location}.required entries must be strings")
    return set(raw)


def _enum_values(schema: dict, location: str) -> list | None:
    if "enum" not in schema:
        return None
    return list(_list(schema["enum"], f"{location}.enum"))


def _fmt(values: list) -> str:
    return ", ".join(repr(v) for v in values)
