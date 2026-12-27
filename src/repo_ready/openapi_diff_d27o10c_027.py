"""Compare two OpenAPI 3.x documents and classify breaking API changes.

Pure standard library.  :func:`compare_openapi` takes the base and the
candidate document (mappings, as returned by :func:`json.loads`) and returns
an :class:`OpenApiDiffReport` holding one :class:`OpenApiChange` per
difference together with the gate verdict ``has_breaking_changes``.

Supported subset
----------------
The comparison covers paths, HTTP methods, parameters (identified by
``in`` and ``name``; path-level parameters are merged into each operation),
request bodies, response status codes, and the schemas of request bodies,
parameters and responses per media type.  Schemas are compared through
``properties``, ``required``, ``enum``, ``type`` and ``items``, recursively.
Local ``$ref`` pointers (``#/...``) are resolved in each document.
``allOf``/``oneOf``/``anyOf`` are not merged; they are ignored.

Classification
--------------
Breaking (``breaking=True``):

* removed path, removed operation, removed response status code
* removed media type, removed or newly required request body
* removed parameter; parameter that becomes required (including a new
  required parameter)
* removed request field; request field that becomes required (including a
  new required field)
* removed response property; response property that becomes optional
* a changed ``type`` on a parameter, request field or response property
  (only when both sides declare a type)
* an ``enum`` that narrows: a value removed, or an enum added where the
  base had none, on a parameter, request field or response property

Non-breaking (``breaking=False``):

* added path, operation, response status code, media type
* added optional parameter, optional request field, response property
  (any added response property is non-breaking)
* parameter, request field or request body that becomes optional
* response property that becomes required
* an enum that widens: a value added, or an enum removed entirely

Changes are sorted by path, method (in :data:`HTTP_METHODS` order), status,
kind, target and message, so the result depends only on the documents'
contents, not on dict ordering.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import asdict, dataclass

__all__ = [
    "HTTP_METHODS",
    "OpenApiChange",
    "OpenApiDiffReport",
    "compare_openapi",
]

#: Keys of an OpenAPI path item that declare operations, in report order.
HTTP_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")
_METHOD_ORDER = {method: index for index, method in enumerate(HTTP_METHODS)}

_MAX_REF_HOPS = 32


@dataclass(frozen=True)
class OpenApiChange:
    """One difference between the base and the candidate document.

    ``method`` is the lower-case HTTP method, ``None`` for path-level kinds.
    ``status`` is the response status code (as text), ``None`` otherwise.
    ``target`` names the subject: ``in:name`` for a parameter, the dotted
    field path (``address.zip``, arrays shown as ``tags[]``) for a schema
    property, the media type for media-type kinds, and ``""`` otherwise.
    ``breaking`` is the classification described in the module docstring.
    """

    kind: str
    breaking: bool
    path: str
    method: str | None
    status: str | None
    target: str
    message: str

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class OpenApiDiffReport:
    """Sorted changes plus the gate verdict."""

    changes: tuple[OpenApiChange, ...]

    @property
    def has_breaking_changes(self) -> bool:
        return any(change.breaking for change in self.changes)

    @property
    def breaking_changes(self) -> tuple[OpenApiChange, ...]:
        return tuple(change for change in self.changes if change.breaking)

    def to_dict(self) -> dict[str, object]:
        return {
            "has_breaking_changes": self.has_breaking_changes,
            "changes": [change.to_dict() for change in self.changes],
        }


class _Context:
    """Per-operation (or per-document) state shared by the comparison helpers."""

    def __init__(self, base_doc: Mapping, cand_doc: Mapping, path: str,
                 method: str | None, status: str | None,
                 changes: list[OpenApiChange]) -> None:
        self.base_doc = base_doc
        self.cand_doc = cand_doc
        self.path = path
        self.method = method
        self.status = status
        self.changes = changes
        self.visiting: set[tuple[int, int]] = set()

    def add(self, kind: str, breaking: bool, target: str, message: str) -> None:
        self.changes.append(OpenApiChange(
            kind=kind, breaking=breaking, path=self.path, method=self.method,
            status=self.status, target=target, message=message,
        ))


def _resolve(doc: Mapping, node: object) -> object:
    """Follow local ``$ref`` pointers until a plain node is reached."""
    hops = 0
    while isinstance(node, Mapping) and "$ref" in node:
        hops += 1
        if hops > _MAX_REF_HOPS:
            raise ValueError("$ref chain is too long or cyclic")
        ref = node["$ref"]
        if not isinstance(ref, str) or not ref.startswith("#/"):
            raise ValueError(f"unsupported $ref: {ref!r}")
        current: object = doc
        for segment in ref[2:].split("/"):
            key = segment.replace("~1", "/").replace("~0", "~")
            if not isinstance(current, Mapping) or key not in current:
                raise ValueError(f"unresolvable $ref: {ref!r}")
            current = current[key]
        node = current
    return node


def _as_mapping(value: object, label: str) -> Mapping:
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise ValueError(f"{label} must be an object")
    return value


def _enum_values(schema: Mapping) -> list[object] | None:
    values = schema.get("enum")
    if values is None:
        return None
    if not isinstance(values, list):
        raise ValueError("enum must be a list")
    return values


def _key(value: object) -> str:
    return json.dumps(value, sort_keys=True, default=str)


def _compare_enum(ctx: _Context, base: Mapping, cand: Mapping, prefix: str,
                  target: str) -> None:
    base_values = _enum_values(base)
    cand_values = _enum_values(cand)
    if base_values is None and cand_values is None:
        return
    if base_values is None:
        ctx.add(f"{prefix}_enum_narrowed", True, target,
                f"enum added to {target or 'body'}: {_describe(cand_values)}")
        return
    if cand_values is None:
        ctx.add(f"{prefix}_enum_widened", False, target,
                f"enum removed from {target or 'body'}")
        return
    base_keys = {_key(value) for value in base_values}
    cand_keys = {_key(value) for value in cand_values}
    removed = [value for value in base_values if _key(value) not in cand_keys]
    added = [value for value in cand_values if _key(value) not in base_keys]
    if removed:
        ctx.add(f"{prefix}_enum_narrowed", True, target,
                f"enum values removed from {target or 'body'}: {_describe(removed)}")
    if added:
        ctx.add(f"{prefix}_enum_widened", False, target,
                f"enum values added to {target or 'body'}: {_describe(added)}")


def _describe(values: list[object]) -> str:
    return ", ".join(sorted(_key(value) for value in values))


def _compare_type(ctx: _Context, base: Mapping, cand: Mapping, prefix: str,
                  target: str) -> None:
    base_type = base.get("type")
    cand_type = cand.get("type")
    if base_type is None or cand_type is None or base_type == cand_type:
        return
    ctx.add(f"{prefix}_type_changed", True, target,
            f"type of {target or 'body'} changed from {base_type} to {cand_type}")


def _join(parent: str, name: str) -> str:
    return f"{parent}.{name}" if parent else name


def _diff_schema(ctx: _Context, base_node: object, cand_node: object,
                 prefix: str, target: str) -> None:
    """Compare two schemas.  ``prefix`` is ``request_field`` or ``response_property``."""
    base = _resolve(ctx.base_doc, base_node)
    cand = _resolve(ctx.cand_doc, cand_node)
    if not isinstance(base, Mapping) or not isinstance(cand, Mapping):
        return
    guard = (id(base), id(cand))
    if guard in ctx.visiting:
        return
    ctx.visiting.add(guard)
    try:
        _compare_type(ctx, base, cand, prefix, target)
        _compare_enum(ctx, base, cand, prefix, target)
        _diff_properties(ctx, base, cand, prefix, target)
        base_items = base.get("items")
        cand_items = cand.get("items")
        if base_items is not None and cand_items is not None:
            _diff_schema(ctx, base_items, cand_items, prefix, f"{target}[]")
    finally:
        ctx.visiting.discard(guard)


def _diff_properties(ctx: _Context, base: Mapping, cand: Mapping, prefix: str,
                     target: str) -> None:
    base_props = _as_mapping(base.get("properties"), "properties")
    cand_props = _as_mapping(cand.get("properties"), "properties")
    base_required = set(base.get("required") or ())
    cand_required = set(cand.get("required") or ())
    is_request = prefix == "request_field"

    for name in sorted(set(base_props) | set(cand_props)):
        field = _join(target, name)
        if name not in cand_props:
            ctx.add(f"{prefix}_removed", True, field,
                    f"{'request field' if is_request else 'response property'} "
                    f"{field} removed")
            continue
        if name not in base_props:
            breaking = is_request and name in cand_required
            kind = f"{prefix}_added"
            ctx.add(kind, breaking, field,
                    f"{'required' if name in cand_required else 'optional'} "
                    f"{prefix.replace('_', ' ')} {field} added")
            continue
        was_required = name in base_required
        now_required = name in cand_required
        if was_required != now_required:
            if now_required:
                breaking = is_request
                ctx.add(f"{prefix}_required", breaking, field,
                        f"{prefix.replace('_', ' ')} {field} became required")
            else:
                breaking = not is_request
                ctx.add(f"{prefix}_optional", breaking, field,
                        f"{prefix.replace('_', ' ')} {field} became optional")
        _diff_schema(ctx, base_props[name], cand_props[name], prefix, field)


def _effective_parameters(doc: Mapping, path_item: Mapping, operation: Mapping,
                          path: str, method: str) -> dict[tuple[str, str], Mapping]:
    merged: dict[tuple[str, str], Mapping] = {}
    for source in (path_item.get("parameters"), operation.get("parameters")):
        if source is None:
            continue
        if not isinstance(source, list):
            raise ValueError(f"parameters of {method.upper()} {path} must be a list")
        for raw in source:
            param = _resolve(doc, raw)
            if not isinstance(param, Mapping) or "name" not in param or "in" not in param:
                raise ValueError(f"invalid parameter in {method.upper()} {path}")
            merged[(str(param["in"]), str(param["name"]))] = param
    return merged


def _is_required_parameter(param: Mapping) -> bool:
    return param["in"] == "path" or param.get("required") is True


def _diff_parameters(ctx: _Context, base_doc_params: Mapping, cand_doc_params: Mapping) -> None:
    for key in sorted(set(base_doc_params) | set(cand_doc_params)):
        location, name = key
        target = f"{location}:{name}"
        if key not in cand_doc_params:
            ctx.add("parameter_removed", True, target, f"parameter {target} removed")
            continue
        cand_param = cand_doc_params[key]
        if key not in base_doc_params:
            required = _is_required_parameter(cand_param)
            ctx.add("parameter_added", required, target,
                    f"{'required' if required else 'optional'} parameter {target} added")
            continue
        base_param = base_doc_params[key]
        was_required = _is_required_parameter(base_param)
        now_required = _is_required_parameter(cand_param)
        if was_required != now_required:
            if now_required:
                ctx.add("parameter_required", True, target,
                        f"parameter {target} became required")
            else:
                ctx.add("parameter_optional", False, target,
                        f"parameter {target} became optional")
        base_schema = base_param.get("schema")
        cand_schema = cand_param.get("schema")
        if base_schema is None or cand_schema is None:
            continue
        base_resolved = _resolve(ctx.base_doc, base_schema)
        cand_resolved = _resolve(ctx.cand_doc, cand_schema)
        if not isinstance(base_resolved, Mapping) or not isinstance(cand_resolved, Mapping):
            continue
        _compare_type(ctx, base_resolved, cand_resolved, "parameter", target)
        _compare_enum(ctx, base_resolved, cand_resolved, "parameter", target)


def _content_schemas(doc: Mapping, holder: Mapping, label: str) -> dict[str, object]:
    content = _as_mapping(holder.get("content"), f"{label} content")
    schemas: dict[str, object] = {}
    for media_type, media in content.items():
        media_obj = _as_mapping(_resolve(doc, media), f"{label} media type {media_type}")
        schemas[str(media_type)] = media_obj.get("schema") or {}
    return schemas


def _diff_content(ctx: _Context, base_holder: Mapping, cand_holder: Mapping,
                  prefix: str) -> None:
    """Compare media types and their schemas.  ``prefix`` selects the field kinds."""
    base_schemas = _content_schemas(ctx.base_doc, base_holder, prefix)
    cand_schemas = _content_schemas(ctx.cand_doc, cand_holder, prefix)
    side = "request body" if prefix == "request" else "response"
    for media_type in sorted(set(base_schemas) | set(cand_schemas)):
        if media_type not in cand_schemas:
            ctx.add(f"{prefix}_media_type_removed", True, media_type,
                    f"{side} media type {media_type} removed")
            continue
        if media_type not in base_schemas:
            ctx.add(f"{prefix}_media_type_added", False, media_type,
                    f"{side} media type {media_type} added")
            continue
        field_prefix = "request_field" if prefix == "request" else "response_property"
        _diff_schema(ctx, base_schemas[media_type], cand_schemas[media_type],
                     field_prefix, "")


def _diff_request_body(ctx: _Context, base_op: Mapping, cand_op: Mapping) -> None:
    base_body = _resolve(ctx.base_doc, base_op.get("requestBody"))
    cand_body = _resolve(ctx.cand_doc, cand_op.get("requestBody"))
    if base_body is None and cand_body is None:
        return
    if base_body is None:
        required = _as_mapping(cand_body, "requestBody").get("required") is True
        ctx.add("request_body_added", required, "",
                f"{'required' if required else 'optional'} request body added")
        return
    if cand_body is None:
        ctx.add("request_body_removed", True, "", "request body removed")
        return
    base_body = _as_mapping(base_body, "requestBody")
    cand_body = _as_mapping(cand_body, "requestBody")
    was_required = base_body.get("required") is True
    now_required = cand_body.get("required") is True
    if was_required != now_required:
        if now_required:
            ctx.add("request_body_required", True, "", "request body became required")
        else:
            ctx.add("request_body_optional", False, "", "request body became optional")
    _diff_content(ctx, base_body, cand_body, "request")


def _diff_responses(ctx: _Context, base_op: Mapping, cand_op: Mapping) -> None:
    base_responses = {str(k): v for k, v in _as_mapping(base_op.get("responses"), "responses").items()}
    cand_responses = {str(k): v for k, v in _as_mapping(cand_op.get("responses"), "responses").items()}
    for status in sorted(set(base_responses) | set(cand_responses)):
        response_ctx = _Context(ctx.base_doc, ctx.cand_doc, ctx.path, ctx.method,
                                status, ctx.changes)
        if status not in cand_responses:
            response_ctx.add("response_status_removed", True, "",
                             f"response status {status} removed")
            continue
        if status not in base_responses:
            response_ctx.add("response_status_added", False, "",
                             f"response status {status} added")
            continue
        base_resp = _as_mapping(_resolve(ctx.base_doc, base_responses[status]),
                                f"response {status}")
        cand_resp = _as_mapping(_resolve(ctx.cand_doc, cand_responses[status]),
                                f"response {status}")
        _diff_content(response_ctx, base_resp, cand_resp, "response")


def _operations(path_item: Mapping, path: str) -> dict[str, Mapping]:
    operations: dict[str, Mapping] = {}
    for method in HTTP_METHODS:
        if method in path_item:
            operations[method] = _as_mapping(path_item[method], f"{method.upper()} {path}")
    return operations


def _compare_operation(base_doc: Mapping, cand_doc: Mapping, path: str, method: str,
                       base_item: Mapping, cand_item: Mapping,
                       base_op: Mapping, cand_op: Mapping,
                       changes: list[OpenApiChange]) -> None:
    ctx = _Context(base_doc, cand_doc, path, method, None, changes)
    _diff_parameters(
        ctx,
        _effective_parameters(base_doc, base_item, base_op, path, method),
        _effective_parameters(cand_doc, cand_item, cand_op, path, method),
    )
    _diff_request_body(ctx, base_op, cand_op)
    _diff_responses(ctx, base_op, cand_op)


def _path_items(doc: Mapping) -> dict[str, Mapping]:
    paths = _as_mapping(doc.get("paths"), "paths")
    items: dict[str, Mapping] = {}
    for path, raw in paths.items():
        items[str(path)] = _as_mapping(_resolve(doc, raw), f"path item {path}")
    return items


def compare_openapi(base: Mapping, candidate: Mapping) -> OpenApiDiffReport:
    """Compare ``base`` with ``candidate`` and return the sorted, classified changes."""
    if not isinstance(base, Mapping) or not isinstance(candidate, Mapping):
        raise TypeError("base and candidate must be OpenAPI documents (mappings)")
    base_items = _path_items(base)
    cand_items = _path_items(candidate)
    changes: list[OpenApiChange] = []

    for path in sorted(set(base_items) | set(cand_items)):
        if path not in cand_items:
            changes.append(OpenApiChange(
                "path_removed", True, path, None, None, "",
                f"path {path} removed"))
            continue
        if path not in base_items:
            changes.append(OpenApiChange(
                "path_added", False, path, None, None, "",
                f"path {path} added"))
            continue
        base_item = base_items[path]
        cand_item = cand_items[path]
        base_ops = _operations(base_item, path)
        cand_ops = _operations(cand_item, path)
        for method in sorted(set(base_ops) | set(cand_ops), key=_METHOD_ORDER.__getitem__):
            if method not in cand_ops:
                changes.append(OpenApiChange(
                    "operation_removed", True, path, method, None, "",
                    f"operation {method.upper()} {path} removed"))
                continue
            if method not in base_ops:
                changes.append(OpenApiChange(
                    "operation_added", False, path, method, None, "",
                    f"operation {method.upper()} {path} added"))
                continue
            _compare_operation(base, candidate, path, method, base_item, cand_item,
                               base_ops[method], cand_ops[method], changes)

    changes.sort(key=_sort_key)
    return OpenApiDiffReport(changes=tuple(changes))


def _sort_key(change: OpenApiChange) -> tuple[str, int, str, str, str, str]:
    method_index = _METHOD_ORDER[change.method] if change.method else -1
    return (change.path, method_index, change.status or "", change.kind,
            change.target, change.message)
