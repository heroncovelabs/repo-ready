"""Compare two OpenAPI 3.x documents and classify each change as breaking or not.

Pure standard library.  :func:`compare_openapi_specs` walks the ``paths`` of a
base document and a candidate document and returns a :class:`DiffResult` that
holds one :class:`ChangeRecord` per difference, sorted deterministically, plus
the gate verdict ``has_breaking_changes``.

Covered subset, per path and HTTP method:

* paths and methods (added or removed);
* parameters (effective parameters: path-level overridden by operation-level,
  matched by ``(in, name)``; local ``$ref`` resolved);
* request body and its media-type schemas;
* response status codes, their media types and their schemas.

Schemas are compared recursively through ``properties``, ``items`` and local
``$ref`` pointers.  ``type``, ``enum`` and ``required`` are compared; other
keywords (``allOf``, ``oneOf``, ``format``, ...) are ignored.

Classification (``breaking`` flag in parentheses):

=====================  =========================================================
kind                   meaning
=====================  =========================================================
path_removed (yes)     endpoint path no longer declared
path_added (no)        endpoint path newly declared
method_removed (yes)   operation no longer declared on a kept path
method_added (no)      operation newly declared on a kept path
parameter_removed (no) parameter no longer declared
parameter_added        new parameter: breaking when required, otherwise not
parameter_required     optional parameter became required (yes)
parameter_optional     required parameter became optional (no)
request_body_added     request body newly declared: breaking when required
request_body_removed   request body no longer declared (no)
request_body_required  optional request body became required (yes)
request_body_optional  required request body became optional (no)
media_type_removed     media type no longer accepted or returned (yes)
media_type_added       media type newly accepted or returned (no)
status_removed         response status code no longer declared (yes)
status_added           response status code newly declared (no)
field_added            new schema property: breaking in requests when required
field_removed          schema property removed: breaking in responses (yes),
                       not in requests (no)
field_required         property became required: breaking in requests (yes),
                       not in responses (no)
field_optional         property became optional: breaking in responses (yes),
                       not in requests (no)
type_changed           ``type`` changed between two declared types (yes)
enum_narrowed          allowed values removed, or an enum added to a schema
                       that had none (yes), in requests and responses alike
enum_widened           allowed values added, or an enum removed (no)
=====================  =========================================================

Direction matters for schema fields: in a request a field is something the
client sends, in a response it is something the server promises.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass, field

__all__ = [
    "HTTP_METHODS",
    "ChangeRecord",
    "DiffResult",
    "compare_openapi_specs",
]

#: Keys of an OpenAPI path item that declare operations, in report order.
HTTP_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")
_METHOD_ORDER = {method: index for index, method in enumerate(HTTP_METHODS)}

_REQUEST = "request"
_RESPONSE = "response"


@dataclass(frozen=True)
class ChangeRecord:
    """One difference between the base and candidate documents.

    ``method`` is the lower-case HTTP method, ``None`` for path-level changes.
    ``location`` is the parameter ``in`` value, ``request_body`` or
    ``response <status>``; ``None`` for path and method changes.
    ``name`` is the parameter name or dotted schema field path (``tags[]``,
    ``owner.id``); ``None`` when the change is about the whole object.
    """

    kind: str
    breaking: bool
    path: str
    method: str | None
    location: str | None
    name: str | None
    detail: str

    def to_dict(self) -> dict[str, object]:
        return {
            "kind": self.kind,
            "breaking": self.breaking,
            "path": self.path,
            "method": self.method,
            "location": self.location,
            "name": self.name,
            "detail": self.detail,
        }


@dataclass(frozen=True)
class DiffResult:
    """Sorted change records and the gate verdict."""

    changes: tuple[ChangeRecord, ...] = field(default=())
    has_breaking_changes: bool = False

    @property
    def breaking_changes(self) -> tuple[ChangeRecord, ...]:
        return tuple(change for change in self.changes if change.breaking)


def _sort_key(change: ChangeRecord) -> tuple:
    return (
        change.path,
        -1 if change.method is None else _METHOD_ORDER[change.method],
        change.location or "",
        change.name or "",
        change.kind,
        change.detail,
    )


def _check_document(document: object, label: str) -> Mapping:
    if not isinstance(document, Mapping):
        raise TypeError(f"{label} must be a mapping, got {type(document).__name__}")
    return document


def _resolve(document: Mapping, node: object, label: str) -> object:
    """Follow local ``$ref`` pointers in ``node`` against ``document``."""
    seen: set[str] = set()
    while isinstance(node, Mapping) and "$ref" in node:
        ref = node["$ref"]
        if not isinstance(ref, str) or not ref.startswith("#/"):
            raise ValueError(f"{label}: only local $ref pointers are supported, got {ref!r}")
        if ref in seen:
            raise ValueError(f"{label}: circular $ref {ref!r}")
        seen.add(ref)
        target: object = document
        for token in ref[2:].split("/"):
            token = token.replace("~1", "/").replace("~0", "~")
            if not isinstance(target, Mapping) or token not in target:
                raise ValueError(f"{label}: unresolved $ref {ref!r}")
            target = target[token]
        node = target
    return node


def _paths(document: Mapping, label: str) -> Mapping:
    paths = document.get("paths") or {}
    if not isinstance(paths, Mapping):
        raise ValueError(f"{label}: 'paths' must be an object")
    for path, item in paths.items():
        if not isinstance(item, Mapping):
            raise ValueError(f"{label}: path item {path!r} must be an object")
    return paths


@dataclass
class _Context:
    """Documents and output for one comparison."""

    base: Mapping
    candidate: Mapping
    path: str
    method: str | None
    out: list[ChangeRecord]

    def record(
        self,
        kind: str,
        breaking: bool,
        location: str | None,
        name: str | None,
        detail: str,
    ) -> None:
        self.out.append(
            ChangeRecord(kind, breaking, self.path, self.method, location, name, detail)
        )


def _parameters(
    document: Mapping, declared: object, label: str
) -> dict[tuple[str, str], Mapping]:
    """Map each parameter's ``(in, name)`` to its resolved object."""
    if declared is None:
        return {}
    if not isinstance(declared, list):
        raise ValueError(f"{label}: 'parameters' must be an array")
    result: dict[tuple[str, str], Mapping] = {}
    for entry in declared:
        parameter = _resolve(document, entry, label)
        if not isinstance(parameter, Mapping):
            raise ValueError(f"{label}: parameter must be an object")
        name, location = parameter.get("name"), parameter.get("in")
        if not isinstance(name, str) or not isinstance(location, str):
            raise ValueError(f"{label}: parameter needs string 'name' and 'in'")
        result[(location, name)] = parameter
    return result


def _effective_parameters(
    document: Mapping, item: Mapping, operation: Mapping, label: str
) -> dict[tuple[str, str], Mapping]:
    shared = _parameters(document, item.get("parameters"), label)
    own = _parameters(document, operation.get("parameters"), f"{label} operation")
    return {**shared, **own}


def _is_required(location: str, parameter: Mapping) -> bool:
    return location == "path" or parameter.get("required") is True


def _enum_values(schema: Mapping) -> dict[str, object] | None:
    """Map canonical JSON text of each enum value to the value, or None."""
    values = schema.get("enum")
    if not isinstance(values, list):
        return None
    return {json.dumps(value, sort_keys=True): value for value in values}


def _join(prefix: str | None, name: str) -> str:
    if not prefix:
        return name
    return f"{prefix}.{name}"


def _compare_schema(
    ctx: _Context,
    direction: str,
    old: object,
    new: object,
    location: str | None,
    prefix: str | None,
    stack: set[tuple[int, int]],
) -> None:
    """Compare two schemas, recording changes under ``location`` and ``prefix``."""
    old = _resolve(ctx.base, old, f"before {ctx.path}")
    new = _resolve(ctx.candidate, new, f"after {ctx.path}")
    if not isinstance(old, Mapping) or not isinstance(new, Mapping):
        return
    pair = (id(old), id(new))
    if pair in stack:
        return
    stack.add(pair)
    try:
        _compare_leaf(ctx, old, new, location, prefix)

        old_props = old.get("properties") or {}
        new_props = new.get("properties") or {}
        if isinstance(old_props, Mapping) and isinstance(new_props, Mapping):
            old_required = set(old.get("required") or [])
            new_required = set(new.get("required") or [])
            for name in sorted(set(old_props) | set(new_props)):
                field_name = _join(prefix, name)
                if name not in new_props:
                    if direction == _REQUEST:
                        ctx.record("field_removed", False, location, field_name,
                                   f"request field {field_name} was removed")
                    else:
                        ctx.record("field_removed", True, location, field_name,
                                   f"response property {field_name} was removed")
                    continue
                if name not in old_props:
                    required = name in new_required
                    breaking = direction == _REQUEST and required
                    ctx.record("field_added", breaking, location, field_name,
                               f"{'required' if required else 'optional'} field "
                               f"{field_name} was added")
                    continue
                was, now = name in old_required, name in new_required
                if not was and now:
                    breaking = direction == _REQUEST
                    ctx.record("field_required", breaking, location, field_name,
                               f"field {field_name} became required")
                elif was and not now:
                    breaking = direction == _RESPONSE
                    ctx.record("field_optional", breaking, location, field_name,
                               f"field {field_name} became optional")
                _compare_schema(ctx, direction, old_props[name], new_props[name],
                                location, field_name, stack)

        old_items, new_items = old.get("items"), new.get("items")
        if isinstance(old_items, Mapping) and isinstance(new_items, Mapping):
            _compare_schema(ctx, direction, old_items, new_items, location,
                            f"{prefix or ''}[]", stack)
    finally:
        stack.discard(pair)


def _compare_leaf(
    ctx: _Context,
    old: Mapping,
    new: Mapping,
    location: str | None,
    prefix: str | None,
) -> None:
    """Compare ``type`` and ``enum`` of one schema node."""
    target = prefix or None
    where = target or "value"
    old_type, new_type = old.get("type"), new.get("type")
    if old_type is not None and new_type is not None and old_type != new_type:
        ctx.record("type_changed", True, location, target,
                   f"{where} changed type from {old_type} to {new_type}")

    old_enum, new_enum = _enum_values(old), _enum_values(new)
    if new_enum is None:
        if old_enum is not None:
            ctx.record("enum_widened", False, location, target,
                       f"{where} no longer restricted to an enum")
        return
    if old_enum is None:
        ctx.record("enum_narrowed", True, location, target,
                   f"{where} was restricted to an enum")
        return
    removed = [old_enum[key] for key in sorted(old_enum) if key not in new_enum]
    added = [new_enum[key] for key in sorted(new_enum) if key not in old_enum]
    if removed:
        ctx.record("enum_narrowed", True, location, target,
                   f"{where} enum lost values {json.dumps(removed)}")
    if added:
        ctx.record("enum_widened", False, location, target,
                   f"{where} enum gained values {json.dumps(added)}")


def _compare_parameters(ctx: _Context, base_params: dict, cand_params: dict) -> None:
    for location, name in sorted(set(base_params) | set(cand_params)):
        key = (location, name)
        if key not in cand_params:
            ctx.record("parameter_removed", False, location, name,
                       f"{location} parameter {name} was removed")
            continue
        if key not in base_params:
            required = _is_required(location, cand_params[key])
            ctx.record("parameter_added", required, location, name,
                       f"{'required' if required else 'optional'} {location} parameter "
                       f"{name} was added")
            continue
        was = _is_required(location, base_params[key])
        now = _is_required(location, cand_params[key])
        if not was and now:
            ctx.record("parameter_required", True, location, name,
                       f"{location} parameter {name} became required")
        elif was and not now:
            ctx.record("parameter_optional", False, location, name,
                       f"{location} parameter {name} became optional")
        _compare_parameter_schema(ctx, base_params[key], cand_params[key], key)


def _compare_parameter_schema(
    ctx: _Context, old: Mapping, new: Mapping, key: tuple[str, str]
) -> None:
    location, name = key
    if "schema" not in old or "schema" not in new:
        return
    _compare_schema(ctx, _REQUEST, old["schema"], new["schema"], location, name, set())


def _compare_content(
    ctx: _Context,
    direction: str,
    location: str,
    old_node: Mapping,
    new_node: Mapping,
    base_doc: Mapping,
    cand_doc: Mapping,
) -> None:
    """Compare media types and their schemas of a request body or response."""
    old_content = _resolve(base_doc, old_node.get("content") or {}, f"before {ctx.path}")
    new_content = _resolve(cand_doc, new_node.get("content") or {}, f"after {ctx.path}")
    if not isinstance(old_content, Mapping) or not isinstance(new_content, Mapping):
        raise ValueError(f"{ctx.path}: 'content' must be an object")
    for media in sorted(set(old_content) | set(new_content)):
        if media not in new_content:
            ctx.record("media_type_removed", True, location, media,
                       f"{location} media type {media} was removed")
            continue
        if media not in old_content:
            ctx.record("media_type_added", False, location, media,
                       f"{location} media type {media} was added")
            continue
        old_media = _resolve(base_doc, old_content[media], f"before {ctx.path}")
        new_media = _resolve(cand_doc, new_content[media], f"after {ctx.path}")
        if isinstance(old_media, Mapping) and isinstance(new_media, Mapping):
            if "schema" in old_media and "schema" in new_media:
                _compare_schema(ctx, direction, old_media["schema"], new_media["schema"],
                                location, None, set())


def _compare_request_body(
    ctx: _Context, old_op: Mapping, new_op: Mapping
) -> None:
    old_body = _resolve(ctx.base, old_op.get("requestBody"), f"before {ctx.path}")
    new_body = _resolve(ctx.candidate, new_op.get("requestBody"), f"after {ctx.path}")
    location = "request_body"
    if old_body is None and new_body is None:
        return
    if old_body is None:
        required = isinstance(new_body, Mapping) and new_body.get("required") is True
        ctx.record("request_body_added", required, location, None,
                   f"{'required' if required else 'optional'} request body was added")
        return
    if new_body is None:
        ctx.record("request_body_removed", False, location, None,
                   "request body was removed")
        return
    if not isinstance(old_body, Mapping) or not isinstance(new_body, Mapping):
        raise ValueError(f"{ctx.path}: requestBody must be an object")
    was = old_body.get("required") is True
    now = new_body.get("required") is True
    if not was and now:
        ctx.record("request_body_required", True, location, None,
                   "request body became required")
    elif was and not now:
        ctx.record("request_body_optional", False, location, None,
                   "request body became optional")
    _compare_content(ctx, _REQUEST, location, old_body, new_body, ctx.base, ctx.candidate)


def _compare_responses(ctx: _Context, old_op: Mapping, new_op: Mapping) -> None:
    old_responses = _resolve(ctx.base, old_op.get("responses") or {}, f"before {ctx.path}")
    new_responses = _resolve(ctx.candidate, new_op.get("responses") or {}, f"after {ctx.path}")
    if not isinstance(old_responses, Mapping) or not isinstance(new_responses, Mapping):
        raise ValueError(f"{ctx.path}: 'responses' must be an object")
    for status in sorted(set(old_responses) | set(new_responses), key=str):
        location = f"response {status}"
        if status not in new_responses:
            ctx.record("status_removed", True, location, None,
                       f"response status {status} was removed")
            continue
        if status not in old_responses:
            ctx.record("status_added", False, location, None,
                       f"response status {status} was added")
            continue
        old_resp = _resolve(ctx.base, old_responses[status], f"before {ctx.path}")
        new_resp = _resolve(ctx.candidate, new_responses[status], f"after {ctx.path}")
        if isinstance(old_resp, Mapping) and isinstance(new_resp, Mapping):
            _compare_content(ctx, _RESPONSE, location, old_resp, new_resp,
                             ctx.base, ctx.candidate)


def _operations(document: Mapping, item: Mapping, label: str) -> dict[str, Mapping]:
    operations: dict[str, Mapping] = {}
    for method in HTTP_METHODS:
        operation = item.get(method)
        if operation is None:
            continue
        if not isinstance(operation, Mapping):
            raise ValueError(f"{label}: operation {method} must be an object")
        operations[method] = operation
    return operations


def compare_openapi_specs(base: Mapping, candidate: Mapping) -> DiffResult:
    """Compare OpenAPI document ``base`` with ``candidate``.

    Args:
        base: The current OpenAPI document as a mapping.
        candidate: The proposed OpenAPI document as a mapping.

    Returns:
        A :class:`DiffResult` whose ``changes`` are sorted by path, method,
        location, name, kind and detail, and whose ``has_breaking_changes``
        is true when any change is breaking.

    Raises:
        TypeError: When a document is not a mapping.
        ValueError: When a part of a document is malformed or a ``$ref`` is
            non-local or unresolvable.
    """
    base = _check_document(base, "base")
    candidate = _check_document(candidate, "candidate")
    old_paths = _paths(base, "base")
    new_paths = _paths(candidate, "candidate")
    changes: list[ChangeRecord] = []

    for path in sorted(set(old_paths) | set(new_paths)):
        if path not in new_paths:
            changes.append(ChangeRecord("path_removed", True, path, None, None, None,
                                        f"path {path} was removed"))
            continue
        if path not in old_paths:
            changes.append(ChangeRecord("path_added", False, path, None, None, None,
                                        f"path {path} was added"))
            continue

        old_item, new_item = old_paths[path], new_paths[path]
        old_ops = _operations(base, old_item, f"base {path}")
        new_ops = _operations(candidate, new_item, f"candidate {path}")
        for method in sorted(set(old_ops) | set(new_ops), key=_METHOD_ORDER.__getitem__):
            if method not in new_ops:
                changes.append(ChangeRecord("method_removed", True, path, method, None, None,
                                            f"operation {method.upper()} {path} was removed"))
                continue
            if method not in old_ops:
                changes.append(ChangeRecord("method_added", False, path, method, None, None,
                                            f"operation {method.upper()} {path} was added"))
                continue
            ctx = _Context(base, candidate, path, method, changes)
            old_op, new_op = old_ops[method], new_ops[method]
            base_params = _effective_parameters(base, old_item, old_op, f"base {path} {method}")
            cand_params = _effective_parameters(
                candidate, new_item, new_op, f"candidate {path} {method}"
            )
            _compare_parameters(ctx, base_params, cand_params)
            _compare_request_body(ctx, old_op, new_op)
            _compare_responses(ctx, old_op, new_op)

    ordered = tuple(sorted(changes, key=_sort_key))
    return DiffResult(changes=ordered, has_breaking_changes=any(c.breaking for c in ordered))
