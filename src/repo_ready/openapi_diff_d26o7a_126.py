"""Compare two OpenAPI 3.x documents and classify each change as breaking or not.

Pure standard library.  :func:`compare_openapi` walks the ``paths`` of a
``base`` and a ``candidate`` document (plain mappings, as returned by
:func:`json.loads`) and returns an :class:`OpenApiDiffReport` holding one
:class:`ChangeRecord` per difference.  ``report.has_breaking_changes`` is the
gate verdict.

Compared surface (a subset of OpenAPI 3.x):

* paths, HTTP methods (operations), and response status codes;
* parameters, keyed by ``(in, name)``, with path-level parameters overridden
  by the operation's own; path parameters are always required;
* request bodies: the ``required`` flag and the schemas of each media type;
* response bodies: the schemas of each media type;
* schemas: ``type``, ``enum``, ``properties`` (with ``required``), and
  ``items``, recursively.  Local ``$ref`` pointers are resolved; recursive
  schemas are compared once per pair of nodes.

Classification.  "Request" means the client sends the value, so the server
must accept it; "response" means the client reads it, so it must keep being
produced.

Breaking:

* a path, operation, response status code, or media type removed;
* a parameter, request body, or request field that becomes required, or a
  parameter or request body that is added as required;
* a response property removed, or a response property no longer guaranteed
  (``required`` dropped);
* a ``type`` that differs (including one added or removed);
* an ``enum`` added where there was none, or with values removed (narrowed),
  for requests and responses alike.

Non-breaking:

* a path, operation, status code, media type, or request body added (an
  optional one), or a request body removed;
* a parameter removed, or added optional; a parameter or request field that
  becomes optional;
* a request field removed, or a response property added (required or not);
* a response property that becomes guaranteed (``required`` added);
* an ``enum`` with values added (widened), or removed altogether.

Changes are sorted by path, method (in :data:`HTTP_METHODS` order), status,
parameter, media type, field, kind, then message, so the output depends only
on the contents of the two documents.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass

__all__ = [
    "ChangeRecord",
    "HTTP_METHODS",
    "OpenApiDiffReport",
    "compare_openapi",
]

#: Keys of an OpenAPI path item that declare operations, in report order.
HTTP_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")
_METHOD_ORDER = {method: index for index, method in enumerate(HTTP_METHODS)}


@dataclass(frozen=True)
class ChangeRecord:
    """One difference between the base and candidate documents.

    ``method`` is ``None`` for path-level changes; ``status`` is ``None``
    unless the change concerns a response; ``parameter`` is ``"in:name"``
    for parameter changes; ``media_type`` is set for body changes; ``field``
    is the dotted schema pointer (``address.street``, ``items[]``) and is
    ``""`` for changes to the whole body or parameter schema.
    """

    kind: str
    breaking: bool
    path: str
    method: str | None
    status: str | None
    parameter: str | None
    media_type: str | None
    field: str
    message: str

    def to_dict(self) -> dict[str, object]:
        return {
            "kind": self.kind,
            "breaking": self.breaking,
            "path": self.path,
            "method": self.method,
            "status": self.status,
            "parameter": self.parameter,
            "media_type": self.media_type,
            "field": self.field,
            "message": self.message,
        }


@dataclass(frozen=True)
class OpenApiDiffReport:
    """Sorted change records plus the gate verdict."""

    changes: tuple[ChangeRecord, ...]

    @property
    def breaking_changes(self) -> tuple[ChangeRecord, ...]:
        return tuple(change for change in self.changes if change.breaking)

    @property
    def has_breaking_changes(self) -> bool:
        return any(change.breaking for change in self.changes)


def _sort_key(change: ChangeRecord) -> tuple:
    return (
        change.path,
        -1 if change.method is None else _METHOD_ORDER[change.method],
        change.status or "",
        change.parameter or "",
        change.media_type or "",
        change.field,
        change.kind,
        change.message,
    )


def _json(value: object) -> str:
    return json.dumps(value, sort_keys=True)


class _Context:
    """Documents, the location being compared, and the records collected."""

    def __init__(self, before: Mapping, after: Mapping) -> None:
        self.before = before
        self.after = after
        self.records: list[ChangeRecord] = []
        self.path = ""
        self.method: str | None = None
        self.status: str | None = None
        self.parameter: str | None = None
        self.media_type: str | None = None
        self.direction = "request"  # or "response"

    def emit(self, kind: str, breaking: bool, field: str, message: str) -> None:
        self.records.append(
            ChangeRecord(
                kind=kind,
                breaking=breaking,
                path=self.path,
                method=self.method,
                status=self.status,
                parameter=self.parameter,
                media_type=self.media_type,
                field=field,
                message=message,
            )
        )

    def where(self) -> str:
        parts = [self.path]
        if self.method:
            parts.append(self.method.upper())
        if self.status:
            parts.append(f"response {self.status}")
        if self.parameter:
            parts.append(f"parameter {self.parameter}")
        if self.media_type:
            parts.append(self.media_type)
        return " ".join(parts)


def _resolve(document: Mapping, node: object, label: str) -> object:
    """Follow local ``$ref`` pointers from ``node``; return the target node."""
    seen: set[str] = set()
    while isinstance(node, Mapping) and "$ref" in node:
        ref = node["$ref"]
        if not isinstance(ref, str) or not ref.startswith("#/"):
            raise ValueError(f"{label}: only local $ref pointers are supported, got {ref!r}")
        if ref in seen:
            raise ValueError(f"{label}: circular $ref {ref!r}")
        seen.add(ref)
        node = document
        for token in ref[2:].split("/"):
            token = token.replace("~1", "/").replace("~0", "~")
            if not isinstance(node, Mapping) or token not in node:
                raise ValueError(f"{label}: unresolved $ref {ref!r}")
            node = node[token]
    return node


def _mapping(value: object, label: str) -> Mapping:
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise ValueError(f"{label} must be an object")
    return value


def _list(value: object, label: str) -> list:
    if value is None:
        return []
    if not isinstance(value, list):
        raise ValueError(f"{label} must be an array")
    return value


# ---------------------------------------------------------------- schemas


def _compare_schema(
    ctx: _Context,
    before: object,
    after: object,
    field: str,
    active: frozenset[tuple[int, int]] = frozenset(),
) -> None:
    """Compare two schema nodes; ``None`` is an unconstrained schema."""
    before_node = _resolve(ctx.before, before if before is not None else {}, "before schema")
    after_node = _resolve(ctx.after, after if after is not None else {}, "after schema")
    if not isinstance(before_node, Mapping) or not isinstance(after_node, Mapping):
        return  # boolean schemas carry no constraints this comparator reads
    key = (id(before_node), id(after_node))
    if key in active:
        return  # recursive schema already being compared
    active = active | {key}
    request = ctx.direction == "request"

    if before_node.get("type") != after_node.get("type"):
        ctx.emit(
            "type_changed", True, field,
            f"{ctx.where()}: type of {field or 'value'} changed from "
            f"{before_node.get('type')!r} to {after_node.get('type')!r}",
        )

    before_enum = before_node.get("enum")
    after_enum = after_node.get("enum")
    if before_enum is None and after_enum is not None:
        ctx.emit("enum_added", True, field,
                 f"{ctx.where()}: {field or 'value'} is now restricted to an enum")
    elif before_enum is not None and after_enum is None:
        ctx.emit("enum_removed", False, field,
                 f"{ctx.where()}: enum removed from {field or 'value'}")
    elif before_enum is not None and after_enum is not None:
        before_keys = {_json(value) for value in before_enum}
        after_keys = {_json(value) for value in after_enum}
        removed = sorted(before_keys - after_keys)
        added = sorted(after_keys - before_keys)
        if removed:
            ctx.emit("enum_narrowed", True, field,
                     f"{ctx.where()}: enum of {field or 'value'} lost {', '.join(removed)}")
        if added:
            ctx.emit("enum_widened", False, field,
                     f"{ctx.where()}: enum of {field or 'value'} gained {', '.join(added)}")

    before_props = _mapping(before_node.get("properties"), f"{ctx.where()} before properties")
    after_props = _mapping(after_node.get("properties"), f"{ctx.where()} after properties")
    before_required = {name for name in _list(before_node.get("required"), "required")}
    after_required = {name for name in _list(after_node.get("required"), "required")}

    for name in before_props:
        if name not in after_props:
            if request:
                ctx.emit("field_removed", False, _join(field, name),
                         f"{ctx.where()}: request field {_join(field, name)} was removed")
            else:
                ctx.emit("field_removed", True, _join(field, name),
                         f"{ctx.where()}: response property {_join(field, name)} was removed")
    for name in after_props:
        if name not in before_props:
            required = name in after_required
            if request and required:
                ctx.emit("field_added_required", True, _join(field, name),
                         f"{ctx.where()}: new required request field {_join(field, name)}")
            else:
                ctx.emit("field_added", False, _join(field, name),
                         f"{ctx.where()}: {'response' if not request else 'optional request'} "
                         f"property {_join(field, name)} was added")
    for name in sorted(set(before_props) & set(after_props)):
        was, now = name in before_required, name in after_required
        if was != now:
            becomes_required = now
            if request:
                breaking = becomes_required
            else:
                breaking = not becomes_required
            if becomes_required:
                kind = "field_made_required"
                text = "became required" if request else "is now guaranteed"
            else:
                kind = "field_made_optional"
                text = "became optional" if request else "is no longer guaranteed"
            ctx.emit(kind, breaking, _join(field, name),
                     f"{ctx.where()}: {'request' if request else 'response'} field "
                     f"{_join(field, name)} {text}")
        _compare_schema(ctx, before_props[name], after_props[name],
                        _join(field, name), active)

    before_items, after_items = before_node.get("items"), after_node.get("items")
    if isinstance(before_items, Mapping) and isinstance(after_items, Mapping):
        _compare_schema(ctx, before_items, after_items, f"{field}[]", active)


def _join(field: str, name: str) -> str:
    return f"{field}.{name}" if field else name


# ------------------------------------------------------------ body pieces


def _compare_content(ctx: _Context, before: object, after: object, label: str) -> None:
    before_content = _mapping(before, f"{label} before content")
    after_content = _mapping(after, f"{label} after content")
    for media_type in sorted(before_content):
        if media_type not in after_content:
            ctx.media_type = media_type
            ctx.emit("media_type_removed", True, "",
                     f"{ctx.where()}: media type {media_type} was removed")
            ctx.media_type = None
    for media_type in sorted(after_content):
        if media_type not in before_content:
            ctx.media_type = media_type
            ctx.emit("media_type_added", False, "",
                     f"{ctx.where()}: media type {media_type} was added")
            ctx.media_type = None
    for media_type in sorted(set(before_content) & set(after_content)):
        ctx.media_type = media_type
        before_entry = _resolve(ctx.before, before_content[media_type], label)
        after_entry = _resolve(ctx.after, after_content[media_type], label)
        _compare_schema(
            ctx,
            _mapping(before_entry, label).get("schema"),
            _mapping(after_entry, label).get("schema"),
            "",
        )
        ctx.media_type = None


def _compare_parameters(ctx: _Context, before: Mapping, after: Mapping) -> None:
    """Compare parameter maps keyed by ``(in, name)``; values are the entries."""
    ctx.direction = "request"
    for key in sorted(set(before) - set(after)):
        ctx.parameter = _param_label(key)
        ctx.emit("parameter_removed", False, "",
                 f"{ctx.where()}: parameter {ctx.parameter} was removed")
    for key in sorted(set(after) - set(before)):
        ctx.parameter = _param_label(key)
        required = after[key]["required"]
        if required:
            ctx.emit("parameter_added_required", True, "",
                     f"{ctx.where()}: new required parameter {ctx.parameter}")
        else:
            ctx.emit("parameter_added", False, "",
                     f"{ctx.where()}: new optional parameter {ctx.parameter}")
    for key in sorted(set(before) & set(after)):
        ctx.parameter = _param_label(key)
        was, now = before[key]["required"], after[key]["required"]
        if not was and now:
            ctx.emit("parameter_made_required", True, "",
                     f"{ctx.where()}: parameter {ctx.parameter} became required")
        elif was and not now:
            ctx.emit("parameter_made_optional", False, "",
                     f"{ctx.where()}: parameter {ctx.parameter} became optional")
        _compare_schema(ctx, before[key]["schema"], after[key]["schema"], "")
    ctx.parameter = None


def _param_label(key: tuple[str, str]) -> str:
    return f"{key[0]}:{key[1]}"


def _collect_parameters(document: Mapping, declared: object, label: str) -> dict:
    result: dict[tuple[str, str], dict] = {}
    for entry in _list(declared, f"{label} parameters"):
        parameter = _resolve(document, entry, label)
        if not isinstance(parameter, Mapping):
            raise ValueError(f"{label}: parameter must be an object")
        name, location = parameter.get("name"), parameter.get("in")
        if not isinstance(name, str) or not isinstance(location, str):
            raise ValueError(f"{label}: parameter needs string 'name' and 'in'")
        result[(location, name)] = {
            "required": location == "path" or parameter.get("required") is True,
            "schema": parameter.get("schema"),
        }
    return result


def _operation_parameters(document: Mapping, item: Mapping, operation: Mapping, label: str) -> dict:
    shared = _collect_parameters(document, item.get("parameters"), label)
    own = _collect_parameters(document, operation.get("parameters"), f"{label} operation")
    return {**shared, **own}


def _compare_operation(
    ctx: _Context, before_op: Mapping, after_op: Mapping,
    before_item: Mapping, after_item: Mapping,
) -> None:
    before_params = _operation_parameters(ctx.before, before_item, before_op, ctx.path)
    after_params = _operation_parameters(ctx.after, after_item, after_op, ctx.path)
    _compare_parameters(ctx, before_params, after_params)

    before_body = _resolve(ctx.before, before_op.get("requestBody"), ctx.path)
    after_body = _resolve(ctx.after, after_op.get("requestBody"), ctx.path)
    before_body = _mapping(before_body, f"{ctx.path} requestBody")
    after_body = _mapping(after_body, f"{ctx.path} requestBody")
    ctx.direction = "request"
    if before_body and not after_body:
        ctx.emit("request_body_removed", False, "", f"{ctx.where()}: request body was removed")
    elif after_body and not before_body:
        if after_body.get("required") is True:
            ctx.emit("request_body_added_required", True, "",
                     f"{ctx.where()}: new required request body")
        else:
            ctx.emit("request_body_added", False, "", f"{ctx.where()}: new optional request body")
    elif before_body and after_body:
        was = before_body.get("required") is True
        now = after_body.get("required") is True
        if not was and now:
            ctx.emit("request_body_made_required", True, "",
                     f"{ctx.where()}: request body became required")
        elif was and not now:
            ctx.emit("request_body_made_optional", False, "",
                     f"{ctx.where()}: request body became optional")
        _compare_content(ctx, before_body.get("content"), after_body.get("content"),
                         f"{ctx.path} requestBody")

    before_responses = _mapping(before_op.get("responses"), f"{ctx.path} responses")
    after_responses = _mapping(after_op.get("responses"), f"{ctx.path} responses")
    ctx.direction = "response"
    for status in sorted(before_responses, key=str):
        if status not in after_responses:
            ctx.status = str(status)
            ctx.emit("response_removed", True, "",
                     f"{ctx.where()}: response {status} was removed")
            ctx.status = None
    for status in sorted(after_responses, key=str):
        if status not in before_responses:
            ctx.status = str(status)
            ctx.emit("response_added", False, "", f"{ctx.where()}: response {status} was added")
            ctx.status = None
    for status in sorted(set(before_responses) & set(after_responses), key=str):
        ctx.status = str(status)
        before_resp = _mapping(_resolve(ctx.before, before_responses[status], ctx.path),
                               f"{ctx.path} response {status}")
        after_resp = _mapping(_resolve(ctx.after, after_responses[status], ctx.path),
                              f"{ctx.path} response {status}")
        _compare_content(ctx, before_resp.get("content"), after_resp.get("content"),
                         f"{ctx.path} response {status}")
        ctx.status = None
    ctx.direction = "request"


def _operations(item: Mapping, label: str) -> dict[str, Mapping]:
    operations: dict[str, Mapping] = {}
    for method in HTTP_METHODS:
        if item.get(method) is None:
            continue
        operation = item[method]
        if not isinstance(operation, Mapping):
            raise ValueError(f"{label}: operation {method} must be an object")
        operations[method] = operation
    return operations


def _paths(document: Mapping, label: str) -> Mapping:
    paths = _mapping(document.get("paths"), f"{label} 'paths'")
    for path, item in paths.items():
        if not isinstance(item, Mapping) and item is not None:
            raise ValueError(f"{label}: path item {path!r} must be an object")
    return paths


# ------------------------------------------------------------------ public


def compare_openapi(base: Mapping, candidate: Mapping) -> OpenApiDiffReport:
    """Compare OpenAPI document ``base`` with ``candidate``.

    Args:
        base: The current document, as a mapping (e.g. from :func:`json.loads`).
        candidate: The proposed document, as a mapping.

    Returns:
        An :class:`OpenApiDiffReport` whose ``changes`` are sorted and whose
        ``has_breaking_changes`` is the gate verdict.

    Raises:
        TypeError: When a document is not a mapping.
        ValueError: When a section is malformed or a ``$ref`` is not local
            or cannot be resolved.
    """
    if not isinstance(base, Mapping):
        raise TypeError(f"base must be a mapping, got {type(base).__name__}")
    if not isinstance(candidate, Mapping):
        raise TypeError(f"candidate must be a mapping, got {type(candidate).__name__}")
    ctx = _Context(base, candidate)
    before_paths = _paths(base, "base")
    after_paths = _paths(candidate, "candidate")

    for path in sorted(set(before_paths) | set(after_paths)):
        ctx.path = path
        if path not in after_paths:
            ctx.emit("path_removed", True, "", f"path {path} was removed")
            continue
        if path not in before_paths:
            ctx.emit("path_added", False, "", f"path {path} was added")
            continue
        before_item = _mapping(_resolve(base, before_paths[path], f"base {path}"), f"base {path}")
        after_item = _mapping(_resolve(candidate, after_paths[path], f"candidate {path}"),
                              f"candidate {path}")
        before_ops = _operations(before_item, f"base {path}")
        after_ops = _operations(after_item, f"candidate {path}")
        for method in sorted(set(before_ops) | set(after_ops), key=_METHOD_ORDER.__getitem__):
            ctx.method = method
            if method not in after_ops:
                ctx.emit("operation_removed", True, "",
                         f"operation {method.upper()} {path} was removed")
            elif method not in before_ops:
                ctx.emit("operation_added", False, "",
                         f"operation {method.upper()} {path} was added")
            else:
                _compare_operation(ctx, before_ops[method], after_ops[method],
                                   before_item, after_item)
            ctx.method = None
        ctx.path = ""

    changes = tuple(sorted(ctx.records, key=_sort_key))
    return OpenApiDiffReport(changes=changes)
