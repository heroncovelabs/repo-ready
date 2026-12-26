"""Compare two OpenAPI 3.x documents and classify each change as breaking or not.

Pure standard library.  :func:`compare_openapi` walks the ``paths`` of a base
and a candidate document and returns an :class:`OpenApiDiffReport` holding one
:class:`ChangeRecord` per difference, sorted deterministically, plus the gate
verdict :attr:`OpenApiDiffReport.has_breaking_changes`.

Compared, per path and HTTP method:

* removed paths and operations (breaking); added ones (non-breaking);
* parameters, keyed by ``(in, name)``: a parameter that becomes required or is
  added as required is breaking, one that becomes optional or is added
  optional is not; path parameters are always required;
* request body: becoming required or being added as required is breaking;
  removing a media type is breaking;
* response status codes: removed is breaking, added is not;
* JSON schemas of parameters, request bodies and responses, recursively through
  ``properties`` and ``items``:

  - a request field that becomes required, or is added required, is breaking;
    an optional added field is not; a removed request field is not;
  - a removed response property is breaking; an added one is not;
  - a changed ``type`` is breaking;
  - an ``enum`` that loses values, or appears where there was none, is
    breaking on requests and responses alike; one that gains values or loses
    its constraint is not.

Local ``$ref`` pointers (``#/...``) are resolved in each document.  Schemas
referencing themselves are compared once per pair and do not loop.  Constructs
outside this subset (``allOf``/``oneOf``/``anyOf``, callbacks, links, headers)
are ignored.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field

__all__ = [
    "ChangeRecord",
    "HTTP_METHODS",
    "OpenApiDiffReport",
    "compare_openapi",
]

#: Keys of a path item that declare operations, in report order.
HTTP_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")
_METHOD_ORDER = {method: index for index, method in enumerate(HTTP_METHODS)}


@dataclass(frozen=True)
class ChangeRecord:
    """One difference between the base and the candidate document.

    ``method`` is ``None`` for path-level changes; ``location`` names the
    parameter, request body, or response the change is in (``None`` for
    path and operation changes); ``field`` is a JSON-path-like pointer into
    that schema (``"$"`` for the root, ``"$.address.zip"``, ``"$.items[]"``),
    empty when the change is not inside a schema.
    """

    kind: str
    path: str
    method: str | None
    location: str | None
    field: str
    breaking: bool
    message: str

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class OpenApiDiffReport:
    """All changes between two documents, sorted deterministically."""

    changes: tuple[ChangeRecord, ...] = field(default_factory=tuple)

    @property
    def breaking_changes(self) -> tuple[ChangeRecord, ...]:
        return tuple(change for change in self.changes if change.breaking)

    @property
    def has_breaking_changes(self) -> bool:
        """Gate verdict: ``True`` when at least one change breaks clients."""
        return any(change.breaking for change in self.changes)

    def to_dict(self) -> dict[str, object]:
        return {
            "has_breaking_changes": self.has_breaking_changes,
            "changes": [change.to_dict() for change in self.changes],
        }


# --------------------------------------------------------------------------- #
# Document access
# --------------------------------------------------------------------------- #


def _require_mapping(document: object, label: str) -> Mapping:
    if not isinstance(document, Mapping):
        raise TypeError(f"{label} must be a mapping, got {type(document).__name__}")
    return document


def _deref(document: Mapping, node: object, label: str) -> object:
    """Follow local ``$ref`` pointers from ``node`` to the object they name."""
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


def _mapping_or_empty(value: object, label: str) -> Mapping:
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise ValueError(f"{label} must be an object")
    return value


def _list_or_empty(value: object, label: str) -> list:
    if value is None:
        return []
    if not isinstance(value, list):
        raise ValueError(f"{label} must be an array")
    return value


def _enum_key(value: object) -> str:
    return json.dumps(value, sort_keys=True, default=str)


def _types(schema: Mapping) -> tuple[str, ...] | None:
    declared = schema.get("type")
    if declared is None:
        return None
    if isinstance(declared, str):
        return (declared,)
    if isinstance(declared, list):
        return tuple(sorted(str(item) for item in declared))
    raise ValueError(f"schema 'type' must be a string or array, got {declared!r}")


# --------------------------------------------------------------------------- #
# Comparison
# --------------------------------------------------------------------------- #


class _Context:
    """Holds both documents and the schema pairs being compared (cycle guard)."""

    def __init__(self, old_document: Mapping, new_document: Mapping) -> None:
        self.old_document = old_document
        self.new_document = new_document
        self.active: set[tuple[int, int, str]] = set()
        self.changes: list[ChangeRecord] = []

    def add(
        self,
        kind: str,
        path: str,
        method: str | None,
        location: str | None,
        schema_field: str,
        breaking: bool,
        message: str,
    ) -> None:
        self.changes.append(
            ChangeRecord(kind, path, method, location, schema_field, breaking, message)
        )


def _diff_schema(
    ctx: _Context,
    old: object,
    new: object,
    *,
    side: str,
    path: str,
    method: str | None,
    location: str,
    schema_field: str,
) -> None:
    """Record the changes from schema ``old`` to schema ``new``.

    ``side`` is ``"request"`` or ``"response"``: the direction decides whether
    a removed property or a newly required property breaks clients.
    """
    old_schema = _mapping_or_empty(_deref(ctx.old_document, old, f"before {path}"), "schema")
    new_schema = _mapping_or_empty(_deref(ctx.new_document, new, f"after {path}"), "schema")
    guard = (id(old_schema), id(new_schema), side)
    if guard in ctx.active:
        return
    ctx.active.add(guard)
    try:
        _diff_type_and_enum(ctx, old_schema, new_schema, side, path, method, location, schema_field)
        _diff_properties(ctx, old_schema, new_schema, side, path, method, location, schema_field)
        if "items" in old_schema and "items" in new_schema:
            _diff_schema(
                ctx,
                old_schema["items"],
                new_schema["items"],
                side=side,
                path=path,
                method=method,
                location=location,
                schema_field=f"{schema_field}[]",
            )
    finally:
        ctx.active.discard(guard)


def _diff_type_and_enum(ctx, old_schema, new_schema, side, path, method, location, schema_field):
    old_types, new_types = _types(old_schema), _types(new_schema)
    if old_types != new_types:
        if old_types is not None and new_types is None:
            breaking = False
            message = "type constraint was removed"
        else:
            breaking = True
            message = f"type changed from {old_types} to {new_types}"
        ctx.add("type_changed", path, method, location, schema_field, breaking, message)

    old_enum, new_enum = old_schema.get("enum"), new_schema.get("enum")
    if old_enum == new_enum:
        return
    if new_enum is None:
        ctx.add("enum_widened", path, method, location, schema_field, False,
                "enum constraint was removed")
        return
    new_list = _list_or_empty(new_enum, f"{path} enum")
    if old_enum is None:
        ctx.add("enum_narrowed", path, method, location, schema_field, True,
                f"enum constraint added with {len(new_list)} value(s)")
        return
    old_list = _list_or_empty(old_enum, f"{path} enum")
    old_keys = {_enum_key(value) for value in old_list}
    new_keys = {_enum_key(value) for value in new_list}
    removed = sorted(old_keys - new_keys)
    added = sorted(new_keys - old_keys)
    if removed:
        ctx.add("enum_narrowed", path, method, location, schema_field, True,
                f"enum lost value(s) {', '.join(removed)}")
    elif added:
        ctx.add("enum_widened", path, method, location, schema_field, False,
                f"enum gained value(s) {', '.join(added)}")


def _diff_properties(ctx, old_schema, new_schema, side, path, method, location, schema_field):
    old_props = _mapping_or_empty(old_schema.get("properties"), f"{path} properties")
    new_props = _mapping_or_empty(new_schema.get("properties"), f"{path} properties")
    old_required = set(_list_or_empty(old_schema.get("required"), f"{path} required"))
    new_required = set(_list_or_empty(new_schema.get("required"), f"{path} required"))

    def child(name: str) -> str:
        return f"{schema_field}.{name}"

    for name in sorted(old_props):
        if name not in new_props:
            if side == "response":
                ctx.add("field_removed", path, method, location, child(name), True,
                        f"response property {name!r} was removed")
            else:
                ctx.add("field_removed", path, method, location, child(name), False,
                        f"request field {name!r} was removed")

    for name in sorted(new_props):
        becomes_required = side == "request" and name in new_required and name not in old_required
        if name not in old_props:
            if becomes_required:
                ctx.add("field_now_required", path, method, location, child(name), True,
                        f"new request field {name!r} is required")
            else:
                ctx.add("field_added", path, method, location, child(name), False,
                        f"{side} property {name!r} was added")
            continue
        if becomes_required:
            ctx.add("field_now_required", path, method, location, child(name), True,
                    f"request field {name!r} is now required")
        _diff_schema(
            ctx,
            old_props[name],
            new_props[name],
            side=side,
            path=path,
            method=method,
            location=location,
            schema_field=child(name),
        )


def _parameters(document: Mapping, declared: object, label: str) -> dict[tuple[str, str], tuple[bool, object]]:
    """Map ``(in, name)`` to ``(required, schema)`` for one parameter list."""
    result: dict[tuple[str, str], tuple[bool, object]] = {}
    for entry in _list_or_empty(declared, f"{label} parameters"):
        parameter = _mapping_or_empty(_deref(document, entry, label), f"{label} parameter")
        name, location = parameter.get("name"), parameter.get("in")
        if not isinstance(name, str) or not isinstance(location, str):
            raise ValueError(f"{label}: parameter needs string 'name' and 'in'")
        required = location == "path" or parameter.get("required") is True
        result[(location, name)] = (required, parameter.get("schema", {}))
    return result


def _effective_parameters(document: Mapping, item: Mapping, operation: Mapping, label: str):
    shared = _parameters(document, item.get("parameters"), label)
    own = _parameters(document, operation.get("parameters"), label)
    return {**shared, **own}


def _compare_parameters(ctx, old_params, new_params, path, method) -> None:
    for key in sorted(set(old_params) - set(new_params)):
        location = f"parameter:{key[0]}:{key[1]}"
        ctx.add("parameter_removed", path, method, location, "", False,
                f"{key[0]} parameter {key[1]!r} was removed")
    for key in sorted(set(new_params) - set(old_params)):
        location = f"parameter:{key[0]}:{key[1]}"
        required = new_params[key][0]
        if required:
            ctx.add("parameter_now_required", path, method, location, "", True,
                    f"new {key[0]} parameter {key[1]!r} is required")
        else:
            ctx.add("parameter_added", path, method, location, "", False,
                    f"new optional {key[0]} parameter {key[1]!r}")
    for key in sorted(set(old_params) & set(new_params)):
        location = f"parameter:{key[0]}:{key[1]}"
        old_required, old_schema = old_params[key]
        new_required, new_schema = new_params[key]
        if new_required and not old_required:
            ctx.add("parameter_now_required", path, method, location, "", True,
                    f"{key[0]} parameter {key[1]!r} is now required")
        elif old_required and not new_required:
            ctx.add("parameter_now_optional", path, method, location, "", False,
                    f"{key[0]} parameter {key[1]!r} is now optional")
        _diff_schema(ctx, old_schema, new_schema, side="request", path=path,
                     method=method, location=location, schema_field="$")


def _content(document: Mapping, node: Mapping, label: str) -> Mapping:
    return _mapping_or_empty(node.get("content"), f"{label} content")


def _compare_content(ctx, old_content, new_content, side, path, method, prefix) -> None:
    for media in sorted(set(old_content) - set(new_content)):
        ctx.add("media_type_removed", path, method, f"{prefix}:{media}", "", True,
                f"{side} media type {media!r} was removed")
    for media in sorted(set(new_content) - set(old_content)):
        ctx.add("media_type_added", path, method, f"{prefix}:{media}", "", False,
                f"{side} media type {media!r} was added")
    for media in sorted(set(old_content) & set(new_content)):
        old_entry = _mapping_or_empty(old_content[media], f"{path} media type")
        new_entry = _mapping_or_empty(new_content[media], f"{path} media type")
        _diff_schema(
            ctx,
            old_entry.get("schema", {}),
            new_entry.get("schema", {}),
            side=side,
            path=path,
            method=method,
            location=f"{prefix}:{media}",
            schema_field="$",
        )


def _compare_request_body(ctx, old_op, new_op, path, method) -> None:
    old_body = _deref(ctx.old_document, old_op.get("requestBody"), f"before {path} {method}")
    new_body = _deref(ctx.new_document, new_op.get("requestBody"), f"after {path} {method}")
    if old_body is None and new_body is None:
        return
    if old_body is None:
        required = _mapping_or_empty(new_body, "requestBody").get("required") is True
        ctx.add("request_body_added", path, method, "requestBody", "", required,
                "request body was added" + (" as required" if required else ""))
        return
    if new_body is None:
        ctx.add("request_body_removed", path, method, "requestBody", "", False,
                "request body was removed")
        return
    old_body = _mapping_or_empty(old_body, "requestBody")
    new_body = _mapping_or_empty(new_body, "requestBody")
    old_required = old_body.get("required") is True
    new_required = new_body.get("required") is True
    if new_required and not old_required:
        ctx.add("request_body_now_required", path, method, "requestBody", "", True,
                "request body is now required")
    elif old_required and not new_required:
        ctx.add("request_body_now_optional", path, method, "requestBody", "", False,
                "request body is now optional")
    _compare_content(ctx, _content(ctx.old_document, old_body, "before"),
                     _content(ctx.new_document, new_body, "after"),
                     "request", path, method, "requestBody")


def _compare_responses(ctx, old_op, new_op, path, method) -> None:
    old_responses = _mapping_or_empty(old_op.get("responses"), f"before {path} responses")
    new_responses = _mapping_or_empty(new_op.get("responses"), f"after {path} responses")
    for status in sorted(set(old_responses) - set(new_responses)):
        ctx.add("status_removed", path, method, f"response:{status}", "", True,
                f"response status {status} was removed")
    for status in sorted(set(new_responses) - set(old_responses)):
        ctx.add("status_added", path, method, f"response:{status}", "", False,
                f"response status {status} was added")
    for status in sorted(set(old_responses) & set(new_responses)):
        old_response = _mapping_or_empty(
            _deref(ctx.old_document, old_responses[status], f"before {path}"), "response")
        new_response = _mapping_or_empty(
            _deref(ctx.new_document, new_responses[status], f"after {path}"), "response")
        _compare_content(ctx, _content(ctx.old_document, old_response, "before"),
                         _content(ctx.new_document, new_response, "after"),
                         "response", path, method, f"response:{status}")


def _operations(item: Mapping, label: str) -> dict[str, Mapping]:
    operations: dict[str, Mapping] = {}
    for method in HTTP_METHODS:
        if item.get(method) is not None:
            operations[method] = _mapping_or_empty(item[method], f"{label} {method}")
    return operations


def compare_openapi(base: Mapping, candidate: Mapping) -> OpenApiDiffReport:
    """Compare ``base`` (before) with ``candidate`` (after) OpenAPI documents.

    Args:
        base: The previous OpenAPI document, as a mapping.
        candidate: The new OpenAPI document, as a mapping.

    Returns:
        An :class:`OpenApiDiffReport` whose changes are sorted by path, method
        (path-level first), location, field, kind and message.

    Raises:
        TypeError: When a document is not a mapping.
        ValueError: When a part of the subset is malformed or a ``$ref`` is
            not local or cannot be resolved.
    """
    old_document = _require_mapping(base, "base")
    new_document = _require_mapping(candidate, "candidate")
    old_paths = _mapping_or_empty(old_document.get("paths"), "base 'paths'")
    new_paths = _mapping_or_empty(new_document.get("paths"), "candidate 'paths'")
    ctx = _Context(old_document, new_document)

    for path in sorted(set(old_paths) - set(new_paths)):
        ctx.add("path_removed", path, None, None, "", True, f"path {path} was removed")
    for path in sorted(set(new_paths) - set(old_paths)):
        ctx.add("path_added", path, None, None, "", False, f"path {path} was added")

    for path in sorted(set(old_paths) & set(new_paths)):
        old_item = _mapping_or_empty(
            _deref(old_document, old_paths[path], f"before {path}"), f"before {path}")
        new_item = _mapping_or_empty(
            _deref(new_document, new_paths[path], f"after {path}"), f"after {path}")
        old_ops = _operations(old_item, f"before {path}")
        new_ops = _operations(new_item, f"after {path}")

        for method in sorted(set(old_ops) - set(new_ops), key=_METHOD_ORDER.__getitem__):
            ctx.add("operation_removed", path, method, None, "", True,
                    f"operation {method.upper()} {path} was removed")
        for method in sorted(set(new_ops) - set(old_ops), key=_METHOD_ORDER.__getitem__):
            ctx.add("operation_added", path, method, None, "", False,
                    f"operation {method.upper()} {path} was added")
        for method in sorted(set(old_ops) & set(new_ops), key=_METHOD_ORDER.__getitem__):
            old_op, new_op = old_ops[method], new_ops[method]
            old_params = _effective_parameters(old_document, old_item, old_op, f"before {path}")
            new_params = _effective_parameters(new_document, new_item, new_op, f"after {path}")
            _compare_parameters(ctx, old_params, new_params, path, method)
            _compare_request_body(ctx, old_op, new_op, path, method)
            _compare_responses(ctx, old_op, new_op, path, method)

    ordered = sorted(
        ctx.changes,
        key=lambda c: (
            c.path,
            -1 if c.method is None else _METHOD_ORDER[c.method],
            c.location or "",
            c.field,
            c.kind,
            c.message,
        ),
    )
    return OpenApiDiffReport(changes=tuple(ordered))
