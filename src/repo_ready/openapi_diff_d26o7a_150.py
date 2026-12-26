"""Compare two OpenAPI 3.x documents and classify each change as breaking or not.

Pure standard library.  :func:`compare_openapi` takes the ``base`` document
(the currently published API) and the ``candidate`` document (the proposed
one) and returns a :class:`DiffReport` holding one :class:`ApiChange` per
difference, breaking or not, sorted deterministically, plus the boolean
``has_breaking_changes`` gate verdict.

The subset compared is:

* paths and HTTP methods (``path_removed``/``operation_removed`` are breaking,
  ``path_added``/``operation_added`` are not);
* parameters of each operation, merged with the path-level ones, matched by
  ``(in, name)``;
* request bodies and their schemas, per media type;
* response status codes, their media types and their schemas.

Schemas are walked through ``properties`` and ``items`` recursively, so nested
objects and arrays are compared too.  Local ``$ref`` pointers are resolved.
``allOf``/``oneOf``/``anyOf`` are not interpreted.

Breaking (a client written against ``base`` can fail against ``candidate``):

* a path, operation, response status code or request media type removed;
* a required parameter added, or an optional one made required;
* a request body made required, or added as required;
* a request field newly required (added as required, or made required);
* a response property removed;
* a field's ``type`` changed;
* an ``enum`` narrowed: a constraint added where there was none, or values
  removed.  This applies to requests and to responses alike.

Non-breaking: the additions and relaxations of the same things (a new path,
method, status code, response property or optional field; an optional
parameter; a request field, parameter or body made optional; an enum widened
or dropped), and a removed request field or parameter.

Record fields: ``location`` is ``path``/``query``/``header``/``cookie`` for a
parameter, ``request_body`` or ``response`` for a body; ``status`` is the
response status code; ``media_type`` is the media type; ``field`` is the
parameter name or the dotted schema field path (``user.email``, ``items[].id``,
``""`` for the body schema itself).  Sorting uses these fields, so the output
depends only on the documents' contents.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass

__all__ = [
    "DiffReport",
    "ApiChange",
    "compare_openapi",
]

HTTP_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")
PARAMETER_LOCATIONS = ("path", "query", "header", "cookie")


@dataclass(frozen=True)
class ApiChange:
    """One difference between the base and candidate documents.

    ``breaking`` tells whether the change can break an existing client.
    ``method``, ``location``, ``status``, ``media_type`` and ``field`` are
    ``None`` when they do not apply to the change.
    """

    kind: str
    breaking: bool
    path: str
    method: str | None
    location: str | None
    status: str | None
    media_type: str | None
    field: str | None
    message: str


@dataclass(frozen=True)
class DiffReport:
    """The sorted changes and the gate verdict: ``True`` when any is breaking."""

    changes: tuple[ApiChange, ...]
    has_breaking_changes: bool


class _Context:
    """Document-level state for one comparison."""

    def __init__(self, base: Mapping, candidate: Mapping) -> None:
        self.base = base
        self.candidate = candidate
        self.changes: list[ApiChange] = []
        self.path = ""
        self.method: str | None = None

    def add(
        self,
        kind: str,
        breaking: bool,
        message: str,
        *,
        location: str | None = None,
        status: str | None = None,
        media_type: str | None = None,
        field: str | None = None,
    ) -> None:
        self.changes.append(
            ApiChange(
                kind=kind,
                breaking=breaking,
                path=self.path,
                method=self.method,
                location=location,
                status=status,
                media_type=media_type,
                field=field,
                message=message,
            )
        )


def _load(document: object, label: str) -> Mapping:
    if isinstance(document, (str, bytes, bytearray)):
        try:
            document = json.loads(document)
        except ValueError as error:
            raise ValueError(f"{label} is not valid JSON: {error}") from None
    if not isinstance(document, Mapping):
        raise TypeError(f"{label} must be a JSON object, got {type(document).__name__}")
    return document


def _mapping(value: object, label: str) -> Mapping:
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise ValueError(f"{label} must be an object, got {type(value).__name__}")
    return value


def _resolve(document: Mapping, node: object, label: str) -> object:
    """Follow local ``$ref`` pointers from ``node`` to the object they name."""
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


def _parameters(document: Mapping, declared: object, label: str) -> dict[tuple[str, str], Mapping]:
    """Map each parameter's ``(in, name)`` to its resolved definition."""
    if declared is None:
        return {}
    if not isinstance(declared, list):
        raise ValueError(f"{label}: 'parameters' must be an array")
    result: dict[tuple[str, str], Mapping] = {}
    for entry in declared:
        parameter = _resolve(document, entry, label)
        if not isinstance(parameter, Mapping):
            raise ValueError(f"{label}: parameter must be an object, got {parameter!r}")
        name, location = parameter.get("name"), parameter.get("in")
        if not isinstance(name, str) or not isinstance(location, str):
            raise ValueError(f"{label}: parameter needs string 'name' and 'in': {parameter!r}")
        result[(location, name)] = parameter
    return result


def _operations(document: Mapping, item: Mapping, label: str) -> dict[str, tuple[Mapping, dict]]:
    """Map each method of a path item to ``(operation, effective parameters)``."""
    shared = _parameters(document, item.get("parameters"), label)
    operations: dict[str, tuple[Mapping, dict]] = {}
    for method in HTTP_METHODS:
        if method not in item:
            continue
        operation = item[method]
        if not isinstance(operation, Mapping):
            raise ValueError(f"{label}: operation {method} must be an object")
        own = _parameters(document, operation.get("parameters"), f"{label} {method}")
        operations[method] = (operation, {**shared, **own})
    return operations


def _required(parameter: Mapping) -> bool:
    return parameter.get("in") == "path" or parameter.get("required") is True


def _schema_of(document: Mapping, container: Mapping, label: str) -> Mapping:
    """The schema of a parameter or media type; an empty mapping when absent."""
    schema = _resolve(document, container.get("schema", {}), label)
    return _mapping(schema, f"{label} schema")


def _compare_enum(ctx: _Context, old: Mapping, new: Mapping, scope: dict, field: str) -> None:
    old_enum, new_enum = old.get("enum"), new.get("enum")
    if old_enum is None and new_enum is None:
        return
    if old_enum is None:
        ctx.add("enum_narrowed", True, f"{_where(scope, field)} now has an enum", field=field, **scope)
        return
    if new_enum is None:
        ctx.add("enum_widened", False, f"{_where(scope, field)} no longer has an enum", field=field, **scope)
        return
    removed = [value for value in old_enum if value not in new_enum]
    added = [value for value in new_enum if value not in old_enum]
    if removed:
        ctx.add(
            "enum_narrowed", True,
            f"{_where(scope, field)} enum lost values {removed!r}", field=field, **scope,
        )
    if added:
        ctx.add(
            "enum_widened", False,
            f"{_where(scope, field)} enum gained values {added!r}", field=field, **scope,
        )


def _where(scope: dict, field: str) -> str:
    """A human label for the place a schema field sits, used in messages."""
    place = scope.get("location") or ""
    if scope.get("status"):
        place = f"response {scope['status']}"
    if scope.get("media_type"):
        place = f"{place} {scope['media_type']}".strip()
    return f"{place} {field}".strip() or "schema"


def _compare_schema(
    ctx: _Context,
    old: Mapping,
    new: Mapping,
    direction: str,
    scope: dict,
    field: str,
    stack: set[tuple[int, int]],
) -> None:
    """Compare two resolved schemas; ``direction`` is ``request`` or ``response``."""
    pair = (id(old), id(new))
    if pair in stack:  # recursive schema already being compared
        return
    stack.add(pair)
    try:
        if "type" in old and "type" in new and old["type"] != new["type"]:
            ctx.add(
                "type_changed", True,
                f"{_where(scope, field)} type changed from {old['type']!r} to {new['type']!r}",
                field=field, **scope,
            )
        _compare_enum(ctx, old, new, scope, field)

        old_props = _mapping(old.get("properties"), "properties")
        new_props = _mapping(new.get("properties"), "properties")
        old_required = set(old.get("required") or [])
        new_required = set(new.get("required") or [])

        for name in old_props:
            if name in new_props:
                continue
            child = _join(field, name)
            if direction == "request":
                ctx.add(
                    "request_field_removed", False,
                    f"request field {child} was removed", field=child, **scope,
                )
            else:
                ctx.add(
                    "response_property_removed", True,
                    f"response property {child} was removed", field=child, **scope,
                )
        for name, child_schema in new_props.items():
            if name in old_props:
                continue
            child = _join(field, name)
            if direction == "request":
                if name in new_required:
                    ctx.add(
                        "request_field_required", True,
                        f"request field {child} was added as required", field=child, **scope,
                    )
                else:
                    ctx.add(
                        "request_field_added", False,
                        f"optional request field {child} was added", field=child, **scope,
                    )
            else:
                ctx.add(
                    "response_property_added", False,
                    f"response property {child} was added", field=child, **scope,
                )

        for name in old_props:
            if name not in new_props:
                continue
            child = _join(field, name)
            if direction == "request":
                if name in new_required and name not in old_required:
                    ctx.add(
                        "request_field_required", True,
                        f"request field {child} became required", field=child, **scope,
                    )
                elif name in old_required and name not in new_required:
                    ctx.add(
                        "request_field_optional", False,
                        f"request field {child} became optional", field=child, **scope,
                    )
            _compare_schema(
                ctx,
                _resolve_schema(ctx.base, old_props[name], f"base {child}"),
                _resolve_schema(ctx.candidate, new_props[name], f"candidate {child}"),
                direction, scope, child, stack,
            )

        if isinstance(old.get("items"), Mapping) and isinstance(new.get("items"), Mapping):
            _compare_schema(
                ctx,
                _resolve_schema(ctx.base, old["items"], f"base {field}[]"),
                _resolve_schema(ctx.candidate, new["items"], f"candidate {field}[]"),
                direction, scope, f"{field}[]", stack,
            )
    finally:
        stack.discard(pair)


def _join(field: str, name: str) -> str:
    return f"{field}.{name}" if field else name


def _resolve_schema(document: Mapping, node: object, label: str) -> Mapping:
    schema = _resolve(document, node, label)
    if not isinstance(schema, Mapping):
        raise ValueError(f"{label}: schema must be an object, got {schema!r}")
    return schema


def _compare_parameters(ctx: _Context, old: dict, new: dict) -> None:
    for key in old:
        location, name = key
        if key not in new:
            ctx.add(
                "parameter_removed", False,
                f"{location} parameter {name} was removed",
                location=location, field=name,
            )
    for key, new_param in new.items():
        location, name = key
        if key not in old:
            if _required(new_param):
                ctx.add(
                    "required_parameter_added", True,
                    f"required {location} parameter {name} was added",
                    location=location, field=name,
                )
            else:
                ctx.add(
                    "optional_parameter_added", False,
                    f"optional {location} parameter {name} was added",
                    location=location, field=name,
                )
            continue
        old_param = old[key]
        was, now = _required(old_param), _required(new_param)
        if now and not was:
            ctx.add(
                "parameter_required", True,
                f"{location} parameter {name} became required",
                location=location, field=name,
            )
        elif was and not now:
            ctx.add(
                "parameter_optional", False,
                f"{location} parameter {name} became optional",
                location=location, field=name,
            )
        old_schema = _schema_of(ctx.base, old_param, f"base {location} {name}")
        new_schema = _schema_of(ctx.candidate, new_param, f"candidate {location} {name}")
        _compare_schema(
            ctx, old_schema, new_schema, "request",
            {"location": location}, name, set(),
        )


def _compare_request_body(ctx: _Context, old: Mapping, new: Mapping) -> None:
    scope = {"location": "request_body"}
    if not old and new:
        if new.get("required") is True:
            ctx.add("request_body_required", True, "a required request body was added", **scope)
        else:
            ctx.add("request_body_added", False, "an optional request body was added", **scope)
        return
    if old and not new:
        ctx.add("request_body_removed", False, "the request body was removed", **scope)
        return
    if old.get("required") is not True and new.get("required") is True:
        ctx.add("request_body_required", True, "the request body became required", **scope)
    elif old.get("required") is True and new.get("required") is not True:
        ctx.add("request_body_optional", False, "the request body became optional", **scope)
    _compare_content(ctx, old, new, "request", scope)


def _compare_content(ctx: _Context, old: Mapping, new: Mapping, direction: str, scope: dict) -> None:
    """Compare the ``content`` media types of a request body or response."""
    old_content = _mapping(old.get("content"), "content")
    new_content = _mapping(new.get("content"), "content")
    for media in old_content:
        if media not in new_content:
            ctx.add(
                "media_type_removed", True,
                f"{direction} media type {media} was removed",
                media_type=media, **scope,
            )
    for media in new_content:
        if media not in old_content:
            ctx.add(
                "media_type_added", False,
                f"{direction} media type {media} was added",
                media_type=media, **scope,
            )
    for media in old_content:
        if media not in new_content:
            continue
        old_schema = _schema_of(ctx.base, _mapping(old_content[media], "media type"), f"base {media}")
        new_schema = _schema_of(
            ctx.candidate, _mapping(new_content[media], "media type"), f"candidate {media}"
        )
        _compare_schema(
            ctx, old_schema, new_schema, direction,
            {**scope, "media_type": media}, "", set(),
        )


def _compare_responses(ctx: _Context, old: Mapping, new: Mapping) -> None:
    old_responses = _mapping(old.get("responses"), "responses")
    new_responses = _mapping(new.get("responses"), "responses")
    for status in old_responses:
        if status not in new_responses:
            ctx.add(
                "response_status_removed", True,
                f"response {status} was removed", location="response", status=str(status),
            )
    for status in new_responses:
        if status not in old_responses:
            ctx.add(
                "response_status_added", False,
                f"response {status} was added", location="response", status=str(status),
            )
    for status in old_responses:
        if status not in new_responses:
            continue
        old_response = _resolve(ctx.base, old_responses[status], f"base response {status}")
        new_response = _resolve(ctx.candidate, new_responses[status], f"candidate response {status}")
        _compare_content(
            ctx,
            _mapping(old_response, f"base response {status}"),
            _mapping(new_response, f"candidate response {status}"),
            "response",
            {"location": "response", "status": str(status)},
        )


def _compare_paths(ctx: _Context, old_paths: Mapping, new_paths: Mapping) -> None:
    for path in old_paths:
        if path not in new_paths:
            ctx.path = path
            ctx.method = None
            ctx.add("path_removed", True, f"path {path} was removed")
    for path in new_paths:
        if path not in old_paths:
            ctx.path = path
            ctx.method = None
            ctx.add("path_added", False, f"path {path} was added")
    for path in old_paths:
        if path not in new_paths:
            continue
        ctx.path = path
        old_item = _mapping(old_paths[path], f"base {path}")
        new_item = _mapping(new_paths[path], f"candidate {path}")
        old_ops = _operations(ctx.base, old_item, f"base {path}")
        new_ops = _operations(ctx.candidate, new_item, f"candidate {path}")
        for method in HTTP_METHODS:
            if method in old_ops and method not in new_ops:
                ctx.method = method
                ctx.add("operation_removed", True, f"operation {method.upper()} {path} was removed")
            if method in new_ops and method not in old_ops:
                ctx.method = method
                ctx.add("operation_added", False, f"operation {method.upper()} {path} was added")
        for method in HTTP_METHODS:
            if method not in old_ops or method not in new_ops:
                continue
            ctx.method = method
            old_op, old_params = old_ops[method]
            new_op, new_params = new_ops[method]
            _compare_parameters(ctx, old_params, new_params)
            if old_op.get("requestBody") is not None or new_op.get("requestBody") is not None:
                old_body = _mapping(
                    _resolve(ctx.base, old_op.get("requestBody"), f"base {method} {path} requestBody"),
                    "requestBody",
                )
                new_body = _mapping(
                    _resolve(ctx.candidate, new_op.get("requestBody"), f"candidate {method} {path} requestBody"),
                    "requestBody",
                )
                _compare_request_body(ctx, old_body, new_body)
            _compare_responses(ctx, old_op, new_op)
        ctx.method = None


def _sort_key(change: ApiChange) -> tuple[str, ...]:
    return (
        change.path,
        change.method or "",
        change.location or "",
        change.status or "",
        change.media_type or "",
        change.field or "",
        change.kind,
        change.message,
    )


def compare_openapi(base: object, candidate: object) -> DiffReport:
    """Compare the ``base`` and ``candidate`` OpenAPI documents.

    Args:
        base: The published document, as a mapping or JSON text.
        candidate: The proposed document, as a mapping or JSON text.

    Returns:
        A :class:`DiffReport` whose ``changes`` are sorted by path, method,
        location, status, media type, field, kind and message, and whose
        ``has_breaking_changes`` is ``True`` when any change is breaking.

    Raises:
        TypeError: When a document is not a JSON object.
        ValueError: When a document is not valid JSON, or a part of it that is
            compared is malformed, or a ``$ref`` is not local or unresolvable.
    """
    base_doc = _load(base, "base")
    candidate_doc = _load(candidate, "candidate")
    old_paths = _mapping(base_doc.get("paths"), "base 'paths'")
    new_paths = _mapping(candidate_doc.get("paths"), "candidate 'paths'")
    ctx = _Context(base_doc, candidate_doc)
    _compare_paths(ctx, old_paths, new_paths)
    changes = tuple(sorted(ctx.changes, key=_sort_key))
    return DiffReport(
        changes=changes,
        has_breaking_changes=any(change.breaking for change in changes),
    )
