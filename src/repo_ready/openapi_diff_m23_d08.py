"""Compare two OpenAPI 3.x documents and classify each change as breaking or not.

Pure standard library.  :func:`compareOpenApiSpecs` walks the ``paths`` of a
base and a candidate document and returns an :class:`OpenApiSpecDiff` holding
one :class:`OpenApiSpecChange` per difference plus the gate verdict
``has_breaking_changes``.

Changes compared, by ``kind``:

``endpoint_removed`` (breaking) / ``endpoint_added`` (compatible)
    A path, or an HTTP method under a kept path, is gone or new.
``parameter_required_added`` (breaking)
    A parameter is new and required, or an optional one became required.
``parameter_added`` (compatible) / ``parameter_removed`` (compatible)
    A parameter is new and optional, or no longer declared.
``request_body_required`` (breaking)
    The request body became required, or was added as required.
``request_field_required`` (breaking)
    A request schema field is new and required, or an existing one became
    required.
``request_field_added`` (compatible) / ``request_field_removed`` (compatible)
    An optional request schema field is new or no longer declared.
``response_status_removed`` (breaking) / ``response_status_added`` (compatible)
    A response status code is no longer declared, or is new.
``response_property_removed`` (breaking) / ``response_property_added`` (compatible)
    A property of a response schema is gone or new.
``enum_narrowed`` (breaking) / ``enum_widened`` (compatible)
    An ``enum`` lost or gained values, or was introduced or dropped.

Parameters, request bodies and response schemas are compared per operation.
Schemas are compared recursively through ``properties``, ``items`` and
schema-valued ``additionalProperties``; the nested ``where`` of each change is
a JSON-pointer-like suffix such as ``/properties/user/properties/name``.
Local ``$ref`` pointers such as ``#/components/schemas/User`` are resolved in
the document they came from.  Other references and the combinators
(``allOf``, ``anyOf``, ...) are not followed.

Changes are sorted by path, then method in :data:`HTTP_METHODS` order, then
``where``, then kind in :data:`CHANGE_KINDS` order, then message, so the
result depends only on the documents' contents.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass

__all__ = [
    "BREAKING_KINDS",
    "CHANGE_KINDS",
    "HTTP_METHODS",
    "OpenApiSpecChange",
    "OpenApiSpecDiff",
    "compareOpenApiSpecs",
]

#: Every kind of change, in the order they are reported for one subject.
CHANGE_KINDS = (
    "endpoint_removed",
    "endpoint_added",
    "parameter_required_added",
    "parameter_added",
    "parameter_removed",
    "request_body_required",
    "request_field_required",
    "request_field_added",
    "request_field_removed",
    "response_status_removed",
    "response_status_added",
    "response_property_removed",
    "response_property_added",
    "enum_narrowed",
    "enum_widened",
)
_KIND_ORDER = {kind: index for index, kind in enumerate(CHANGE_KINDS)}

#: Kinds that break existing clients.  Every other kind is compatible.
BREAKING_KINDS = frozenset(
    {
        "endpoint_removed",
        "parameter_required_added",
        "request_body_required",
        "request_field_required",
        "response_status_removed",
        "response_property_removed",
        "enum_narrowed",
    }
)

#: Keys of an OpenAPI path item that declare operations.
HTTP_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")
_METHOD_ORDER = {method: index for index, method in enumerate(HTTP_METHODS)}


@dataclass(frozen=True)
class OpenApiSpecChange:
    """One difference between two OpenAPI documents.

    ``method`` is the lower-case HTTP method, or ``None`` for a path-level
    change.  ``where`` names the affected part of the operation (for example
    ``parameter query:limit`` or ``response 200 application/json``) and is an
    empty string for endpoint-level changes.  ``breaking`` is derived from
    ``kind`` through :data:`BREAKING_KINDS`.
    """

    kind: str
    breaking: bool
    path: str
    method: str | None
    where: str
    message: str

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class OpenApiSpecDiff:
    """The sorted changes between two documents and the gate verdict.

    ``has_breaking_changes`` is ``True`` when any change is breaking.
    """

    changes: list[OpenApiSpecChange]
    has_breaking_changes: bool

    def to_dict(self) -> dict[str, object]:
        return {
            "has_breaking_changes": self.has_breaking_changes,
            "changes": [change.to_dict() for change in self.changes],
        }


def _change(
    kind: str, path: str, method: str | None, where: str, message: str
) -> OpenApiSpecChange:
    return OpenApiSpecChange(kind, kind in BREAKING_KINDS, path, method, where, message)


def _document(value: object, label: str) -> Mapping:
    if not isinstance(value, Mapping):
        raise TypeError(f"{label} must be a mapping, got {type(value).__name__}")
    return value


def _object(value: object, label: str) -> Mapping:
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise ValueError(f"{label} must be an object, got {value!r}")
    return value


def _list(value: object, label: str) -> list:
    if value is None:
        return []
    if not isinstance(value, list):
        raise ValueError(f"{label} must be an array, got {value!r}")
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


def _methods(item: Mapping, label: str) -> dict[str, Mapping]:
    """Map each HTTP method declared by path item ``item`` to its operation."""
    operations: dict[str, Mapping] = {}
    for method in HTTP_METHODS:
        if item.get(method) is not None:
            operations[method] = _object(item[method], f"{label} {method}")
    return operations


def _parameters(
    document: Mapping, item: Mapping, operation: Mapping, label: str
) -> dict[tuple[str, str], Mapping]:
    """Map each parameter's ``(location, name)`` to its resolved declaration.

    Operation-level parameters override path-level ones with the same key.
    """
    result: dict[tuple[str, str], Mapping] = {}
    for declared in (item.get("parameters"), operation.get("parameters")):
        for entry in _list(declared, f"{label} parameters"):
            parameter = _resolve(document, entry, label)
            if not isinstance(parameter, Mapping):
                raise ValueError(f"{label}: parameter must be an object, got {parameter!r}")
            name, location = parameter.get("name"), parameter.get("in")
            if not isinstance(name, str) or not isinstance(location, str):
                raise ValueError(f"{label}: parameter needs string 'name' and 'in': {parameter!r}")
            result[(location, name)] = parameter
    return result


def _is_required(parameter: Mapping, location: str) -> bool:
    return location == "path" or parameter.get("required") is True


def _walk_schema(
    old_doc: Mapping,
    new_doc: Mapping,
    old_node: object,
    new_node: object,
    where: str,
    context: tuple[str, str | None],
    direction: str,
    changes: list[OpenApiSpecChange],
    active: set[tuple[int, int]],
) -> None:
    """Compare two schemas, recording changes under ``where``.

    ``direction`` is ``"request"`` or ``"response"``: a new required request
    field is breaking, and a removed response property is breaking.
    ``active`` holds the schema pairs being compared, so recursive ``$ref``
    cycles stop instead of looping.
    """
    path, method = context
    label = f"{where} in {path}"
    old = _resolve(old_doc, old_node, label)
    new = _resolve(new_doc, new_node, label)
    if not isinstance(old, Mapping) or not isinstance(new, Mapping):
        return
    key = (id(old), id(new))
    if key in active:
        return
    active.add(key)
    try:
        _compare_schema(old_doc, new_doc, old, new, where, context, direction, changes, active)
    finally:
        active.discard(key)


def _compare_schema(
    old_doc: Mapping,
    new_doc: Mapping,
    old: Mapping,
    new: Mapping,
    where: str,
    context: tuple[str, str | None],
    direction: str,
    changes: list[OpenApiSpecChange],
    active: set[tuple[int, int]],
) -> None:
    path, method = context
    label = f"{where} in {path}"
    old_enum, new_enum = old.get("enum"), new.get("enum")
    if isinstance(old_enum, list) and isinstance(new_enum, list):
        lost = [value for value in old_enum if value not in new_enum]
        gained = [value for value in new_enum if value not in old_enum]
        if lost:
            changes.append(_change("enum_narrowed", path, method, where,
                                   f"{where} enum no longer allows {lost!r}"))
        if gained:
            changes.append(_change("enum_widened", path, method, where,
                                   f"{where} enum now allows {gained!r}"))
    elif isinstance(new_enum, list):
        changes.append(_change("enum_narrowed", path, method, where,
                               f"{where} is now restricted to an enum"))
    elif isinstance(old_enum, list):
        changes.append(_change("enum_widened", path, method, where,
                               f"{where} enum was dropped"))

    old_props = _object(old.get("properties"), f"{label} properties")
    new_props = _object(new.get("properties"), f"{label} properties")
    old_required = set(_list(old.get("required"), f"{label} required"))
    new_required = set(_list(new.get("required"), f"{label} required"))
    request = direction == "request"
    for name in sorted(old_props.keys() | new_props.keys(), key=str):
        sub = f"{where}/properties/{name}"
        if name not in new_props:
            kind = "request_field_removed" if request else "response_property_removed"
            changes.append(_change(kind, path, method, sub, f"{sub} was removed"))
            continue
        if name not in old_props:
            if not request:
                kind = "response_property_added"
            elif name in new_required:
                kind = "request_field_required"
            else:
                kind = "request_field_added"
            changes.append(_change(kind, path, method, sub, f"{sub} was added"))
            continue
        if request and name in new_required and name not in old_required:
            changes.append(_change("request_field_required", path, method, sub,
                                   f"{sub} is now required"))
        _walk_schema(old_doc, new_doc, old_props[name], new_props[name], sub,
                     context, direction, changes, active)

    for keyword in ("items", "additionalProperties"):
        old_sub, new_sub = old.get(keyword), new.get(keyword)
        if isinstance(old_sub, Mapping) and isinstance(new_sub, Mapping):
            _walk_schema(old_doc, new_doc, old_sub, new_sub, f"{where}/{keyword}",
                         context, direction, changes, active)


def _compare_operation(
    old_doc: Mapping,
    new_doc: Mapping,
    old_item: Mapping,
    new_item: Mapping,
    old_op: Mapping,
    new_op: Mapping,
    path: str,
    method: str,
    changes: list[OpenApiSpecChange],
) -> None:
    context = (path, method)
    active: set[tuple[int, int]] = set()

    old_params = _parameters(old_doc, old_item, old_op, f"base {path} {method}")
    new_params = _parameters(new_doc, new_item, new_op, f"candidate {path} {method}")
    for location, name in sorted(old_params.keys() | new_params.keys()):
        where = f"parameter {location}:{name}"
        if (location, name) not in new_params:
            changes.append(_change("parameter_removed", path, method, where,
                                   f"{where} was removed"))
            continue
        new_param = new_params[(location, name)]
        if (location, name) not in old_params:
            kind = "parameter_required_added" if _is_required(new_param, location) else "parameter_added"
            changes.append(_change(kind, path, method, where, f"{where} was added"))
            continue
        old_param = old_params[(location, name)]
        if not _is_required(old_param, location) and _is_required(new_param, location):
            changes.append(_change("parameter_required_added", path, method, where,
                                   f"{where} is now required"))
        _walk_schema(old_doc, new_doc, old_param.get("schema"), new_param.get("schema"),
                     where, context, "request", changes, active)

    old_body = _resolve(old_doc, old_op.get("requestBody"), f"base {path} {method}")
    new_body = _resolve(new_doc, new_op.get("requestBody"), f"candidate {path} {method}")
    if isinstance(new_body, Mapping) and new_body.get("required") is True:
        was_required = isinstance(old_body, Mapping) and old_body.get("required") is True
        if not was_required:
            changes.append(_change("request_body_required", path, method, "requestBody",
                                   "request body is now required"))
    if isinstance(old_body, Mapping) and isinstance(new_body, Mapping):
        old_content = _object(old_body.get("content"), f"base {path} {method} content")
        new_content = _object(new_body.get("content"), f"candidate {path} {method} content")
        for media in sorted(old_content.keys() & new_content.keys(), key=str):
            _walk_schema(
                old_doc, new_doc,
                _object(old_content[media], f"base {path} {method} content").get("schema"),
                _object(new_content[media], f"candidate {path} {method} content").get("schema"),
                f"requestBody {media}", context, "request", changes, active,
            )

    old_responses = _object(old_op.get("responses"), f"base {path} {method} responses")
    new_responses = _object(new_op.get("responses"), f"candidate {path} {method} responses")
    for code in sorted(old_responses.keys() | new_responses.keys(), key=str):
        where = f"response {code}"
        if code not in new_responses:
            changes.append(_change("response_status_removed", path, method, where,
                                   f"{where} was removed"))
            continue
        if code not in old_responses:
            changes.append(_change("response_status_added", path, method, where,
                                   f"{where} was added"))
            continue
        old_content = _object(_object(old_responses[code], f"base {path} {method} response").get("content"),
                              f"base {path} {method} response content")
        new_content = _object(_object(new_responses[code], f"candidate {path} {method} response").get("content"),
                              f"candidate {path} {method} response content")
        for media in sorted(old_content.keys() & new_content.keys(), key=str):
            _walk_schema(
                old_doc, new_doc,
                _object(old_content[media], f"base {path} {method} response content").get("schema"),
                _object(new_content[media], f"candidate {path} {method} response content").get("schema"),
                f"{where} {media}", context, "response", changes, active,
            )


def _sort_key(change: OpenApiSpecChange) -> tuple:
    return (
        change.path,
        -1 if change.method is None else _METHOD_ORDER[change.method],
        change.where,
        _KIND_ORDER[change.kind],
        change.message,
    )


def compareOpenApiSpecs(base: object, candidate: object) -> OpenApiSpecDiff:
    """Compare OpenAPI document ``base`` with ``candidate``.

    Args:
        base: The previous document, as a mapping.
        candidate: The new document, as a mapping.

    Returns:
        An :class:`OpenApiSpecDiff` with the changes sorted deterministically
        and ``has_breaking_changes`` set when any change is breaking.

    Raises:
        TypeError: When a document is not a mapping.
        ValueError: When ``paths``, a path item, an operation, a parameter,
            a response, a ``required`` list or a ``$ref`` is malformed or
            cannot be resolved.
    """
    old_doc = _document(base, "base")
    new_doc = _document(candidate, "candidate")
    old_paths = _object(old_doc.get("paths"), "base paths")
    new_paths = _object(new_doc.get("paths"), "candidate paths")
    changes: list[OpenApiSpecChange] = []

    for path in sorted(old_paths.keys() | new_paths.keys(), key=str):
        if path not in new_paths:
            old_ops = _methods(_object(old_paths[path], f"base {path}"), f"base {path}")
            for method in old_ops or {None: None}:
                route = f"{method.upper()} {path}" if method else path
                changes.append(_change("endpoint_removed", path, method, "",
                                       f"endpoint {route} was removed"))
            continue
        if path not in old_paths:
            new_ops = _methods(_object(new_paths[path], f"candidate {path}"), f"candidate {path}")
            for method in new_ops or {None: None}:
                route = f"{method.upper()} {path}" if method else path
                changes.append(_change("endpoint_added", path, method, "",
                                       f"endpoint {route} was added"))
            continue

        old_item = _object(old_paths[path], f"base {path}")
        new_item = _object(new_paths[path], f"candidate {path}")
        old_ops = _methods(old_item, f"base {path}")
        new_ops = _methods(new_item, f"candidate {path}")
        for method in sorted(old_ops.keys() | new_ops.keys(), key=_METHOD_ORDER.get):
            route = f"{method.upper()} {path}"
            if method not in new_ops:
                changes.append(_change("endpoint_removed", path, method, "",
                                       f"endpoint {route} was removed"))
            elif method not in old_ops:
                changes.append(_change("endpoint_added", path, method, "",
                                       f"endpoint {route} was added"))
            else:
                _compare_operation(old_doc, new_doc, old_item, new_item,
                                   old_ops[method], new_ops[method], path, method, changes)

    changes = sorted(changes, key=_sort_key)
    return OpenApiSpecDiff(changes, any(change.breaking for change in changes))
