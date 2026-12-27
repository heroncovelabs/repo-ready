"""Compare two OpenAPI 3.x documents and classify each change as breaking or not.

Pure standard library.  :func:`compare_openapi` walks the ``paths`` of a base
and a candidate document and returns an :class:`OpenApiDiffReport` holding one
:class:`OpenApiChange` per difference, sorted deterministically, plus the
boolean gate verdict :attr:`OpenApiDiffReport.has_breaking_changes`.

Compared: paths, HTTP methods, parameters (path-level parameters are merged
with operation-level ones by ``(in, name)``), request body schema fields,
response status codes and response schema fields.  Nested object properties
and array ``items`` are compared recursively.  Local ``$ref`` pointers such as
``#/components/schemas/Pet`` are resolved against their own document.

Breaking kinds (see :data:`BREAKING_KINDS`):

``endpoint_removed``
    A path, or an HTTP method on a kept path, is gone.
``response_removed``
    A response status code is gone.
``required_param_added``
    A parameter is now required: new and required, or optional and now required.
``request_body_required_added``
    A request body became required.
``request_field_required_added``
    A request schema field is new and required, or became required.
``response_field_removed``
    A response schema property is gone.
``enum_narrowed``
    An enum lost values, or was introduced where there was none.
``type_changed``
    A schema's ``type`` changed.

Non-breaking kinds: ``endpoint_added``, ``response_added``, ``param_added``,
``param_removed``, ``request_field_added``, ``request_field_removed``,
``response_field_added`` and ``enum_widened``.

Changes are sorted by path, then method in :data:`HTTP_METHODS` order, then
location, then kind in :data:`CHANGE_KINDS` order, then detail.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass

__all__ = [
    "BREAKING_KINDS",
    "CHANGE_KINDS",
    "HTTP_METHODS",
    "OpenApiChange",
    "OpenApiDiffReport",
    "compare_openapi",
]

HTTP_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")
_METHOD_ORDER = {method: index for index, method in enumerate(HTTP_METHODS)}

CHANGE_KINDS = (
    "endpoint_removed",
    "endpoint_added",
    "response_removed",
    "response_added",
    "required_param_added",
    "param_added",
    "param_removed",
    "request_body_required_added",
    "request_field_required_added",
    "request_field_added",
    "request_field_removed",
    "response_field_removed",
    "response_field_added",
    "enum_narrowed",
    "enum_widened",
    "type_changed",
)
BREAKING_KINDS = frozenset(
    {
        "endpoint_removed",
        "response_removed",
        "required_param_added",
        "request_body_required_added",
        "request_field_required_added",
        "response_field_removed",
        "enum_narrowed",
        "type_changed",
    }
)
_KIND_ORDER = {kind: index for index, kind in enumerate(CHANGE_KINDS)}
_MAX_REF_HOPS = 32


@dataclass(frozen=True)
class OpenApiChange:
    """One difference between the base and the candidate document.

    ``path`` is the URL template.  ``method`` is empty for path-level changes.
    ``location`` names the parameter, status code, media type or schema field
    concerned, and is empty for endpoint-level changes.
    """

    kind: str
    path: str
    method: str
    location: str
    breaking: bool
    detail: str = ""


@dataclass(frozen=True)
class OpenApiDiffReport:
    """The sorted changes between two documents and the gate verdict."""

    changes: tuple[OpenApiChange, ...]

    @property
    def breaking_changes(self) -> tuple[OpenApiChange, ...]:
        return tuple(change for change in self.changes if change.breaking)

    @property
    def has_breaking_changes(self) -> bool:
        return any(change.breaking for change in self.changes)


def _change(kind: str, path: str, method: str, location: str, detail: str = "") -> OpenApiChange:
    return OpenApiChange(
        kind=kind,
        path=path,
        method=method,
        location=location,
        breaking=kind in BREAKING_KINDS,
        detail=detail,
    )


def _mapping(value: object, label: str) -> Mapping:
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise TypeError(f"{label} must be a mapping, got {type(value).__name__}")
    return value


def _resolve(document: Mapping, node: object) -> object:
    """Follow local ``$ref`` pointers in ``node`` until a non-reference is reached."""
    hops = 0
    while isinstance(node, Mapping) and isinstance(node.get("$ref"), str):
        ref = node["$ref"]
        if not ref.startswith("#/"):
            raise ValueError(f"unsupported $ref {ref!r}: only local references are resolved")
        target: object = document
        for token in ref[2:].split("/"):
            token = token.replace("~1", "/").replace("~0", "~")
            if not isinstance(target, Mapping) or token not in target:
                raise ValueError(f"unresolvable $ref {ref!r}")
            target = target[token]
        node = target
        hops += 1
        if hops > _MAX_REF_HOPS:
            raise ValueError(f"$ref chain too long or cyclic at {ref!r}")
    return node


def _parameters(document: Mapping, item: Mapping, operation: Mapping) -> dict:
    """Map ``(in, name)`` to whether the parameter is required, operation overriding path."""
    merged: dict = {}
    for source in (item, operation):
        for raw in source.get("parameters") or []:
            param = _resolve(document, raw)
            if not isinstance(param, Mapping):
                raise TypeError("parameter entries must be mappings")
            location = str(param.get("in", ""))
            name = str(param.get("name", ""))
            merged[(location, name)] = param.get("required") is True or location == "path"
    return merged


def _compare_parameters(base, candidate, path, method, old_item, new_item, old_op, new_op, out):
    old_params = _parameters(base, old_item, old_op)
    new_params = _parameters(candidate, new_item, new_op)
    for key in sorted(set(old_params) | set(new_params)):
        location = f"parameters.{key[0]}.{key[1]}"
        if key not in new_params:
            out.append(_change("param_removed", path, method, location))
        elif key not in old_params:
            kind = "required_param_added" if new_params[key] else "param_added"
            out.append(_change(kind, path, method, location))
        elif new_params[key] and not old_params[key]:
            out.append(_change("required_param_added", path, method, location, "became required"))


def _compare_content(base, candidate, path, method, prefix, old_node, new_node, side, out):
    old_content = _mapping(_resolve(base, old_node) or {}, "content").get("content") or {}
    new_content = _mapping(_resolve(candidate, new_node) or {}, "content").get("content") or {}
    for media in sorted(set(old_content) & set(new_content)):
        old_schema = _mapping(old_content[media], "media type").get("schema")
        new_schema = _mapping(new_content[media], "media type").get("schema")
        if old_schema is None or new_schema is None:
            continue
        _compare_schema(
            base,
            candidate,
            path,
            method,
            f"{prefix}.{media}",
            old_schema,
            new_schema,
            side,
            out,
            frozenset(),
        )


def _compare_schema(base, candidate, path, method, location, old, new, side, out, visiting):
    """Compare two schemas.  ``side`` is ``"request"`` or ``"response"``."""
    old = _resolve(base, old)
    new = _resolve(candidate, new)
    if not isinstance(old, Mapping) or not isinstance(new, Mapping):
        return
    pair = (id(old), id(new))
    if pair in visiting:
        return
    visiting = visiting | {pair}

    old_type, new_type = old.get("type"), new.get("type")
    if old_type is not None and new_type is not None and old_type != new_type:
        out.append(_change("type_changed", path, method, location, f"{old_type} -> {new_type}"))

    old_enum, new_enum = old.get("enum"), new.get("enum")
    if isinstance(new_enum, list):
        if not isinstance(old_enum, list):
            out.append(_change("enum_narrowed", path, method, location, "enum introduced"))
        else:
            lost = [value for value in old_enum if value not in new_enum]
            gained = [value for value in new_enum if value not in old_enum]
            if lost:
                detail = "values removed: " + json.dumps(lost, sort_keys=True)
                out.append(_change("enum_narrowed", path, method, location, detail))
            if gained:
                detail = "values added: " + json.dumps(gained, sort_keys=True)
                out.append(_change("enum_widened", path, method, location, detail))
    elif isinstance(old_enum, list):
        out.append(_change("enum_widened", path, method, location, "enum removed"))

    old_props = _mapping(old.get("properties"), "properties")
    new_props = _mapping(new.get("properties"), "properties")
    old_required = set(old.get("required") or [])
    new_required = set(new.get("required") or [])
    for name in sorted(set(old_props) | set(new_props)):
        field = f"{location}.{name}" if location else name
        if name not in new_props:
            if side == "response":
                out.append(_change("response_field_removed", path, method, field))
            else:
                out.append(_change("request_field_removed", path, method, field))
        elif name not in old_props:
            if side == "request" and name in new_required:
                out.append(_change("request_field_required_added", path, method, field, "new field"))
            elif side == "request":
                out.append(_change("request_field_added", path, method, field))
            else:
                out.append(_change("response_field_added", path, method, field))
        else:
            if side == "request" and name in new_required and name not in old_required:
                out.append(_change("request_field_required_added", path, method, field, "became required"))
            _compare_schema(
                base, candidate, path, method, field,
                old_props[name], new_props[name], side, out, visiting,
            )

    if isinstance(old.get("items"), Mapping) and isinstance(new.get("items"), Mapping):
        _compare_schema(
            base, candidate, path, method, f"{location}[]",
            old["items"], new["items"], side, out, visiting,
        )


def _compare_operation(base, candidate, path, method, old_item, new_item, out):
    old_op = _mapping(old_item.get(method), f"{path}.{method}")
    new_op = _mapping(new_item.get(method), f"{path}.{method}")
    _compare_parameters(base, candidate, path, method, old_item, new_item, old_op, new_op, out)

    old_body = _resolve(base, old_op.get("requestBody"))
    new_body = _resolve(candidate, new_op.get("requestBody"))
    if old_body is None and new_body is not None:
        if _mapping(new_body, "requestBody").get("required") is True:
            out.append(_change("request_body_required_added", path, method, "requestBody"))
    elif old_body is not None and new_body is not None:
        _compare_content(base, candidate, path, method, "requestBody",
                         old_body, new_body, "request", out)

    old_responses = _mapping(old_op.get("responses"), f"{path}.{method}.responses")
    new_responses = _mapping(new_op.get("responses"), f"{path}.{method}.responses")
    for status in sorted(set(old_responses) | set(new_responses), key=str):
        location = f"responses.{status}"
        if status not in new_responses:
            out.append(_change("response_removed", path, method, location))
        elif status not in old_responses:
            out.append(_change("response_added", path, method, location))
        else:
            _compare_content(base, candidate, path, method, location,
                             old_responses[status], new_responses[status], "response", out)


def _compare_path(base, candidate, path, old_item, new_item, out):
    old_item = _mapping(old_item, f"paths.{path}")
    new_item = _mapping(new_item, f"paths.{path}")
    old_methods = {method for method in HTTP_METHODS if method in old_item}
    new_methods = {method for method in HTTP_METHODS if method in new_item}
    for method in sorted(old_methods - new_methods, key=_METHOD_ORDER.get):
        out.append(_change("endpoint_removed", path, method, ""))
    for method in sorted(new_methods - old_methods, key=_METHOD_ORDER.get):
        out.append(_change("endpoint_added", path, method, ""))
    for method in sorted(old_methods & new_methods, key=_METHOD_ORDER.get):
        _compare_operation(base, candidate, path, method, old_item, new_item, out)


def _sort_key(change: OpenApiChange) -> tuple:
    return (
        change.path,
        _METHOD_ORDER.get(change.method, len(HTTP_METHODS)),
        change.method,
        change.location,
        _KIND_ORDER[change.kind],
        change.detail,
    )


def compare_openapi(base: Mapping, candidate: Mapping) -> OpenApiDiffReport:
    """Compare the ``paths`` of two OpenAPI 3.x documents.

    Both arguments must be mappings (a missing ``paths`` counts as empty).
    Raises :class:`TypeError` for malformed structure and :class:`ValueError`
    for unresolvable or non-local ``$ref`` pointers.
    """
    if not isinstance(base, Mapping):
        raise TypeError(f"base must be a mapping, got {type(base).__name__}")
    if not isinstance(candidate, Mapping):
        raise TypeError(f"candidate must be a mapping, got {type(candidate).__name__}")
    old_paths = _mapping(base.get("paths"), "base.paths")
    new_paths = _mapping(candidate.get("paths"), "candidate.paths")

    out: list[OpenApiChange] = []
    for path in sorted(set(old_paths) | set(new_paths)):
        if path not in new_paths:
            out.append(_change("endpoint_removed", path, "", ""))
        elif path not in old_paths:
            out.append(_change("endpoint_added", path, "", ""))
        else:
            _compare_path(base, candidate, path, old_paths[path], new_paths[path], out)

    changes = tuple(sorted(out, key=_sort_key))
    return OpenApiDiffReport(changes=changes)
