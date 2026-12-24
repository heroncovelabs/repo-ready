"""Compare two OpenAPI 3.x documents and classify each change as breaking or not.

Pure standard library.  :func:`compareOpenApiSpecs` walks the ``paths`` of a
base and a candidate document and returns an :class:`OpenApiDiffReport` with
one :class:`OpenApiChange` per difference and a ``has_breaking_changes``
gate verdict.

Breaking kinds (see :data:`BREAKING_KINDS`):

``path_removed`` / ``operation_removed``
    A path, or an HTTP method on a kept path, is gone.  Operations under a
    removed path are not reported separately.
``parameter_required_added``
    A parameter is new and required, or an existing one became required.
``request_body_required_added``
    The request body is new and required, or became required.
``request_field_required_added``
    A request schema field is new and required, or became required.
``response_status_removed``
    A response status code the operation declared is gone.
``response_property_removed``
    A response schema property is gone.
``enum_narrowed``
    An ``enum`` lost values, or was introduced where there was none.

Non-breaking kinds: ``path_added``, ``operation_added``, ``parameter_added``,
``parameter_removed``, ``request_field_added``, ``request_field_removed``,
``response_status_added``, ``response_property_added``.

Schemas are compared recursively through ``properties``, ``items`` and
schema-valued ``additionalProperties``.  Local ``$ref`` pointers such as
``#/components/schemas/User`` are resolved.  Each change's ``path`` is the
API path, ``method`` the lower-case HTTP method (``None`` for path-level
changes), and ``subject`` the parameter (``in:name``), field (dotted, with
``[]`` for array items), or status code concerned.

Changes are sorted by path, method in :data:`HTTP_METHODS` order, kind in
:data:`CHANGE_KINDS` order, subject and detail, so the result depends only on
the documents' contents.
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
    "compareOpenApiSpecs",
]

#: Kinds of change, in the order they are reported for one operation.
CHANGE_KINDS = (
    "path_removed",
    "operation_removed",
    "parameter_required_added",
    "request_body_required_added",
    "request_field_required_added",
    "response_status_removed",
    "response_property_removed",
    "enum_narrowed",
    "path_added",
    "operation_added",
    "parameter_added",
    "parameter_removed",
    "request_field_added",
    "request_field_removed",
    "response_status_added",
    "response_property_added",
)
_KIND_ORDER = {kind: index for index, kind in enumerate(CHANGE_KINDS)}

#: Kinds that break existing clients.
BREAKING_KINDS = frozenset(CHANGE_KINDS[:8])

#: Keys of an OpenAPI path item that declare operations.
HTTP_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")
_METHOD_ORDER = {method: index for index, method in enumerate(HTTP_METHODS)}

_MAX_DEPTH = 32


@dataclass(frozen=True)
class OpenApiChange:
    """One difference between two OpenAPI documents.

    ``method`` is ``None`` for path-level changes.  ``subject`` names the
    parameter, field or status code concerned, and is empty for operations.
    """

    path: str
    method: str | None
    kind: str
    subject: str = ""
    detail: str = ""

    @property
    def breaking(self) -> bool:
        return self.kind in BREAKING_KINDS


@dataclass(frozen=True)
class OpenApiDiffReport:
    """Sorted changes plus the gate verdict."""

    changes: tuple[OpenApiChange, ...] = ()

    @property
    def has_breaking_changes(self) -> bool:
        return any(change.breaking for change in self.changes)


def compareOpenApiSpecs(base: object, candidate: object) -> OpenApiDiffReport:
    """Compare two OpenAPI 3.x documents (mappings) and report every change.

    Raises :class:`TypeError` when a document, or its ``paths``, is not a mapping.
    """
    base_doc = _document(base, "base")
    candidate_doc = _document(candidate, "candidate")
    old_paths = _paths(base_doc, "base")
    new_paths = _paths(candidate_doc, "candidate")

    out: list[OpenApiChange] = []
    for api_path in sorted(set(old_paths) | set(new_paths)):
        where = (api_path, None)
        if api_path not in new_paths:
            _add(out, where, "path_removed")
        elif api_path not in old_paths:
            _add(out, where, "path_added")
        else:
            _diff_path(base_doc, old_paths[api_path], candidate_doc, new_paths[api_path], api_path, out)

    out.sort(key=_sort_key)
    return OpenApiDiffReport(changes=tuple(out))


def _document(value: object, label: str) -> Mapping:
    if not isinstance(value, Mapping):
        raise TypeError(f"{label} OpenAPI document must be a mapping, not {type(value).__name__}")
    return value


def _paths(document: Mapping, label: str) -> Mapping:
    paths = document.get("paths", {})
    if not isinstance(paths, Mapping):
        raise TypeError(f"{label} 'paths' must be a mapping, not {type(paths).__name__}")
    return paths


def _mapping(value: object) -> Mapping:
    return value if isinstance(value, Mapping) else {}


def _resolve(document: Mapping, node: object) -> object:
    """Follow local ``$ref`` pointers; return ``None`` when one cannot be resolved."""
    for _ in range(_MAX_DEPTH):
        if not isinstance(node, Mapping) or not isinstance(node.get("$ref"), str):
            return node
        ref = node["$ref"]
        if not ref.startswith("#/"):
            return None
        target: object = document
        for part in ref[2:].split("/"):
            part = part.replace("~1", "/").replace("~0", "~")
            if not isinstance(target, Mapping) or part not in target:
                return None
            target = target[part]
        node = target
    return None


def _operations(item: object) -> dict:
    item = _mapping(item)
    return {method: item[method] for method in HTTP_METHODS if isinstance(item.get(method), Mapping)}


def _parameters(document: Mapping, path_item: Mapping, operation: Mapping) -> dict:
    """Map ``in:name`` to whether the parameter is required; the operation overrides the path."""
    merged: dict = {}
    for source in (path_item, operation):
        raw_list = source.get("parameters")
        if not isinstance(raw_list, list):
            continue
        for raw in raw_list:
            param = _resolve(document, raw)
            if not isinstance(param, Mapping) or "name" not in param or "in" not in param:
                continue
            key = f"{param['in']}:{param['name']}"
            merged[key] = bool(param.get("required")) or param["in"] == "path"
    return merged


def _required(schema: Mapping) -> set:
    required = schema.get("required")
    if not isinstance(required, list):
        return set()
    return {name for name in required if isinstance(name, str)}


def _enum_key(value: object) -> str:
    return json.dumps(value, sort_keys=True, default=str)


def _label(field: str) -> str:
    return field or "(body)"


def _add(out: list, where: tuple, kind: str, subject: str = "", detail: str = "") -> None:
    out.append(OpenApiChange(where[0], where[1], kind, subject, detail))


def _diff_path(old_doc, old_item, new_doc, new_item, api_path, out) -> None:
    old_item = _resolve(old_doc, old_item)
    new_item = _resolve(new_doc, new_item)
    old_ops = _operations(old_item)
    new_ops = _operations(new_item)
    for method in sorted(set(old_ops) | set(new_ops), key=_METHOD_ORDER.__getitem__):
        where = (api_path, method)
        if method not in new_ops:
            _add(out, where, "operation_removed")
        elif method not in old_ops:
            _add(out, where, "operation_added")
        else:
            _diff_operation(
                old_doc, _mapping(old_item), old_ops[method],
                new_doc, _mapping(new_item), new_ops[method],
                where, out,
            )


def _diff_operation(old_doc, old_item, old_op, new_doc, new_item, new_op, where, out) -> None:
    old_params = _parameters(old_doc, old_item, old_op)
    new_params = _parameters(new_doc, new_item, new_op)
    for key in sorted(set(old_params) | set(new_params)):
        if key not in new_params:
            _add(out, where, "parameter_removed", key)
        elif key not in old_params:
            if new_params[key]:
                _add(out, where, "parameter_required_added", key, "new required parameter")
            else:
                _add(out, where, "parameter_added", key)
        elif new_params[key] and not old_params[key]:
            _add(out, where, "parameter_required_added", key, "parameter became required")

    _diff_request_body(old_doc, old_op, new_doc, new_op, where, out)
    _diff_responses(old_doc, old_op, new_doc, new_op, where, out)


def _diff_request_body(old_doc, old_op, new_doc, new_op, where, out) -> None:
    old_body = _resolve(old_doc, old_op.get("requestBody"))
    new_body = _resolve(new_doc, new_op.get("requestBody"))
    if not isinstance(new_body, Mapping):
        return
    was_required = isinstance(old_body, Mapping) and bool(old_body.get("required"))
    if bool(new_body.get("required")) and not was_required:
        _add(out, where, "request_body_required_added", "(body)", "request body is required")
    if not isinstance(old_body, Mapping):
        return
    old_content = _mapping(old_body.get("content"))
    new_content = _mapping(new_body.get("content"))
    for media in sorted(set(old_content) & set(new_content)):
        _diff_media(old_doc, old_content[media], new_doc, new_content[media], "request", where, out)


def _diff_responses(old_doc, old_op, new_doc, new_op, where, out) -> None:
    old_responses = _mapping(old_op.get("responses"))
    new_responses = _mapping(new_op.get("responses"))
    for status in sorted(set(old_responses) | set(new_responses), key=str):
        if status not in new_responses:
            _add(out, where, "response_status_removed", str(status))
        elif status not in old_responses:
            _add(out, where, "response_status_added", str(status))
        else:
            old_response = _mapping(_resolve(old_doc, old_responses[status]))
            new_response = _mapping(_resolve(new_doc, new_responses[status]))
            old_content = _mapping(old_response.get("content"))
            new_content = _mapping(new_response.get("content"))
            for media in sorted(set(old_content) & set(new_content)):
                _diff_media(old_doc, old_content[media], new_doc, new_content[media], "response", where, out)


def _diff_media(old_doc, old_media, new_doc, new_media, side, where, out) -> None:
    if isinstance(old_media, Mapping) and isinstance(new_media, Mapping):
        if "schema" in old_media and "schema" in new_media:
            _diff_schema(old_doc, old_media["schema"], new_doc, new_media["schema"], side, where, "", out)


def _diff_schema(old_doc, old, new_doc, new, side, where, field, out, depth=0) -> None:
    """Diff two schemas; ``side`` is ``"request"`` or ``"response"`` and ``field`` the dotted path."""
    old = _resolve(old_doc, old)
    new = _resolve(new_doc, new)
    if not isinstance(old, Mapping) or not isinstance(new, Mapping) or depth > _MAX_DEPTH:
        return

    _diff_enum(old, new, where, field, out)

    old_props = _mapping(old.get("properties"))
    new_props = _mapping(new.get("properties"))
    old_required = _required(old)
    new_required = _required(new)
    for name in sorted(set(old_props) | set(new_props)):
        child = f"{field}.{name}" if field else name
        if name not in old_props:
            if side == "response":
                _add(out, where, "response_property_added", child)
            elif name in new_required:
                _add(out, where, "request_field_required_added", child, "new required field")
            else:
                _add(out, where, "request_field_added", child)
        elif name not in new_props:
            if side == "response":
                _add(out, where, "response_property_removed", child)
            else:
                _add(out, where, "request_field_removed", child)
        else:
            if side == "request" and name in new_required and name not in old_required:
                _add(out, where, "request_field_required_added", child, "existing field became required")
            _diff_schema(old_doc, old_props[name], new_doc, new_props[name], side, where, child, out, depth + 1)

    if isinstance(old.get("items"), Mapping) and isinstance(new.get("items"), Mapping):
        _diff_schema(old_doc, old["items"], new_doc, new["items"], side, where, f"{field}[]", out, depth + 1)

    old_extra = old.get("additionalProperties")
    new_extra = new.get("additionalProperties")
    if isinstance(old_extra, Mapping) and isinstance(new_extra, Mapping):
        child = f"{field}.*" if field else "*"
        _diff_schema(old_doc, old_extra, new_doc, new_extra, side, where, child, out, depth + 1)


def _diff_enum(old: Mapping, new: Mapping, where, field, out) -> None:
    if not isinstance(new.get("enum"), list):
        return
    if not isinstance(old.get("enum"), list):
        _add(out, where, "enum_narrowed", _label(field), "enum introduced")
        return
    new_values = {_enum_key(value) for value in new["enum"]}
    removed = sorted({_enum_key(value) for value in old["enum"]} - new_values)
    if removed:
        _add(out, where, "enum_narrowed", _label(field), "removed " + ", ".join(removed))


def _sort_key(change: OpenApiChange) -> tuple:
    method_rank = _METHOD_ORDER[change.method] if change.method else -1
    return (change.path, method_rank, _KIND_ORDER[change.kind], change.subject, change.detail)
