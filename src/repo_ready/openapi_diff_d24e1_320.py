"""Compare two OpenAPI 3.x documents and classify each change as breaking or not.

Pure standard library.  :func:`diff_openapi` walks a subset of the
specification -- paths, HTTP methods, parameters, JSON request bodies and
response status codes with their schemas -- and returns an
:class:`OpenApiDiff` holding sorted :class:`Change` records plus a
``has_breaking_changes`` gate verdict.

Breaking changes are those that can fail an existing client:

* a removed path, operation or response status code;
* a new required parameter, or an optional parameter that became required;
* a request body that became required;
* a new required request field, or an optional request field that became
  required;
* a removed response property;
* a narrowed ``enum`` or a changed ``type`` anywhere in a schema.

Additive optional parameters and request fields, new paths, operations,
status codes and response properties, removed request fields and widened
enums are non-breaking.

Schemas are compared recursively through ``properties`` and ``items``, and
local ``$ref`` pointers such as ``#/components/schemas/User`` are resolved
(recursive schemas are visited once per pair of references).

Field locations read like ``requestBody[application/json].address.zip`` or
``responses[200][application/json].items[].id``.  Changes are sorted by
path, method in :data:`HTTP_METHODS` order, location, then kind, so the
result depends only on the documents' contents.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

__all__ = [
    "BREAKING_KINDS",
    "HTTP_METHODS",
    "NON_BREAKING_KINDS",
    "Change",
    "OpenApiDiff",
    "diff_openapi",
]

#: Keys of an OpenAPI path item that declare operations.
HTTP_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")
_METHOD_ORDER = {method: index for index, method in enumerate(HTTP_METHODS)}

BREAKING_KINDS = frozenset(
    {
        "path_removed",
        "operation_removed",
        "required_parameter_added",
        "parameter_became_required",
        "request_body_became_required",
        "required_field_added",
        "field_became_required",
        "response_removed",
        "response_field_removed",
        "enum_narrowed",
        "type_changed",
    }
)

NON_BREAKING_KINDS = frozenset(
    {
        "path_added",
        "operation_added",
        "optional_parameter_added",
        "optional_field_added",
        "request_field_removed",
        "response_added",
        "response_field_added",
        "enum_widened",
    }
)


@dataclass(frozen=True)
class Change:
    """One difference between the base and candidate documents.

    ``method`` is the lower-case HTTP method, ``None`` for path-level changes.
    ``location`` names the parameter, body field or response affected, and
    is empty for path and operation changes.
    """

    path: str
    method: str | None
    location: str
    kind: str
    detail: str

    @property
    def breaking(self) -> bool:
        return self.kind in BREAKING_KINDS

    def to_dict(self) -> dict[str, Any]:
        return {
            "path": self.path,
            "method": self.method,
            "location": self.location,
            "kind": self.kind,
            "breaking": self.breaking,
            "detail": self.detail,
        }


@dataclass(frozen=True)
class OpenApiDiff:
    """All changes between two documents, in deterministic order."""

    changes: tuple[Change, ...]

    @property
    def breaking_changes(self) -> tuple[Change, ...]:
        return tuple(change for change in self.changes if change.breaking)

    @property
    def has_breaking_changes(self) -> bool:
        return any(change.breaking for change in self.changes)


Emit = Callable[[str, str, str], None]


def diff_openapi(base: Mapping[str, Any], candidate: Mapping[str, Any]) -> OpenApiDiff:
    """Compare ``base`` with ``candidate`` and return every detected change."""
    changes: list[Change] = []
    base_paths = _mapping(base.get("paths"))
    candidate_paths = _mapping(candidate.get("paths"))

    for path in sorted(base_paths.keys() | candidate_paths.keys()):
        if path not in candidate_paths:
            changes.append(Change(path, None, "", "path_removed", f"path {path} was removed"))
        elif path not in base_paths:
            changes.append(Change(path, None, "", "path_added", f"path {path} was added"))
        else:
            _diff_path_item(
                base,
                candidate,
                path,
                _mapping(_deref(base, base_paths[path])),
                _mapping(_deref(candidate, candidate_paths[path])),
                changes,
            )

    changes.sort(key=_sort_key)
    return OpenApiDiff(tuple(changes))


def _sort_key(change: Change) -> tuple[str, int, str, str, str]:
    method_order = -1 if change.method is None else _METHOD_ORDER[change.method]
    return (change.path, method_order, change.location, change.kind, change.detail)


def _diff_path_item(
    base: Mapping[str, Any],
    candidate: Mapping[str, Any],
    path: str,
    base_item: Mapping[str, Any],
    candidate_item: Mapping[str, Any],
    changes: list[Change],
) -> None:
    for method in HTTP_METHODS:
        in_base = method in base_item
        in_candidate = method in candidate_item
        if in_base and not in_candidate:
            changes.append(
                Change(path, method, "", "operation_removed", f"{method.upper()} {path} was removed")
            )
        elif in_candidate and not in_base:
            changes.append(
                Change(path, method, "", "operation_added", f"{method.upper()} {path} was added")
            )
        elif in_base:
            emit = _emitter(changes, path, method)
            base_op = _mapping(base_item[method])
            candidate_op = _mapping(candidate_item[method])
            _diff_parameters(
                _parameters(base, base_item, base_op),
                _parameters(candidate, candidate_item, candidate_op),
                emit,
            )
            _diff_request_body(base, candidate, base_op, candidate_op, emit)
            _diff_responses(base, candidate, base_op, candidate_op, emit)


def _emitter(changes: list[Change], path: str, method: str) -> Emit:
    def emit(location: str, kind: str, detail: str) -> None:
        changes.append(Change(path, method, location, kind, detail))

    return emit


def _parameters(
    doc: Mapping[str, Any], path_item: Mapping[str, Any], operation: Mapping[str, Any]
) -> dict[tuple[str, str], bool]:
    """Map ``(in, name)`` to whether the parameter is required.

    Operation-level parameters override path-level ones with the same key.
    """
    result: dict[tuple[str, str], bool] = {}
    for raw in [*_list(path_item.get("parameters")), *_list(operation.get("parameters"))]:
        parameter = _mapping(_deref(doc, raw))
        name, location = parameter.get("name"), parameter.get("in")
        if isinstance(name, str) and isinstance(location, str):
            result[(location, name)] = location == "path" or parameter.get("required") is True
    return result


def _diff_parameters(
    base: dict[tuple[str, str], bool], candidate: dict[tuple[str, str], bool], emit: Emit
) -> None:
    for key, required in candidate.items():
        location = f"parameter[{key[0]}:{key[1]}]"
        if key not in base:
            if required:
                emit(location, "required_parameter_added", f"new required {key[0]} parameter {key[1]}")
            else:
                emit(location, "optional_parameter_added", f"new optional {key[0]} parameter {key[1]}")
        elif required and not base[key]:
            emit(location, "parameter_became_required", f"{key[0]} parameter {key[1]} is now required")


def _diff_request_body(
    base: Mapping[str, Any],
    candidate: Mapping[str, Any],
    base_op: Mapping[str, Any],
    candidate_op: Mapping[str, Any],
    emit: Emit,
) -> None:
    base_body = _mapping(_deref(base, base_op.get("requestBody")))
    candidate_body = _mapping(_deref(candidate, candidate_op.get("requestBody")))
    if candidate_body.get("required") is True and base_body.get("required") is not True:
        emit("requestBody", "request_body_became_required", "request body is now required")

    base_content = _mapping(base_body.get("content"))
    candidate_content = _mapping(candidate_body.get("content"))
    for media_type in sorted(base_content.keys() & candidate_content.keys()):
        _diff_schema(
            base,
            candidate,
            _mapping(base_content[media_type]).get("schema"),
            _mapping(candidate_content[media_type]).get("schema"),
            f"requestBody[{media_type}]",
            "request",
            emit,
            frozenset(),
        )


def _diff_responses(
    base: Mapping[str, Any],
    candidate: Mapping[str, Any],
    base_op: Mapping[str, Any],
    candidate_op: Mapping[str, Any],
    emit: Emit,
) -> None:
    base_responses = _mapping(base_op.get("responses"))
    candidate_responses = _mapping(candidate_op.get("responses"))
    for status in sorted(base_responses.keys() | candidate_responses.keys(), key=str):
        location = f"responses[{status}]"
        if status not in candidate_responses:
            emit(location, "response_removed", f"response {status} was removed")
            continue
        if status not in base_responses:
            emit(location, "response_added", f"response {status} was added")
            continue
        base_content = _mapping(_mapping(_deref(base, base_responses[status])).get("content"))
        candidate_content = _mapping(
            _mapping(_deref(candidate, candidate_responses[status])).get("content")
        )
        for media_type in sorted(base_content.keys() & candidate_content.keys()):
            _diff_schema(
                base,
                candidate,
                _mapping(base_content[media_type]).get("schema"),
                _mapping(candidate_content[media_type]).get("schema"),
                f"{location}[{media_type}]",
                "response",
                emit,
                frozenset(),
            )


def _diff_schema(
    base: Mapping[str, Any],
    candidate: Mapping[str, Any],
    base_schema: Any,
    candidate_schema: Any,
    location: str,
    direction: str,
    emit: Emit,
    visiting: frozenset[tuple[Any, Any]],
) -> None:
    """Compare two schemas; ``direction`` is ``"request"`` or ``"response"``."""
    refs = (_ref(base_schema), _ref(candidate_schema))
    if refs != (None, None):
        if refs in visiting:
            return
        visiting = visiting | {refs}
    old = _mapping(_deref(base, base_schema))
    new = _mapping(_deref(candidate, candidate_schema))

    if "type" in old and "type" in new and old["type"] != new["type"]:
        emit(location, "type_changed", f"type changed from {old['type']!r} to {new['type']!r}")

    if isinstance(old.get("enum"), list) and isinstance(new.get("enum"), list):
        removed = [value for value in old["enum"] if value not in new["enum"]]
        added = [value for value in new["enum"] if value not in old["enum"]]
        if removed:
            emit(location, "enum_narrowed", f"enum values removed: {_values(removed)}")
        if added:
            emit(location, "enum_widened", f"enum values added: {_values(added)}")

    old_props = _mapping(old.get("properties"))
    new_props = _mapping(new.get("properties"))
    old_required = set(_list(old.get("required")))
    new_required = set(_list(new.get("required")))
    for name in sorted(old_props.keys() | new_props.keys()):
        field = f"{location}.{name}"
        if name not in new_props:
            kind = "request_field_removed" if direction == "request" else "response_field_removed"
            emit(field, kind, f"{direction} field {name} was removed")
        elif name not in old_props:
            if direction == "response":
                emit(field, "response_field_added", f"response field {name} was added")
            elif name in new_required:
                emit(field, "required_field_added", f"new required request field {name}")
            else:
                emit(field, "optional_field_added", f"new optional request field {name}")
        else:
            if direction == "request" and name in new_required and name not in old_required:
                emit(field, "field_became_required", f"request field {name} is now required")
            _diff_schema(
                base,
                candidate,
                old_props[name],
                new_props[name],
                field,
                direction,
                emit,
                visiting,
            )

    if "items" in old and "items" in new:
        _diff_schema(
            base, candidate, old["items"], new["items"], f"{location}.items[]", direction, emit, visiting
        )


def _values(values: list[Any]) -> str:
    return ", ".join(sorted(repr(value) for value in values))


def _ref(node: Any) -> Any:
    return node.get("$ref") if isinstance(node, Mapping) else None


def _deref(doc: Mapping[str, Any], node: Any) -> Any:
    """Follow local ``$ref`` pointers until a concrete node (or ``None``)."""
    seen: set[str] = set()
    while isinstance(node, Mapping) and isinstance(node.get("$ref"), str):
        ref = node["$ref"]
        if ref in seen or not ref.startswith("#/"):
            return None
        seen.add(ref)
        node = doc
        for part in ref[2:].split("/"):
            part = part.replace("~1", "/").replace("~0", "~")
            node = node.get(part) if isinstance(node, Mapping) else None
    return node


def _mapping(value: Any) -> Mapping[str, Any]:
    return value if isinstance(value, Mapping) else {}


def _list(value: Any) -> list[Any]:
    return value if isinstance(value, list) else []
