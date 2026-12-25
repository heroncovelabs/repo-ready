"""Compare two OpenAPI 3.x documents and classify each change as breaking or not.

Pure standard library.  :func:`compare_openapi` walks a subset of the spec:

* ``paths`` and their HTTP methods,
* operation parameters (path-level and operation-level, keyed by ``in`` and
  ``name``), including enum and type changes of their schemas,
* ``requestBody`` content schemas, recursing through ``properties`` and
  ``items``,
* ``responses`` status codes and their content schemas, recursing the same way.

Classification follows the client's point of view.  Requests are what clients
send, so a newly required field or parameter, a removed enum value or a removed
media type breaks them, while a new optional field does not.  Responses are
what clients read, so a removed status code, a removed property, a property
that is no longer required or a new enum value breaks them, while a new
property does not.  A changed ``type`` is breaking in either direction.

Local ``$ref`` pointers (``#/components/...``) are resolved; recursive schemas
are compared once per pair of schema objects.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping
from dataclasses import dataclass

__all__ = ["HTTP_METHODS", "Change", "DiffReport", "compare_openapi"]

#: Keys of an OpenAPI path item that declare operations.
HTTP_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")


@dataclass(frozen=True, order=True)
class Change:
    """One difference between the base and candidate documents.

    ``method`` is the lower-case HTTP method, or ``""`` for path-level changes.
    ``location`` names the changed element inside the operation, for example
    ``parameters.query.limit`` or ``responses.200.application/json.user.id``,
    and is ``""`` for path and operation changes.  Field order is the sort
    order: path, method, location, kind.
    """

    path: str
    method: str
    location: str
    kind: str
    breaking: bool
    message: str


@dataclass(frozen=True)
class DiffReport:
    """All changes from base to candidate, sorted deterministically."""

    changes: tuple[Change, ...]

    @property
    def has_breaking_changes(self) -> bool:
        return any(change.breaking for change in self.changes)

    @property
    def breaking(self) -> tuple[Change, ...]:
        return tuple(change for change in self.changes if change.breaking)

    @property
    def non_breaking(self) -> tuple[Change, ...]:
        return tuple(change for change in self.changes if not change.breaking)


Emit = Callable[[str, str, bool, str], None]


def _mapping(node: object) -> Mapping:
    return node if isinstance(node, Mapping) else {}


def _resolve(document: Mapping, node: object) -> Mapping:
    """Follow local ``$ref`` pointers from ``node`` to the object they name."""
    seen: set[str] = set()
    while isinstance(node, Mapping) and "$ref" in node:
        ref = node["$ref"]
        if not isinstance(ref, str) or not ref.startswith("#/"):
            raise ValueError(f"only local $ref pointers are supported, got {ref!r}")
        if ref in seen:
            raise ValueError(f"circular $ref {ref!r}")
        seen.add(ref)
        node = document
        for token in ref[2:].split("/"):
            token = token.replace("~1", "/").replace("~0", "~")
            if not isinstance(node, Mapping) or token not in node:
                raise ValueError(f"unresolved $ref {ref!r}")
            node = node[token]
    return _mapping(node)


def _parameters(document: Mapping, item: Mapping, operation: Mapping) -> dict[tuple[str, str], Mapping]:
    """Map ``(in, name)`` to the effective parameters of ``operation``."""
    result: dict[tuple[str, str], Mapping] = {}
    for declared in (item.get("parameters"), operation.get("parameters")):
        for entry in declared if isinstance(declared, list) else []:
            parameter = _resolve(document, entry)
            result[(str(parameter.get("in")), str(parameter.get("name")))] = parameter
    return result


def _is_required(parameter: Mapping) -> bool:
    return parameter.get("in") == "path" or parameter.get("required") is True


def _required_fields(schema: Mapping) -> set[str]:
    required = schema.get("required")
    return set(required) if isinstance(required, list) else set()


def _enum_values(schema: Mapping) -> dict[str, object] | None:
    enum = schema.get("enum")
    if not isinstance(enum, list):
        return None
    return {json.dumps(value, sort_keys=True): value for value in enum}


class _Differ:
    def __init__(self, base: Mapping, candidate: Mapping) -> None:
        self.base = base
        self.candidate = candidate
        self.changes: list[Change] = []

    def emitter(self, path: str, method: str) -> Emit:
        def emit(location: str, kind: str, breaking: bool, message: str) -> None:
            self.changes.append(Change(path, method, location, kind, breaking, message))

        return emit

    def run(self) -> DiffReport:
        old_paths = _mapping(self.base.get("paths"))
        new_paths = _mapping(self.candidate.get("paths"))
        for path in sorted(old_paths.keys() | new_paths.keys()):
            emit = self.emitter(path, "")
            if path not in new_paths:
                emit("", "endpoint_removed", True, f"path {path} was removed")
            elif path not in old_paths:
                emit("", "endpoint_added", False, f"path {path} was added")
            else:
                self.diff_path(path, _mapping(old_paths[path]), _mapping(new_paths[path]))
        return DiffReport(tuple(sorted(self.changes)))

    def diff_path(self, path: str, old_item: Mapping, new_item: Mapping) -> None:
        for method in HTTP_METHODS:
            emit = self.emitter(path, method)
            route = f"{method.upper()} {path}"
            if method in old_item and method not in new_item:
                emit("", "operation_removed", True, f"operation {route} was removed")
            elif method in new_item and method not in old_item:
                emit("", "operation_added", False, f"operation {route} was added")
            elif method in old_item:
                old_op, new_op = _mapping(old_item[method]), _mapping(new_item[method])
                self.diff_parameters(emit, old_item, old_op, new_item, new_op)
                self.diff_request_body(emit, old_op.get("requestBody"), new_op.get("requestBody"))
                self.diff_responses(emit, _mapping(old_op.get("responses")), _mapping(new_op.get("responses")))

    def diff_parameters(
        self, emit: Emit, old_item: Mapping, old_op: Mapping, new_item: Mapping, new_op: Mapping
    ) -> None:
        old_params = _parameters(self.base, old_item, old_op)
        new_params = _parameters(self.candidate, new_item, new_op)
        for key in sorted(old_params.keys() | new_params.keys()):
            location = f"parameters.{key[0]}.{key[1]}"
            label = f"{key[0]} parameter {key[1]!r}"
            old, new = old_params.get(key), new_params.get(key)
            if new is None:
                emit(location, "parameter_removed", False, f"{label} was removed")
            elif old is None:
                if _is_required(new):
                    emit(location, "required_parameter_added", True, f"required {label} was added")
                else:
                    emit(location, "optional_parameter_added", False, f"optional {label} was added")
            else:
                if _is_required(new) and not _is_required(old):
                    emit(location, "parameter_became_required", True, f"{label} became required")
                elif _is_required(old) and not _is_required(new):
                    emit(location, "parameter_became_optional", False, f"{label} became optional")
                self.diff_schema(emit, old.get("schema"), new.get("schema"), "request", location)

    def diff_request_body(self, emit: Emit, old_body: object, new_body: object) -> None:
        old = _resolve(self.base, old_body) if old_body is not None else None
        new = _resolve(self.candidate, new_body) if new_body is not None else None
        location = "requestBody"
        if old is None and new is None:
            return
        if new is None:
            emit(location, "request_body_removed", False, "request body was removed")
            return
        new_required = new.get("required") is True
        if old is None:
            if new_required:
                emit(location, "required_request_body_added", True, "required request body was added")
            else:
                emit(location, "optional_request_body_added", False, "optional request body was added")
            return
        if new_required and old.get("required") is not True:
            emit(location, "request_body_became_required", True, "request body became required")
        self.diff_content(emit, old, new, "request", location)

    def diff_responses(self, emit: Emit, old_responses: Mapping, new_responses: Mapping) -> None:
        for status in sorted({str(code) for code in old_responses} | {str(code) for code in new_responses}):
            old = old_responses.get(status, old_responses.get(_as_int(status)))
            new = new_responses.get(status, new_responses.get(_as_int(status)))
            location = f"responses.{status}"
            if new is None:
                emit(location, "response_status_removed", True, f"response status {status} was removed")
            elif old is None:
                emit(location, "response_status_added", False, f"response status {status} was added")
            else:
                self.diff_content(
                    emit, _resolve(self.base, old), _resolve(self.candidate, new), "response", location
                )

    def diff_content(self, emit: Emit, old: Mapping, new: Mapping, direction: str, location: str) -> None:
        old_content, new_content = _mapping(old.get("content")), _mapping(new.get("content"))
        for media in sorted(old_content.keys() | new_content.keys()):
            media_location = f"{location}.{media}"
            if media not in new_content:
                emit(media_location, "media_type_removed", True, f"{direction} media type {media} was removed")
            elif media not in old_content:
                emit(media_location, "media_type_added", False, f"{direction} media type {media} was added")
            else:
                self.diff_schema(
                    emit,
                    _mapping(old_content[media]).get("schema"),
                    _mapping(new_content[media]).get("schema"),
                    direction,
                    media_location,
                )

    def diff_schema(
        self,
        emit: Emit,
        old_schema: object,
        new_schema: object,
        direction: str,
        location: str,
        seen: set[tuple[int, int]] | None = None,
    ) -> None:
        old, new = _resolve(self.base, old_schema), _resolve(self.candidate, new_schema)
        seen = set() if seen is None else seen
        if (id(old), id(new)) in seen:
            return
        seen.add((id(old), id(new)))
        request = direction == "request"

        old_type, new_type = old.get("type"), new.get("type")
        if old_type is not None and new_type is not None and old_type != new_type:
            emit(location, "type_changed", True, f"{location} type changed from {old_type} to {new_type}")
            return

        self.diff_enum(emit, old, new, request, location)

        old_props, new_props = _mapping(old.get("properties")), _mapping(new.get("properties"))
        old_required, new_required = _required_fields(old), _required_fields(new)
        for name in sorted(old_props.keys() | new_props.keys()):
            field = f"{location}.{name}"
            if name not in new_props:
                emit(field, "field_removed", not request, f"{direction} field {field} was removed")
            elif name not in old_props:
                if request and name in new_required:
                    emit(field, "required_field_added", True, f"required request field {field} was added")
                else:
                    emit(field, "optional_field_added", False, f"optional {direction} field {field} was added")
            else:
                if name in new_required and name not in old_required:
                    emit(field, "field_became_required", request, f"{direction} field {field} became required")
                elif name in old_required and name not in new_required:
                    emit(field, "field_became_optional", not request, f"{direction} field {field} became optional")
                self.diff_schema(emit, old_props[name], new_props[name], direction, field, seen)

        if "items" in old and "items" in new:
            self.diff_schema(emit, old["items"], new["items"], direction, f"{location}[]", seen)

    @staticmethod
    def diff_enum(emit: Emit, old: Mapping, new: Mapping, request: bool, location: str) -> None:
        old_values, new_values = _enum_values(old), _enum_values(new)
        if new_values is None:
            return
        if old_values is None:
            emit(location, "enum_narrowed", request, f"{location} is now restricted to an enum")
            return
        removed = sorted(old_values.keys() - new_values.keys())
        added = sorted(new_values.keys() - old_values.keys())
        if removed:
            emit(location, "enum_narrowed", request, f"{location} enum values removed: {', '.join(removed)}")
        if added:
            emit(location, "enum_widened", not request, f"{location} enum values added: {', '.join(added)}")


def _as_int(status: str) -> object:
    return int(status) if status.isdigit() else status


def compare_openapi(base: Mapping, candidate: Mapping) -> DiffReport:
    """Return every change from OpenAPI document ``base`` to ``candidate``.

    Args:
        base: The current document, as parsed from JSON or YAML.
        candidate: The proposed document.

    Returns:
        A :class:`DiffReport` whose ``changes`` are sorted by path, method,
        location and kind, and whose ``has_breaking_changes`` is the gate
        verdict.

    Raises:
        TypeError: When a document is not a mapping.
        ValueError: When a ``$ref`` is not local, cannot be resolved or is
            circular.
    """
    for label, document in (("base", base), ("candidate", candidate)):
        if not isinstance(document, Mapping):
            raise TypeError(f"{label} must be a mapping, got {type(document).__name__}")
    return _Differ(base, candidate).run()
