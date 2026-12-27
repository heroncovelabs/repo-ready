"""Compare two OpenAPI 3.x documents and classify their differences.

Pure standard library.  :func:`diff_openapi` compares a ``base`` document
with a ``candidate`` across paths, HTTP methods, parameters, request body
schemas and response status codes and schemas, and returns an
:class:`OpenApiDiff` holding one :class:`ApiChange` per difference plus a
``has_breaking_changes`` gate verdict.

A change is *breaking* when a client written against ``base`` can fail
against ``candidate``:

* a path, an operation, a response status code or a media type is removed;
* a required parameter, request body or request property is added, or an
  optional one becomes required;
* a request property is removed or any schema ``type`` changes;
* a request enum is narrowed (values removed, or an enum introduced) or a
  response enum is widened (values added, or an enum dropped);
* a response property is removed.

Everything else that is detected, such as new paths, operations, status
codes and optional fields, is *non-breaking*.  Schemas are compared
recursively through ``properties`` and array ``items``; local ``$ref``
pointers are resolved.  Changes are sorted by path, method, location and
kind, so the result depends only on the documents' contents.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping
from dataclasses import dataclass

__all__ = [
    "BREAKING",
    "HTTP_METHODS",
    "NON_BREAKING",
    "ApiChange",
    "OpenApiDiff",
    "diff_openapi",
]

BREAKING = "breaking"
NON_BREAKING = "non_breaking"

#: Keys of an OpenAPI path item that declare operations, in report order.
HTTP_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")
_METHOD_ORDER = {method: index for index, method in enumerate(HTTP_METHODS)}


@dataclass(frozen=True)
class ApiChange:
    """One difference between two OpenAPI documents.

    ``method`` is the lower-case HTTP method, or ``None`` for path-level
    changes.  ``location`` names the changed element inside the operation,
    e.g. ``parameter.query.limit``, ``request.application/json.user.name``
    or ``response.200.application/json.items[].id``; it is empty for path
    and operation changes.
    """

    path: str
    method: str | None
    location: str
    kind: str
    severity: str
    message: str

    @property
    def breaking(self) -> bool:
        return self.severity == BREAKING


@dataclass(frozen=True)
class OpenApiDiff:
    """Sorted changes between two documents and the gate verdict."""

    changes: tuple[ApiChange, ...]
    has_breaking_changes: bool

    @property
    def breaking_changes(self) -> tuple[ApiChange, ...]:
        return tuple(change for change in self.changes if change.breaking)


_Emit = Callable[[str, str, str, str], None]


def _mapping(node: object, label: str) -> Mapping:
    if node is None:
        return {}
    if not isinstance(node, Mapping):
        raise ValueError(f"{label} must be an object")
    return node


def _resolve(document: Mapping, node: object) -> object:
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
    return node


def _ref(node: object) -> str | None:
    ref = node.get("$ref") if isinstance(node, Mapping) else None
    return ref if isinstance(ref, str) else None


def _canonical(value: object) -> str:
    return json.dumps(value, sort_keys=True)


class _Comparer:
    def __init__(self, base: Mapping, candidate: Mapping) -> None:
        self.base = base
        self.candidate = candidate
        self.changes: list[ApiChange] = []
        self.active_refs: set[tuple[str | None, str | None]] = set()

    def emit_for(self, path: str, method: str | None) -> _Emit:
        def emit(location: str, kind: str, severity: str, message: str) -> None:
            self.changes.append(ApiChange(path, method, location, kind, severity, message))

        return emit

    # -- paths and operations -------------------------------------------------

    def compare(self) -> None:
        old_paths = _mapping(self.base.get("paths"), "base paths")
        new_paths = _mapping(self.candidate.get("paths"), "candidate paths")
        for path in sorted(set(old_paths) | set(new_paths)):
            emit = self.emit_for(path, None)
            if path not in new_paths:
                emit("", "path_removed", BREAKING, f"path {path} was removed")
            elif path not in old_paths:
                emit("", "path_added", NON_BREAKING, f"path {path} was added")
            else:
                self.compare_path(
                    path,
                    _mapping(old_paths[path], f"base path {path}"),
                    _mapping(new_paths[path], f"candidate path {path}"),
                )

    def compare_path(self, path: str, old_item: Mapping, new_item: Mapping) -> None:
        for method in HTTP_METHODS:
            old_op, new_op = old_item.get(method), new_item.get(method)
            if old_op is None and new_op is None:
                continue
            emit = self.emit_for(path, method)
            route = f"{method.upper()} {path}"
            if new_op is None:
                emit("", "operation_removed", BREAKING, f"operation {route} was removed")
            elif old_op is None:
                emit("", "operation_added", NON_BREAKING, f"operation {route} was added")
            else:
                old_op = _mapping(old_op, f"base {route}")
                new_op = _mapping(new_op, f"candidate {route}")
                self.compare_parameters(
                    emit,
                    self.parameters(self.base, old_item, old_op),
                    self.parameters(self.candidate, new_item, new_op),
                )
                self.compare_request_body(emit, old_op, new_op)
                self.compare_responses(emit, old_op, new_op)

    # -- parameters -------------------------------------------------------------

    @staticmethod
    def parameters(
        document: Mapping, item: Mapping, operation: Mapping
    ) -> dict[tuple[str, str], Mapping]:
        """Map ``(in, name)`` to each effective parameter of ``operation``."""
        result: dict[tuple[str, str], Mapping] = {}
        for declared in (item.get("parameters") or [], operation.get("parameters") or []):
            for entry in declared:
                parameter = _resolve(document, entry)
                if not isinstance(parameter, Mapping):
                    raise ValueError(f"parameter must be an object, got {parameter!r}")
                result[(str(parameter.get("in")), str(parameter.get("name")))] = parameter
        return result

    @staticmethod
    def is_required(parameter: Mapping) -> bool:
        return parameter.get("in") == "path" or parameter.get("required") is True

    def compare_parameters(
        self,
        emit: _Emit,
        old_params: dict[tuple[str, str], Mapping],
        new_params: dict[tuple[str, str], Mapping],
    ) -> None:
        for key in sorted(set(old_params) | set(new_params)):
            location = f"parameter.{key[0]}.{key[1]}"
            label = f"{key[0]} parameter {key[1]!r}"
            old, new = old_params.get(key), new_params.get(key)
            if new is None:
                emit(location, "parameter_removed", NON_BREAKING, f"{label} was removed")
            elif old is None:
                if self.is_required(new):
                    emit(location, "required_parameter_added", BREAKING,
                         f"required {label} was added")
                else:
                    emit(location, "optional_parameter_added", NON_BREAKING,
                         f"optional {label} was added")
            else:
                if self.is_required(new) and not self.is_required(old):
                    emit(location, "parameter_became_required", BREAKING,
                         f"{label} became required")
                self.compare_schema(emit, location, old.get("schema"), new.get("schema"),
                                    "request")

    # -- request bodies and responses -----------------------------------------

    def compare_request_body(self, emit: _Emit, old_op: Mapping, new_op: Mapping) -> None:
        old_body = _mapping(_resolve(self.base, old_op.get("requestBody")), "base requestBody")
        new_body = _mapping(
            _resolve(self.candidate, new_op.get("requestBody")), "candidate requestBody"
        )
        if new_body.get("required") is True and old_body.get("required") is not True:
            emit("request", "request_body_became_required", BREAKING,
                 "request body became required")
        self.compare_content(emit, "request", old_body, new_body, "request")

    def compare_responses(self, emit: _Emit, old_op: Mapping, new_op: Mapping) -> None:
        old_responses = {
            str(code): body for code, body in _mapping(old_op.get("responses"), "responses").items()
        }
        new_responses = {
            str(code): body for code, body in _mapping(new_op.get("responses"), "responses").items()
        }
        for code in sorted(set(old_responses) | set(new_responses)):
            location = f"response.{code}"
            if code not in new_responses:
                emit(location, "response_status_removed", BREAKING,
                     f"response status {code} was removed")
            elif code not in old_responses:
                emit(location, "response_status_added", NON_BREAKING,
                     f"response status {code} was added")
            else:
                self.compare_content(
                    emit,
                    location,
                    _mapping(_resolve(self.base, old_responses[code]), location),
                    _mapping(_resolve(self.candidate, new_responses[code]), location),
                    "response",
                )

    def compare_content(
        self, emit: _Emit, location: str, old_body: Mapping, new_body: Mapping, direction: str
    ) -> None:
        old_content = _mapping(old_body.get("content"), f"{location} content")
        new_content = _mapping(new_body.get("content"), f"{location} content")
        for media_type in sorted(set(old_content) | set(new_content)):
            media_location = f"{location}.{media_type}"
            if media_type not in new_content:
                emit(media_location, f"{direction}_media_type_removed", BREAKING,
                     f"{direction} media type {media_type} was removed")
            elif media_type not in old_content:
                emit(media_location, f"{direction}_media_type_added", NON_BREAKING,
                     f"{direction} media type {media_type} was added")
            else:
                self.compare_schema(
                    emit,
                    media_location,
                    _mapping(old_content[media_type], media_location).get("schema"),
                    _mapping(new_content[media_type], media_location).get("schema"),
                    direction,
                )

    # -- schemas ----------------------------------------------------------------

    def compare_schema(
        self, emit: _Emit, location: str, old: object, new: object, direction: str
    ) -> None:
        """Compare two schemas; ``direction`` is ``request`` or ``response``."""
        refs = (_ref(old), _ref(new))
        if refs in self.active_refs:
            return  # A recursive schema already being compared further up.
        if refs != (None, None):
            self.active_refs.add(refs)
        try:
            self.compare_resolved_schema(
                emit,
                location,
                _mapping(_resolve(self.base, old), location),
                _mapping(_resolve(self.candidate, new), location),
                direction,
            )
        finally:
            self.active_refs.discard(refs)

    def compare_resolved_schema(
        self, emit: _Emit, location: str, old: Mapping, new: Mapping, direction: str
    ) -> None:
        if "type" in old and "type" in new and old["type"] != new["type"]:
            emit(location, "type_changed", BREAKING,
                 f"{location} type changed from {old['type']!r} to {new['type']!r}")

        self.compare_enum(emit, location, old.get("enum"), new.get("enum"), direction)

        old_props = _mapping(old.get("properties"), f"{location} properties")
        new_props = _mapping(new.get("properties"), f"{location} properties")
        old_required = set(old.get("required") or [])
        new_required = set(new.get("required") or [])
        for name in sorted(set(old_props) | set(new_props)):
            field = f"{location}.{name}"
            if name not in new_props:
                emit(field, f"{direction}_property_removed", BREAKING,
                     f"{direction} property {field} was removed")
            elif name not in old_props:
                if direction == "request" and name in new_required:
                    emit(field, "required_request_property_added", BREAKING,
                         f"required request property {field} was added")
                else:
                    emit(field, f"optional_{direction}_property_added", NON_BREAKING,
                         f"{direction} property {field} was added")
            else:
                if direction == "request" and name in new_required - old_required:
                    emit(field, "request_property_became_required", BREAKING,
                         f"request property {field} became required")
                self.compare_schema(emit, field, old_props[name], new_props[name], direction)

        if "items" in old and "items" in new:
            self.compare_schema(emit, f"{location}[]", old["items"], new["items"], direction)

    @staticmethod
    def compare_enum(
        emit: _Emit, location: str, old: object, new: object, direction: str
    ) -> None:
        if old is None and new is None:
            return
        old_values = None if old is None else {_canonical(value) for value in old}
        new_values = None if new is None else {_canonical(value) for value in new}
        if new_values is not None and (old_values is None or old_values - new_values):
            removed = "unrestricted" if old_values is None else sorted(old_values - new_values)
            severity = BREAKING if direction == "request" else NON_BREAKING
            emit(location, "enum_narrowed", severity,
                 f"{direction} enum at {location} narrowed, removed: {removed}")
        if old_values is not None and (new_values is None or new_values - old_values):
            added = "unrestricted" if new_values is None else sorted(new_values - old_values)
            severity = BREAKING if direction == "response" else NON_BREAKING
            emit(location, "enum_widened", severity,
                 f"{direction} enum at {location} widened, added: {added}")


def _sort_key(change: ApiChange) -> tuple:
    return (
        change.path,
        -1 if change.method is None else _METHOD_ORDER[change.method],
        change.location,
        change.kind,
        change.message,
    )


def diff_openapi(base: Mapping, candidate: Mapping) -> OpenApiDiff:
    """Return the classified changes from OpenAPI document ``base`` to ``candidate``.

    Raises:
        TypeError: When a document is not a mapping.
        ValueError: When a compared section is malformed or a ``$ref`` is not
            local, is circular or cannot be resolved.
    """
    for label, document in (("base", base), ("candidate", candidate)):
        if not isinstance(document, Mapping):
            raise TypeError(f"{label} must be a mapping, got {type(document).__name__}")
    comparer = _Comparer(base, candidate)
    comparer.compare()
    changes = tuple(sorted(comparer.changes, key=_sort_key))
    return OpenApiDiff(changes, any(change.breaking for change in changes))
