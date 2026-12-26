"""Compare two OpenAPI 3.x documents and classify each change as breaking or not.

Pure standard library.  :func:`diff_openapi` compares a ``base`` document with
a ``candidate`` document over a practical subset of the specification:

* ``paths`` and the HTTP methods of each path item;
* operation parameters (path-level overridden by operation-level, keyed by
  ``in`` and ``name``) and whether each one is required;
* request body schemas, per media type, including nested ``properties``,
  ``items``, ``required``, ``enum`` and ``type``;
* response status codes and their schemas, per media type.

Local ``$ref`` pointers (``#/components/...``) are resolved; recursive schemas
are compared once per pair of references.  Composition keywords such as
``allOf`` and ``oneOf`` are not interpreted.

A change is breaking when a client written against ``base`` may fail against
``candidate``.  Requests must still be accepted, so removing an endpoint,
requiring a new parameter or request field, or narrowing a request enum is
breaking, while adding optional inputs is not.  Responses must still contain
what clients read, so removing a status code or a response property, making a
response property optional, or widening a response enum is breaking, while
adding response properties is not.

Change records are sorted by path, method (in :data:`HTTP_METHODS` order),
location, kind and message, so the result depends only on the documents.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass

__all__ = [
    "BREAKING",
    "HTTP_METHODS",
    "NON_BREAKING",
    "ApiChange",
    "DiffReport",
    "diff_openapi",
]

BREAKING = "breaking"
NON_BREAKING = "non_breaking"

#: Keys of an OpenAPI path item that declare operations.
HTTP_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")
_METHOD_ORDER = {method: index for index, method in enumerate(HTTP_METHODS)}

_REQUEST = "request"
_RESPONSE = "response"


@dataclass(frozen=True)
class ApiChange:
    """One difference between the base and candidate documents.

    ``method`` is the lower-case HTTP method, or ``None`` for a whole path.
    ``location`` names the changed element within the operation, for example
    ``parameter query.limit``, ``request application/json: address.city`` or
    ``response 200 application/json: items[].id``; it is empty for path and
    operation changes.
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

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class DiffReport:
    """Sorted change records and the gate verdict derived from them."""

    changes: tuple[ApiChange, ...]

    @property
    def has_breaking_changes(self) -> bool:
        return any(change.breaking for change in self.changes)

    @property
    def breaking_changes(self) -> tuple[ApiChange, ...]:
        return tuple(change for change in self.changes if change.breaking)

    def to_dict(self) -> dict[str, object]:
        return {
            "has_breaking_changes": self.has_breaking_changes,
            "changes": [change.to_dict() for change in self.changes],
        }


def _mapping(node: object, label: str) -> Mapping:
    if node is None:
        return {}
    if not isinstance(node, Mapping):
        raise ValueError(f"{label} must be an object")
    return node


def _enum_values(schema: Mapping) -> dict[str, object] | None:
    enum = schema.get("enum")
    if not isinstance(enum, list):
        return None
    return {json.dumps(value, sort_keys=True): value for value in enum}


def _join(pointer: str, name: str) -> str:
    return f"{pointer}.{name}" if pointer else name


class _Differ:
    def __init__(self, base: Mapping, candidate: Mapping) -> None:
        self._base = base
        self._candidate = candidate
        self.changes: list[ApiChange] = []

    def emit(
        self, path: str, method: str | None, location: str, kind: str, severity: str, message: str
    ) -> None:
        self.changes.append(ApiChange(path, method, location, kind, severity, message))

    @staticmethod
    def _resolve(document: Mapping, node: object) -> tuple[object, str | None]:
        """Follow local ``$ref`` pointers; return the target and the last ref."""
        ref: str | None = None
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
        return node, ref

    def _parameters(self, document: Mapping, *declared: object) -> dict[str, bool]:
        """Map each parameter's ``in.name`` to whether it is required."""
        result: dict[str, bool] = {}
        for entries in declared:
            if entries is None:
                continue
            if not isinstance(entries, list):
                raise ValueError("'parameters' must be an array")
            for entry in entries:
                parameter, _ = self._resolve(document, entry)
                parameter = _mapping(parameter, "parameter")
                name, location = parameter.get("name"), parameter.get("in")
                if not isinstance(name, str) or not isinstance(location, str):
                    raise ValueError(f"parameter needs string 'name' and 'in': {parameter!r}")
                required = location == "path" or parameter.get("required") is True
                result[f"{location}.{name}"] = required
        return result

    def compare(self) -> None:
        base_paths = _mapping(self._base.get("paths"), "base 'paths'")
        candidate_paths = _mapping(self._candidate.get("paths"), "candidate 'paths'")
        for path in sorted(base_paths.keys() - candidate_paths.keys()):
            self.emit(path, None, "", "path_removed", BREAKING, f"path {path} was removed")
        for path in sorted(candidate_paths.keys() - base_paths.keys()):
            self.emit(path, None, "", "path_added", NON_BREAKING, f"path {path} was added")
        for path in sorted(base_paths.keys() & candidate_paths.keys()):
            self._compare_path(
                path,
                _mapping(base_paths[path], f"base path {path}"),
                _mapping(candidate_paths[path], f"candidate path {path}"),
            )

    def _compare_path(self, path: str, old_item: Mapping, new_item: Mapping) -> None:
        for method in HTTP_METHODS:
            old_op, new_op = old_item.get(method), new_item.get(method)
            route = f"{method.upper()} {path}"
            if old_op is not None and new_op is None:
                self.emit(path, method, "", "operation_removed", BREAKING, f"{route} was removed")
            elif old_op is None and new_op is not None:
                self.emit(path, method, "", "operation_added", NON_BREAKING, f"{route} was added")
            elif old_op is not None:
                old_op = _mapping(old_op, f"base {route}")
                new_op = _mapping(new_op, f"candidate {route}")
                self._compare_parameters(path, method, old_item, old_op, new_item, new_op)
                self._compare_request(path, method, old_op, new_op)
                self._compare_responses(path, method, old_op, new_op)

    def _compare_parameters(
        self,
        path: str,
        method: str,
        old_item: Mapping,
        old_op: Mapping,
        new_item: Mapping,
        new_op: Mapping,
    ) -> None:
        old = self._parameters(self._base, old_item.get("parameters"), old_op.get("parameters"))
        new = self._parameters(
            self._candidate, new_item.get("parameters"), new_op.get("parameters")
        )
        for key in sorted(new.keys() | old.keys()):
            location = f"parameter {key}"
            if key not in new:
                self.emit(
                    path, method, location, "parameter_removed", NON_BREAKING,
                    f"parameter {key} is no longer declared",
                )
            elif key not in old:
                if new[key]:
                    self.emit(
                        path, method, location, "required_parameter_added", BREAKING,
                        f"new required parameter {key}",
                    )
                else:
                    self.emit(
                        path, method, location, "optional_parameter_added", NON_BREAKING,
                        f"new optional parameter {key}",
                    )
            elif new[key] and not old[key]:
                self.emit(
                    path, method, location, "parameter_became_required", BREAKING,
                    f"parameter {key} is now required",
                )
            elif old[key] and not new[key]:
                self.emit(
                    path, method, location, "parameter_became_optional", NON_BREAKING,
                    f"parameter {key} is now optional",
                )

    def _compare_content(
        self,
        path: str,
        method: str,
        prefix: str,
        direction: str,
        old_content: object,
        new_content: object,
    ) -> None:
        old = _mapping(old_content, f"{prefix} content")
        new = _mapping(new_content, f"{prefix} content")
        for media in sorted(old.keys() - new.keys()):
            self.emit(
                path, method, f"{prefix} {media}", f"{direction}_media_type_removed", BREAKING,
                f"{prefix} media type {media} was removed",
            )
        for media in sorted(new.keys() - old.keys()):
            self.emit(
                path, method, f"{prefix} {media}", f"{direction}_media_type_added", NON_BREAKING,
                f"{prefix} media type {media} was added",
            )
        for media in sorted(old.keys() & new.keys()):
            old_schema = _mapping(old[media], f"{prefix} {media}").get("schema")
            new_schema = _mapping(new[media], f"{prefix} {media}").get("schema")
            if old_schema is None or new_schema is None:
                continue

            def emit(pointer: str, kind: str, severity: str, message: str, media=media) -> None:
                location = f"{prefix} {media}: {pointer}" if pointer else f"{prefix} {media}"
                self.emit(path, method, location, kind, severity, message)

            self._compare_schema(old_schema, new_schema, "", direction, emit, frozenset())

    def _compare_request(self, path: str, method: str, old_op: Mapping, new_op: Mapping) -> None:
        old_body, _ = self._resolve(self._base, old_op.get("requestBody"))
        new_body, _ = self._resolve(self._candidate, new_op.get("requestBody"))
        old_body = _mapping(old_body, "base requestBody")
        new_body = _mapping(new_body, "candidate requestBody")
        if new_body.get("required") is True and old_body.get("required") is not True:
            self.emit(
                path, method, _REQUEST, "request_body_became_required", BREAKING,
                "request body is now required",
            )
        if old_body and new_body:
            self._compare_content(
                path, method, _REQUEST, _REQUEST, old_body.get("content"), new_body.get("content")
            )

    def _compare_responses(
        self, path: str, method: str, old_op: Mapping, new_op: Mapping
    ) -> None:
        old = _mapping(old_op.get("responses"), "base responses")
        new = _mapping(new_op.get("responses"), "candidate responses")
        old = {str(status): response for status, response in old.items()}
        new = {str(status): response for status, response in new.items()}
        for status in sorted(old.keys() - new.keys()):
            self.emit(
                path, method, f"{_RESPONSE} {status}", "response_status_removed", BREAKING,
                f"response status {status} was removed",
            )
        for status in sorted(new.keys() - old.keys()):
            self.emit(
                path, method, f"{_RESPONSE} {status}", "response_status_added", NON_BREAKING,
                f"response status {status} was added",
            )
        for status in sorted(old.keys() & new.keys()):
            old_response, _ = self._resolve(self._base, old[status])
            new_response, _ = self._resolve(self._candidate, new[status])
            self._compare_content(
                path, method, f"{_RESPONSE} {status}", _RESPONSE,
                _mapping(old_response, f"base response {status}").get("content"),
                _mapping(new_response, f"candidate response {status}").get("content"),
            )

    def _compare_schema(
        self,
        old_node: object,
        new_node: object,
        pointer: str,
        direction: str,
        emit: Callable[[str, str, str, str], None],
        visiting: frozenset[tuple[str | None, str | None]],
    ) -> None:
        old_schema, old_ref = self._resolve(self._base, old_node)
        new_schema, new_ref = self._resolve(self._candidate, new_node)
        if old_ref is not None or new_ref is not None:
            if (old_ref, new_ref) in visiting:
                return
            visiting = visiting | {(old_ref, new_ref)}
        old = _mapping(old_schema, f"base schema {pointer}")
        new = _mapping(new_schema, f"candidate schema {pointer}")
        name = pointer or "body"

        if "type" in old and "type" in new and old["type"] != new["type"]:
            emit(
                pointer, "schema_type_changed", BREAKING,
                f"{direction} {name} type changed from {old['type']!r} to {new['type']!r}",
            )
            return

        self._compare_enum(old, new, pointer, direction, emit)

        old_props = _mapping(old.get("properties"), f"base properties {pointer}")
        new_props = _mapping(new.get("properties"), f"candidate properties {pointer}")
        old_required = set(old.get("required") or ())
        new_required = set(new.get("required") or ())
        for prop in sorted(old_props.keys() | new_props.keys()):
            child = _join(pointer, prop)
            if prop not in new_props:
                if direction == _RESPONSE:
                    emit(child, "response_property_removed", BREAKING,
                         f"response property {child} was removed")
                else:
                    emit(child, "request_field_removed", NON_BREAKING,
                         f"request field {child} is no longer declared")
            elif prop not in old_props:
                if direction == _RESPONSE:
                    emit(child, "response_property_added", NON_BREAKING,
                         f"response property {child} was added")
                elif prop in new_required:
                    emit(child, "required_request_field_added", BREAKING,
                         f"new required request field {child}")
                else:
                    emit(child, "optional_request_field_added", NON_BREAKING,
                         f"new optional request field {child}")
            else:
                if direction == _REQUEST and prop in new_required - old_required:
                    emit(child, "request_field_became_required", BREAKING,
                         f"request field {child} is now required")
                elif direction == _RESPONSE and prop in old_required - new_required:
                    emit(child, "response_property_became_optional", BREAKING,
                         f"response property {child} is no longer guaranteed")
                self._compare_schema(
                    old_props[prop], new_props[prop], child, direction, emit, visiting
                )

        if old.get("items") is not None and new.get("items") is not None:
            self._compare_schema(
                old["items"], new["items"], f"{pointer}[]", direction, emit, visiting
            )

    @staticmethod
    def _compare_enum(
        old: Mapping,
        new: Mapping,
        pointer: str,
        direction: str,
        emit: Callable[[str, str, str, str], None],
    ) -> None:
        old_values, new_values = _enum_values(old), _enum_values(new)
        if old_values is None or new_values is None:
            return
        name = pointer or "body"
        removed = sorted(old_values.keys() - new_values.keys())
        added = sorted(new_values.keys() - old_values.keys())
        if removed:
            severity = BREAKING if direction == _REQUEST else NON_BREAKING
            emit(pointer, f"{direction}_enum_narrowed", severity,
                 f"{direction} {name} enum no longer allows {', '.join(removed)}")
        if added:
            severity = BREAKING if direction == _RESPONSE else NON_BREAKING
            emit(pointer, f"{direction}_enum_widened", severity,
                 f"{direction} {name} enum now also allows {', '.join(added)}")


def _sort_key(change: ApiChange) -> tuple:
    return (
        change.path,
        -1 if change.method is None else _METHOD_ORDER[change.method],
        change.location,
        change.kind,
        change.message,
    )


def diff_openapi(base: Mapping, candidate: Mapping) -> DiffReport:
    """Compare OpenAPI document ``base`` with ``candidate``.

    Args:
        base: The currently published document, as a parsed mapping.
        candidate: The proposed document, as a parsed mapping.

    Returns:
        A :class:`DiffReport` whose ``changes`` are sorted deterministically
        and whose ``has_breaking_changes`` is the gate verdict.

    Raises:
        TypeError: When a document is not a mapping.
        ValueError: When a compared section is malformed or a ``$ref`` is
            not local, circular or unresolved.
    """
    for label, document in (("base", base), ("candidate", candidate)):
        if not isinstance(document, Mapping):
            raise TypeError(f"{label} must be a mapping, got {type(document).__name__}")
    differ = _Differ(base, candidate)
    differ.compare()
    return DiffReport(tuple(sorted(differ.changes, key=_sort_key)))
