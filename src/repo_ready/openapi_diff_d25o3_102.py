"""Compare two OpenAPI 3.x documents and classify their changes.

Pure standard library.  :func:`compare_openapi` walks a subset of an OpenAPI
document -- paths, HTTP methods, parameters, JSON request body schemas and
response status codes with their schemas -- and returns an
:class:`OpenApiDiff` holding one :class:`ApiChange` per difference.

Breaking changes (a client written against ``base`` may fail on
``candidate``):

* a removed path, operation, response status code or media type;
* a new required parameter, or an optional parameter that became required;
* a request body that became required;
* a new required request field, or an optional one that became required;
* an enum that lost values (or a request schema that gained an enum);
* a schema whose ``type`` changed;
* a removed response property.

Non-breaking changes: added paths, operations, status codes and media
types; added optional parameters and request fields; added response
properties; parameters or fields that became optional; removed request
fields or parameters; and enums that gained values.

Schemas are compared recursively through ``properties`` and ``items``;
local ``$ref`` pointers are resolved and recursive schemas are visited once.
Changes are sorted by path, method in :data:`HTTP_METHODS` order, location
and kind, so the result depends only on the documents' contents.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass

__all__ = [
    "BREAKING",
    "HTTP_METHODS",
    "NON_BREAKING",
    "ApiChange",
    "OpenApiDiff",
    "compare_openapi",
]

BREAKING = "breaking"
NON_BREAKING = "non_breaking"

#: Keys of an OpenAPI path item that declare operations.
HTTP_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")
_METHOD_ORDER = {method: index for index, method in enumerate(HTTP_METHODS)}


@dataclass(frozen=True)
class ApiChange:
    """One difference between two OpenAPI documents.

    ``method`` is the lower-case HTTP method, ``None`` for path-level
    changes.  ``location`` names the element within the operation, such as
    ``parameter query:limit``, ``request application/json user.name`` or
    ``response 200 application/json items[].id``; it is ``""`` for path and
    operation changes.
    """

    severity: str
    kind: str
    path: str
    method: str | None
    location: str
    message: str

    @property
    def is_breaking(self) -> bool:
        return self.severity == BREAKING

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class OpenApiDiff:
    """All changes between two documents, sorted deterministically."""

    changes: tuple[ApiChange, ...]

    @property
    def has_breaking_changes(self) -> bool:
        return any(change.is_breaking for change in self.changes)

    @property
    def breaking_changes(self) -> tuple[ApiChange, ...]:
        return tuple(change for change in self.changes if change.is_breaking)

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


class _Comparator:
    def __init__(self, base: Mapping, candidate: Mapping) -> None:
        self.base = base
        self.candidate = candidate
        self.changes: list[ApiChange] = []
        self.path = ""
        self.method: str | None = None

    def add(self, severity: str, kind: str, location: str, message: str) -> None:
        self.changes.append(ApiChange(severity, kind, self.path, self.method, location, message))

    def resolve(self, document: Mapping, node: object) -> tuple[object, str | None]:
        """Follow local ``$ref`` pointers; return the target and the last ref."""
        ref_name = None
        seen: set[str] = set()
        while isinstance(node, Mapping) and "$ref" in node:
            ref = node["$ref"]
            if not isinstance(ref, str) or not ref.startswith("#/"):
                raise ValueError(f"only local $ref pointers are supported, got {ref!r}")
            if ref in seen:
                raise ValueError(f"circular $ref {ref!r}")
            seen.add(ref)
            ref_name = ref
            node = document
            for token in ref[2:].split("/"):
                token = token.replace("~1", "/").replace("~0", "~")
                if not isinstance(node, Mapping) or token not in node:
                    raise ValueError(f"unresolved $ref {ref!r}")
                node = node[token]
        return node, ref_name

    def run(self) -> list[ApiChange]:
        old_paths = _mapping(self.base.get("paths"), "base 'paths'")
        new_paths = _mapping(self.candidate.get("paths"), "candidate 'paths'")
        for path in sorted(set(old_paths) | set(new_paths)):
            self.path, self.method = path, None
            if path not in new_paths:
                self.add(BREAKING, "path_removed", "", f"path {path} was removed")
            elif path not in old_paths:
                self.add(NON_BREAKING, "path_added", "", f"path {path} was added")
            else:
                self.compare_path_item(
                    _mapping(old_paths[path], f"base path {path}"),
                    _mapping(new_paths[path], f"candidate path {path}"),
                )
        return sorted(self.changes, key=_sort_key)

    def compare_path_item(self, old_item: Mapping, new_item: Mapping) -> None:
        for method in HTTP_METHODS:
            if method not in old_item and method not in new_item:
                continue
            self.method = method
            route = f"{method.upper()} {self.path}"
            if method not in new_item:
                self.add(BREAKING, "operation_removed", "", f"operation {route} was removed")
            elif method not in old_item:
                self.add(NON_BREAKING, "operation_added", "", f"operation {route} was added")
            else:
                old_op = _mapping(old_item[method], f"base {route}")
                new_op = _mapping(new_item[method], f"candidate {route}")
                self.compare_parameters(
                    self.parameters(self.base, old_item, old_op),
                    self.parameters(self.candidate, new_item, new_op),
                )
                self.compare_request_body(old_op.get("requestBody"), new_op.get("requestBody"))
                self.compare_responses(
                    _mapping(old_op.get("responses"), f"base {route} responses"),
                    _mapping(new_op.get("responses"), f"candidate {route} responses"),
                )

    def parameters(
        self, document: Mapping, item: Mapping, operation: Mapping
    ) -> dict[tuple[str, str], bool]:
        """Map each effective parameter's ``(in, name)`` to whether it is required."""
        result: dict[tuple[str, str], bool] = {}
        for declared in (item.get("parameters"), operation.get("parameters")):
            for entry in declared or []:
                parameter, _ = self.resolve(document, entry)
                parameter = _mapping(parameter, "parameter")
                location, name = parameter.get("in"), parameter.get("name")
                if not isinstance(location, str) or not isinstance(name, str):
                    raise ValueError(f"parameter needs string 'name' and 'in': {parameter!r}")
                result[(location, name)] = location == "path" or parameter.get("required") is True
        return result

    def compare_parameters(
        self, old: dict[tuple[str, str], bool], new: dict[tuple[str, str], bool]
    ) -> None:
        for key in sorted(set(old) | set(new)):
            location = f"parameter {key[0]}:{key[1]}"
            label = f"{key[0]} parameter {key[1]!r}"
            if key not in new:
                self.add(NON_BREAKING, "parameter_removed", location, f"{label} was removed")
            elif key not in old:
                if new[key]:
                    self.add(BREAKING, "required_parameter_added", location,
                             f"required {label} was added")
                else:
                    self.add(NON_BREAKING, "optional_parameter_added", location,
                             f"optional {label} was added")
            elif new[key] and not old[key]:
                self.add(BREAKING, "parameter_became_required", location,
                         f"{label} became required")
            elif old[key] and not new[key]:
                self.add(NON_BREAKING, "parameter_became_optional", location,
                         f"{label} became optional")

    def compare_request_body(self, old_body: object, new_body: object) -> None:
        old_body = _mapping(self.resolve(self.base, old_body)[0], "base requestBody")
        new_body = _mapping(self.resolve(self.candidate, new_body)[0], "candidate requestBody")
        if new_body.get("required") is True and old_body.get("required") is not True:
            self.add(BREAKING, "request_body_became_required", "request",
                     "request body became required")
        self.compare_content(
            "request",
            _mapping(old_body.get("content"), "base requestBody content"),
            _mapping(new_body.get("content"), "candidate requestBody content"),
            request=True,
        )

    def compare_responses(self, old: Mapping, new: Mapping) -> None:
        old = {str(status): response for status, response in old.items()}
        new = {str(status): response for status, response in new.items()}
        for status in sorted(set(old) | set(new)):
            location = f"response {status}"
            if status not in new:
                self.add(BREAKING, "response_status_removed", location,
                         f"response status {status} was removed")
            elif status not in old:
                self.add(NON_BREAKING, "response_status_added", location,
                         f"response status {status} was added")
            else:
                old_response = _mapping(self.resolve(self.base, old[status])[0], location)
                new_response = _mapping(self.resolve(self.candidate, new[status])[0], location)
                self.compare_content(
                    location,
                    _mapping(old_response.get("content"), f"base {location} content"),
                    _mapping(new_response.get("content"), f"candidate {location} content"),
                    request=False,
                )

    def compare_content(self, prefix: str, old: Mapping, new: Mapping, request: bool) -> None:
        for media_type in sorted(set(old) | set(new)):
            location = f"{prefix} {media_type}"
            if media_type not in new:
                self.add(BREAKING, "media_type_removed", location,
                         f"{prefix} media type {media_type} was removed")
            elif media_type not in old:
                self.add(NON_BREAKING, "media_type_added", location,
                         f"{prefix} media type {media_type} was added")
            else:
                old_schema = _mapping(old[media_type], location).get("schema")
                new_schema = _mapping(new[media_type], location).get("schema")
                self.compare_schema(location, "", old_schema, new_schema, request, frozenset())

    def compare_schema(
        self,
        prefix: str,
        field: str,
        old_schema: object,
        new_schema: object,
        request: bool,
        visited: frozenset[tuple[str | None, str | None]],
    ) -> None:
        old_schema, old_ref = self.resolve(self.base, old_schema)
        new_schema, new_ref = self.resolve(self.candidate, new_schema)
        if old_ref is not None or new_ref is not None:
            if (old_ref, new_ref) in visited:
                return
            visited = visited | {(old_ref, new_ref)}
        old_schema = _mapping(old_schema, f"{prefix} schema")
        new_schema = _mapping(new_schema, f"{prefix} schema")
        location = f"{prefix} {field}" if field else prefix
        label = f"field {field!r}" if field else "schema"

        old_type, new_type = old_schema.get("type"), new_schema.get("type")
        if old_type is not None and new_type is not None and old_type != new_type:
            self.add(BREAKING, "type_changed", location,
                     f"{label} type changed from {old_type!r} to {new_type!r}")

        self.compare_enum(location, label, old_schema.get("enum"), new_schema.get("enum"), request)

        old_props = _mapping(old_schema.get("properties"), f"{location} properties")
        new_props = _mapping(new_schema.get("properties"), f"{location} properties")
        old_required = set(old_schema.get("required") or [])
        new_required = set(new_schema.get("required") or [])
        for name in sorted(set(old_props) | set(new_props)):
            child = f"{field}.{name}" if field else name
            child_location = f"{prefix} {child}"
            if name not in new_props:
                if request:
                    self.add(NON_BREAKING, "request_field_removed", child_location,
                             f"request field {child!r} was removed")
                else:
                    self.add(BREAKING, "response_property_removed", child_location,
                             f"response property {child!r} was removed")
            elif name not in old_props:
                if not request:
                    self.add(NON_BREAKING, "response_property_added", child_location,
                             f"response property {child!r} was added")
                elif name in new_required:
                    self.add(BREAKING, "required_request_field_added", child_location,
                             f"required request field {child!r} was added")
                else:
                    self.add(NON_BREAKING, "optional_request_field_added", child_location,
                             f"optional request field {child!r} was added")
            else:
                if request and name in new_required and name not in old_required:
                    self.add(BREAKING, "request_field_became_required", child_location,
                             f"request field {child!r} became required")
                elif request and name in old_required and name not in new_required:
                    self.add(NON_BREAKING, "request_field_became_optional", child_location,
                             f"request field {child!r} became optional")
                self.compare_schema(
                    prefix, child, old_props[name], new_props[name], request, visited
                )

        if "items" in old_schema and "items" in new_schema:
            self.compare_schema(
                prefix, f"{field}[]", old_schema["items"], new_schema["items"], request, visited
            )

    def compare_enum(
        self, location: str, label: str, old_enum: object, new_enum: object, request: bool
    ) -> None:
        if new_enum is None:
            if old_enum is not None:
                self.add(NON_BREAKING, "enum_widened", location, f"{label} no longer has an enum")
            return
        if old_enum is None:
            if request:
                self.add(BREAKING, "enum_narrowed", location, f"{label} is now restricted to an enum")
            return
        removed = [value for value in old_enum if value not in new_enum]
        added = [value for value in new_enum if value not in old_enum]
        if removed:
            self.add(BREAKING, "enum_narrowed", location,
                     f"{label} enum lost values {sorted(map(repr, removed))}")
        if added:
            self.add(NON_BREAKING, "enum_widened", location,
                     f"{label} enum gained values {sorted(map(repr, added))}")


def _sort_key(change: ApiChange) -> tuple:
    return (
        change.path,
        -1 if change.method is None else _METHOD_ORDER[change.method],
        change.location,
        change.kind,
        change.message,
    )


def compare_openapi(base: Mapping, candidate: Mapping) -> OpenApiDiff:
    """Return the changes from OpenAPI document ``base`` to ``candidate``.

    Args:
        base: The current document, as a mapping such as :func:`json.loads`
            returns.
        candidate: The proposed document, in the same form.

    Returns:
        An :class:`OpenApiDiff` whose ``changes`` are sorted by path, method,
        location and kind, and whose ``has_breaking_changes`` is the gate
        verdict.

    Raises:
        TypeError: When a document is not a mapping.
        ValueError: When part of a document is malformed or a ``$ref`` is not
            local, is circular or cannot be resolved.
    """
    for label, document in (("base", base), ("candidate", candidate)):
        if not isinstance(document, Mapping):
            raise TypeError(f"{label} must be a mapping, got {type(document).__name__}")
    return OpenApiDiff(tuple(_Comparator(base, candidate).run()))
