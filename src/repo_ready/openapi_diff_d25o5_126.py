"""Compare two OpenAPI 3.x documents and classify each change as breaking or not.

Pure standard library.  :func:`diff_openapi` walks a subset of the ``base``
and ``candidate`` documents -- paths, HTTP methods, parameters, request body
schemas and responses -- and returns a :class:`DiffReport` whose
``has_breaking_changes`` flag can gate a release.

Breaking changes:

* a removed path, operation, response status code or media type;
* a parameter that is required now and was not before (new or tightened);
* a request body or request schema field that became required;
* a removed enum value, anywhere, and an added enum value in a response;
* a removed response schema property;
* a changed schema ``type``.

Non-breaking changes: added paths, operations, status codes and media
types, added optional parameters and request fields, added response
properties, removed request fields or parameters, and added enum values in
a request.

Schemas are compared recursively through ``properties`` and array
``items``; local ``$ref`` pointers are resolved and recursive schemas are
visited once.  Field locations are dotted, with ``[]`` marking array items,
for example ``response.200.application/json.items[].id``.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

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

_REQUEST = "request"
_RESPONSE = "response"


@dataclass(frozen=True, order=True)
class ApiChange:
    """One difference between the base and candidate documents.

    ``method`` is the lower-case HTTP method, or ``""`` for path-level
    changes.  ``location`` names the parameter, body field or response the
    change applies to, or is ``""`` for path and operation changes.
    Instances sort by path, method, location and kind.
    """

    path: str
    method: str
    location: str
    kind: str
    severity: str
    message: str

    @property
    def is_breaking(self) -> bool:
        return self.severity == BREAKING


@dataclass(frozen=True)
class DiffReport:
    """The sorted changes from the base document to the candidate."""

    changes: tuple[ApiChange, ...]

    @property
    def breaking(self) -> tuple[ApiChange, ...]:
        return tuple(change for change in self.changes if change.is_breaking)

    @property
    def non_breaking(self) -> tuple[ApiChange, ...]:
        return tuple(change for change in self.changes if not change.is_breaking)

    @property
    def has_breaking_changes(self) -> bool:
        return any(change.is_breaking for change in self.changes)


def _mapping(value: object, label: str) -> Mapping:
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise ValueError(f"{label} must be an object, got {type(value).__name__}")
    return value


def _join(location: str, name: str) -> str:
    return f"{location}.{name}" if location else name


class _Differ:
    def __init__(self, base: Mapping, candidate: Mapping) -> None:
        self.base = base
        self.candidate = candidate
        self.changes: list[ApiChange] = []

    def add(
        self, severity: str, kind: str, path: str, method: str, location: str, message: str
    ) -> None:
        self.changes.append(ApiChange(path, method, location, kind, severity, message))

    def resolve(self, document: Mapping, node: object, label: str) -> Mapping:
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
        return _mapping(node, label)

    def run(self) -> None:
        old_paths = _mapping(self.base.get("paths"), "base paths")
        new_paths = _mapping(self.candidate.get("paths"), "candidate paths")
        for path in sorted(old_paths.keys() - new_paths.keys()):
            self.add(BREAKING, "path_removed", path, "", "", f"path {path} was removed")
        for path in sorted(new_paths.keys() - old_paths.keys()):
            self.add(NON_BREAKING, "path_added", path, "", "", f"path {path} was added")
        for path in sorted(old_paths.keys() & new_paths.keys()):
            self.path_item(
                path,
                _mapping(old_paths[path], f"base path {path}"),
                _mapping(new_paths[path], f"candidate path {path}"),
            )

    def path_item(self, path: str, old_item: Mapping, new_item: Mapping) -> None:
        for method in HTTP_METHODS:
            route = f"{method.upper()} {path}"
            if method in old_item and method not in new_item:
                self.add(BREAKING, "operation_removed", path, method, "",
                         f"operation {route} was removed")
            elif method in new_item and method not in old_item:
                self.add(NON_BREAKING, "operation_added", path, method, "",
                         f"operation {route} was added")
            elif method in old_item:
                old_operation = _mapping(old_item[method], f"base {route}")
                new_operation = _mapping(new_item[method], f"candidate {route}")
                self.parameters(
                    path, method,
                    self.effective_parameters(self.base, old_item, old_operation, route),
                    self.effective_parameters(self.candidate, new_item, new_operation, route),
                )
                self.request_body(path, method, old_operation, new_operation)
                self.responses(path, method, old_operation, new_operation)

    def effective_parameters(
        self, document: Mapping, item: Mapping, operation: Mapping, route: str
    ) -> dict[tuple[str, str], Mapping]:
        """Map ``(location, name)`` to each parameter, operation-level winning."""
        result: dict[tuple[str, str], Mapping] = {}
        for declared in (item.get("parameters"), operation.get("parameters")):
            for entry in declared or ():
                parameter = self.resolve(document, entry, f"{route} parameter")
                name, location = parameter.get("name"), parameter.get("in")
                if not isinstance(name, str) or not isinstance(location, str):
                    raise ValueError(f"{route}: parameter needs string 'name' and 'in'")
                result[(location, name)] = parameter
        return result

    def parameters(
        self,
        path: str,
        method: str,
        old_parameters: dict[tuple[str, str], Mapping],
        new_parameters: dict[tuple[str, str], Mapping],
    ) -> None:
        route = f"{method.upper()} {path}"
        for key in sorted(old_parameters.keys() | new_parameters.keys()):
            location, name = key
            where = f"parameter.{location}.{name}"
            label = f"{location} parameter {name!r} of {route}"
            old, new = old_parameters.get(key), new_parameters.get(key)
            if new is None:
                self.add(NON_BREAKING, "parameter_removed", path, method, where,
                         f"{label} was removed")
                continue
            required = location == "path" or new.get("required") is True
            if old is None:
                if required:
                    self.add(BREAKING, "required_parameter_added", path, method, where,
                             f"required {label} was added")
                else:
                    self.add(NON_BREAKING, "optional_parameter_added", path, method, where,
                             f"optional {label} was added")
                continue
            if required and not (location == "path" or old.get("required") is True):
                self.add(BREAKING, "parameter_became_required", path, method, where,
                         f"{label} became required")
            if "schema" in old and "schema" in new:
                self.schema(path, method, where, old["schema"], new["schema"], _REQUEST,
                            frozenset())

    def request_body(self, path: str, method: str, old_operation: Mapping,
                     new_operation: Mapping) -> None:
        route = f"{method.upper()} {path}"
        old_body = self.resolve(self.base, old_operation.get("requestBody"), route)
        new_body = self.resolve(self.candidate, new_operation.get("requestBody"), route)
        if new_body.get("required") is True and old_body.get("required") is not True:
            self.add(BREAKING, "request_body_required", path, method, _REQUEST,
                     f"request body of {route} became required")
        if old_body and new_body:
            self.content(path, method, _REQUEST, old_body, new_body, _REQUEST)

    def responses(self, path: str, method: str, old_operation: Mapping,
                  new_operation: Mapping) -> None:
        route = f"{method.upper()} {path}"
        old_responses = {
            str(status): response
            for status, response in _mapping(old_operation.get("responses"), route).items()
        }
        new_responses = {
            str(status): response
            for status, response in _mapping(new_operation.get("responses"), route).items()
        }
        for status in sorted(old_responses.keys() | new_responses.keys()):
            where = f"{_RESPONSE}.{status}"
            if status not in new_responses:
                self.add(BREAKING, "response_status_removed", path, method, where,
                         f"response {status} of {route} was removed")
            elif status not in old_responses:
                self.add(NON_BREAKING, "response_status_added", path, method, where,
                         f"response {status} of {route} was added")
            else:
                self.content(
                    path, method, where,
                    self.resolve(self.base, old_responses[status], f"{route} {status}"),
                    self.resolve(self.candidate, new_responses[status], f"{route} {status}"),
                    _RESPONSE,
                )

    def content(self, path: str, method: str, where: str, old: Mapping, new: Mapping,
                direction: str) -> None:
        old_content = _mapping(old.get("content"), f"{path} {where} content")
        new_content = _mapping(new.get("content"), f"{path} {where} content")
        for media_type in sorted(old_content.keys() | new_content.keys()):
            location = _join(where, media_type)
            if media_type not in new_content:
                self.add(BREAKING, f"{direction}_media_type_removed", path, method, location,
                         f"{direction} media type {media_type} was removed")
            elif media_type not in old_content:
                self.add(NON_BREAKING, f"{direction}_media_type_added", path, method, location,
                         f"{direction} media type {media_type} was added")
            else:
                old_schema = _mapping(old_content[media_type], location).get("schema")
                new_schema = _mapping(new_content[media_type], location).get("schema")
                if old_schema is not None and new_schema is not None:
                    self.schema(path, method, location, old_schema, new_schema, direction,
                                frozenset())

    def schema(self, path: str, method: str, location: str, old_node: object,
               new_node: object, direction: str, seen: frozenset) -> None:
        refs = (
            old_node.get("$ref") if isinstance(old_node, Mapping) else None,
            new_node.get("$ref") if isinstance(new_node, Mapping) else None,
        )
        if refs != (None, None):
            if refs in seen:
                return
            seen = seen | {refs}
        old = self.resolve(self.base, old_node, f"base {location}")
        new = self.resolve(self.candidate, new_node, f"candidate {location}")

        old_type, new_type = old.get("type"), new.get("type")
        if old_type is not None and old_type != new_type:
            self.add(BREAKING, "type_changed", path, method, location,
                     f"{location} type changed from {old_type!r} to {new_type!r}")
            return

        self.enum(path, method, location, old.get("enum"), new.get("enum"), direction)

        old_properties = _mapping(old.get("properties"), f"base {location} properties")
        new_properties = _mapping(new.get("properties"), f"candidate {location} properties")
        old_required = set(old.get("required") or ())
        new_required = set(new.get("required") or ())
        for name in sorted(old_properties.keys() | new_properties.keys()):
            field = _join(location, name)
            if name not in new_properties:
                severity = BREAKING if direction == _RESPONSE else NON_BREAKING
                self.add(severity, f"{direction}_field_removed", path, method, field,
                         f"{direction} field {field} was removed")
            elif direction == _REQUEST and name in new_required and name not in old_required:
                state = "added as required" if name not in old_properties else "became required"
                self.add(BREAKING, "request_field_required", path, method, field,
                         f"request field {field} {state}")
            elif name not in old_properties:
                self.add(NON_BREAKING, f"{direction}_field_added", path, method, field,
                         f"{direction} field {field} was added")
            if name in old_properties and name in new_properties:
                self.schema(path, method, field, old_properties[name], new_properties[name],
                            direction, seen)

        if "items" in old and "items" in new:
            self.schema(path, method, f"{location}[]", old["items"], new["items"],
                        direction, seen)

    def enum(self, path: str, method: str, location: str, old_enum: object,
             new_enum: object, direction: str) -> None:
        if old_enum is None and new_enum is None:
            return
        if new_enum is not None and (old_enum is None or
                                     any(value not in new_enum for value in old_enum)):
            dropped = "" if old_enum is None else ": " + ", ".join(
                sorted(repr(value) for value in old_enum if value not in new_enum)
            )
            self.add(BREAKING, "enum_narrowed", path, method, location,
                     f"{location} enum was narrowed{dropped}")
        if old_enum is not None and (new_enum is None or
                                     any(value not in old_enum for value in new_enum)):
            severity = BREAKING if direction == _RESPONSE else NON_BREAKING
            self.add(severity, "enum_widened", path, method, location,
                     f"{location} enum was widened")


def diff_openapi(base: Mapping, candidate: Mapping) -> DiffReport:
    """Return the changes from OpenAPI document ``base`` to ``candidate``.

    Args:
        base: The currently published document, as a mapping.
        candidate: The proposed document, as a mapping.

    Returns:
        A :class:`DiffReport` with the changes sorted by path, method,
        location and kind, and a ``has_breaking_changes`` verdict.

    Raises:
        TypeError: When a document is not a mapping.
        ValueError: When a compared node is malformed or a ``$ref`` is not
            local or cannot be resolved.
    """
    for label, document in (("base", base), ("candidate", candidate)):
        if not isinstance(document, Mapping):
            raise TypeError(f"{label} must be a mapping, got {type(document).__name__}")
    differ = _Differ(base, candidate)
    differ.run()
    return DiffReport(tuple(sorted(differ.changes)))
