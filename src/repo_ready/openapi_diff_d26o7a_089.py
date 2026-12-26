"""Compare two OpenAPI 3.x documents and classify each change as breaking or not.

Pure standard library.  :func:`diff_openapi` walks a supported subset of the
base and candidate documents -- paths, HTTP methods, parameters, request body
schemas and response status codes with their schemas -- and returns a
:class:`DiffReport` whose ``changes`` are :class:`ChangeRecord` values and
whose ``has_breaking_changes`` is the gate verdict.

Breaking changes:

* a removed path, operation or response status code;
* a new required parameter, or an optional parameter that became required;
* a request body that became required;
* a new required request property, or a request property that became required;
* a removed response property;
* a narrowed enum (values removed, or an enum added where there was none);
* a changed schema ``type``.

Non-breaking changes are the additive counterparts: new paths, operations,
status codes, optional parameters, optional request properties and response
properties, widened enums, and removed parameters or request properties (the
server simply stops reading them).

Schemas are compared recursively through ``properties`` and array ``items``;
nested fields are named with dots (``address.street``) and ``[]`` for array
items (``tags[]``).  Local ``$ref`` pointers are resolved.  A request or
response body is compared through its ``application/json`` media type, or the
alphabetically first media type when there is no JSON one.

Changes are sorted by path, method (in :data:`HTTP_METHODS` order, path-level
changes first), location and kind, so the result depends only on the
documents' contents.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

__all__ = ["HTTP_METHODS", "ChangeRecord", "DiffReport", "diff_openapi"]

#: Keys of an OpenAPI path item that declare operations.
HTTP_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")
_METHOD_ORDER = {method: index for index, method in enumerate(HTTP_METHODS)}

_REQUEST = "request"
_RESPONSE = "response"


@dataclass(frozen=True)
class ChangeRecord:
    """One difference between the base and candidate documents.

    ``method`` is the lower-case HTTP method, or ``""`` for path-level
    changes.  ``location`` names the changed element inside the operation,
    such as ``parameter query:limit``, ``request body address.street`` or
    ``response 200 id``; it is ``""`` for path and operation changes.
    """

    path: str
    method: str
    location: str
    kind: str
    breaking: bool
    message: str


@dataclass(frozen=True)
class DiffReport:
    """The sorted changes between two documents."""

    changes: tuple[ChangeRecord, ...]

    @property
    def has_breaking_changes(self) -> bool:
        return any(change.breaking for change in self.changes)

    @property
    def breaking_changes(self) -> tuple[ChangeRecord, ...]:
        return tuple(change for change in self.changes if change.breaking)


def _mapping(value: object) -> Mapping:
    return value if isinstance(value, Mapping) else {}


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


def _body_schema(document: Mapping, body: Mapping) -> Mapping | None:
    content = _mapping(body.get("content"))
    if not content:
        return None
    media_type = "application/json" if "application/json" in content else sorted(content)[0]
    schema = _mapping(content[media_type]).get("schema")
    return None if schema is None else _resolve(document, schema)


def _parameters(document: Mapping, item: Mapping, operation: Mapping) -> dict[tuple[str, str], Mapping]:
    """Map each effective parameter's ``(location, name)`` to its definition."""
    result: dict[tuple[str, str], Mapping] = {}
    for declared in (item.get("parameters"), operation.get("parameters")):
        for entry in declared if isinstance(declared, list) else ():
            parameter = _resolve(document, entry)
            name, location = parameter.get("name"), parameter.get("in")
            if isinstance(name, str) and isinstance(location, str):
                result[(location, name)] = parameter
    return result


def _is_required(parameter: Mapping) -> bool:
    return parameter.get("in") == "path" or parameter.get("required") is True


class _Differ:
    def __init__(self, base: Mapping, candidate: Mapping) -> None:
        self.base = base
        self.candidate = candidate
        self.changes: list[ChangeRecord] = []

    def add(self, path: str, method: str, location: str, kind: str, breaking: bool, message: str) -> None:
        self.changes.append(ChangeRecord(path, method, location, kind, breaking, message))

    def run(self) -> None:
        old_paths = _mapping(self.base.get("paths"))
        new_paths = _mapping(self.candidate.get("paths"))
        for path in sorted(old_paths.keys() | new_paths.keys()):
            if path not in new_paths:
                self.add(path, "", "", "path_removed", True, f"path {path} was removed")
            elif path not in old_paths:
                self.add(path, "", "", "path_added", False, f"path {path} was added")
            else:
                self.diff_path_item(path, _mapping(old_paths[path]), _mapping(new_paths[path]))

    def diff_path_item(self, path: str, old_item: Mapping, new_item: Mapping) -> None:
        for method in HTTP_METHODS:
            route = f"{method.upper()} {path}"
            if method in old_item and method not in new_item:
                self.add(path, method, "", "operation_removed", True, f"operation {route} was removed")
            elif method in new_item and method not in old_item:
                self.add(path, method, "", "operation_added", False, f"operation {route} was added")
            elif method in old_item:
                old_operation = _mapping(old_item[method])
                new_operation = _mapping(new_item[method])
                self.diff_parameters(
                    path, method,
                    _parameters(self.base, old_item, old_operation),
                    _parameters(self.candidate, new_item, new_operation),
                )
                self.diff_request_body(path, method, old_operation, new_operation)
                self.diff_responses(path, method, old_operation, new_operation)

    def diff_parameters(
        self,
        path: str,
        method: str,
        old_parameters: dict[tuple[str, str], Mapping],
        new_parameters: dict[tuple[str, str], Mapping],
    ) -> None:
        for key in sorted(old_parameters.keys() | new_parameters.keys()):
            location = f"parameter {key[0]}:{key[1]}"
            label = f"{key[0]} parameter {key[1]!r}"
            old, new = old_parameters.get(key), new_parameters.get(key)
            if new is None:
                self.add(path, method, location, "parameter_removed", False, f"{label} was removed")
            elif old is None:
                if _is_required(new):
                    self.add(path, method, location, "required_parameter_added", True,
                             f"required {label} was added")
                else:
                    self.add(path, method, location, "optional_parameter_added", False,
                             f"optional {label} was added")
            else:
                if _is_required(new) and not _is_required(old):
                    self.add(path, method, location, "parameter_became_required", True,
                             f"{label} became required")
                elif _is_required(old) and not _is_required(new):
                    self.add(path, method, location, "parameter_became_optional", False,
                             f"{label} became optional")
                if "schema" in old and "schema" in new:
                    self.diff_schema(path, method, location, "", old["schema"], new["schema"],
                                     _REQUEST, frozenset())

    def diff_request_body(self, path: str, method: str, old_operation: Mapping, new_operation: Mapping) -> None:
        old_body = _resolve(self.base, old_operation.get("requestBody"))
        new_body = _resolve(self.candidate, new_operation.get("requestBody"))
        if new_body.get("required") is True and old_body.get("required") is not True:
            self.add(path, method, "request body", "request_body_became_required", True,
                     "request body became required")
        old_schema = _body_schema(self.base, old_body)
        new_schema = _body_schema(self.candidate, new_body)
        if old_schema is not None and new_schema is not None:
            self.diff_schema(path, method, "request body", "", old_schema, new_schema,
                             _REQUEST, frozenset())

    def diff_responses(self, path: str, method: str, old_operation: Mapping, new_operation: Mapping) -> None:
        old_responses = _mapping(old_operation.get("responses"))
        new_responses = _mapping(new_operation.get("responses"))
        for code in sorted({str(code) for code in old_responses.keys() | new_responses.keys()}):
            location = f"response {code}"
            old = _lookup(old_responses, code)
            new = _lookup(new_responses, code)
            if new is None:
                self.add(path, method, location, "response_removed", True, f"response {code} was removed")
            elif old is None:
                self.add(path, method, location, "response_added", False, f"response {code} was added")
            else:
                old_schema = _body_schema(self.base, _resolve(self.base, old))
                new_schema = _body_schema(self.candidate, _resolve(self.candidate, new))
                if old_schema is not None and new_schema is not None:
                    self.diff_schema(path, method, location, "", old_schema, new_schema,
                                     _RESPONSE, frozenset())

    def diff_schema(
        self,
        path: str,
        method: str,
        where: str,
        field: str,
        old_node: object,
        new_node: object,
        direction: str,
        seen: frozenset[tuple[int, int]],
    ) -> None:
        old = _resolve(self.base, old_node)
        new = _resolve(self.candidate, new_node)
        if (id(old), id(new)) in seen:
            return
        seen = seen | {(id(old), id(new))}
        location = f"{where} {field}" if field else where
        subject = f"{direction} field {field!r}" if field else f"{where} schema"

        old_type, new_type = old.get("type"), new.get("type")
        if old_type is not None and new_type is not None and old_type != new_type:
            self.add(path, method, location, "type_changed", True,
                     f"{subject} type changed from {old_type!r} to {new_type!r}")
            return

        self.diff_enum(path, method, location, subject, old.get("enum"), new.get("enum"))

        old_properties = _mapping(old.get("properties"))
        new_properties = _mapping(new.get("properties"))
        old_required = set(old.get("required") or ())
        new_required = set(new.get("required") or ())
        for name in sorted(old_properties.keys() | new_properties.keys()):
            child = f"{field}.{name}" if field else name
            child_location = f"{where} {child}"
            label = f"{direction} property {child!r}"
            if name not in new_properties:
                if direction == _RESPONSE:
                    self.add(path, method, child_location, "response_property_removed", True,
                             f"{label} was removed")
                else:
                    self.add(path, method, child_location, "request_property_removed", False,
                             f"{label} was removed")
            elif name not in old_properties:
                if direction == _RESPONSE:
                    self.add(path, method, child_location, "response_property_added", False,
                             f"{label} was added")
                elif name in new_required:
                    self.add(path, method, child_location, "required_request_property_added", True,
                             f"required {label} was added")
                else:
                    self.add(path, method, child_location, "optional_request_property_added", False,
                             f"optional {label} was added")
            else:
                if direction == _REQUEST and name in new_required and name not in old_required:
                    self.add(path, method, child_location, "request_property_became_required", True,
                             f"{label} became required")
                self.diff_schema(path, method, where, child, old_properties[name], new_properties[name],
                                 direction, seen)

        if "items" in old and "items" in new:
            self.diff_schema(path, method, where, f"{field}[]", old["items"], new["items"], direction, seen)

    def diff_enum(
        self, path: str, method: str, location: str, subject: str, old_enum: object, new_enum: object
    ) -> None:
        if not isinstance(new_enum, list):
            if isinstance(old_enum, list):
                self.add(path, method, location, "enum_widened", False, f"{subject} enum was removed")
            return
        if not isinstance(old_enum, list):
            self.add(path, method, location, "enum_narrowed", True,
                     f"{subject} is now restricted to {new_enum!r}")
            return
        removed = [value for value in old_enum if value not in new_enum]
        added = [value for value in new_enum if value not in old_enum]
        if removed:
            self.add(path, method, location, "enum_narrowed", True,
                     f"{subject} enum values {removed!r} were removed")
        if added:
            self.add(path, method, location, "enum_widened", False,
                     f"{subject} enum values {added!r} were added")


def _lookup(responses: Mapping, code: str) -> object:
    """Find a response by status code, whether keyed as a string or an int."""
    if code in responses:
        return responses[code]
    return responses.get(int(code)) if code.isdigit() else None


def _sort_key(change: ChangeRecord) -> tuple:
    return (change.path, _METHOD_ORDER.get(change.method, -1), change.location, change.kind, change.message)


def diff_openapi(base: Mapping, candidate: Mapping) -> DiffReport:
    """Return the changes from OpenAPI document ``base`` to ``candidate``.

    Args:
        base: The current document, as a mapping such as :func:`json.loads` returns.
        candidate: The proposed document.

    Returns:
        A :class:`DiffReport` with the changes sorted by path, method,
        location and kind; its ``has_breaking_changes`` is ``True`` when any
        change is breaking.

    Raises:
        TypeError: When a document is not a mapping.
        ValueError: When a ``$ref`` is not local, cannot be resolved or is circular.
    """
    for label, document in (("base", base), ("candidate", candidate)):
        if not isinstance(document, Mapping):
            raise TypeError(f"{label} must be a mapping, got {type(document).__name__}")
    differ = _Differ(base, candidate)
    differ.run()
    return DiffReport(tuple(sorted(differ.changes, key=_sort_key)))
