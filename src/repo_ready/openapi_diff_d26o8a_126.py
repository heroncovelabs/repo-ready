"""Compare two OpenAPI 3.x documents and classify each change as breaking or not.

Pure standard library.  :func:`diff_openapi` walks a subset of the spec --
paths, HTTP methods, parameters, request body schemas and responses -- and
returns an :class:`OpenApiDiff` holding one :class:`Change` per difference
plus a ``has_breaking_changes`` verdict suitable for a CI gate.

Breaking changes (``breaking=True``):

* a path or an operation (HTTP method) was removed;
* a required parameter was added, or an optional one became required;
* a request schema gained a required field, or a field became required;
* a request body that did not exist, or was optional, is now required;
* an enum lost values, or a schema without an enum gained one;
* a schema's ``type`` changed;
* a response status code or a media type was removed;
* a response schema lost a property, or a property became optional.

Non-breaking changes: added paths, operations, optional parameters,
optional request fields, response status codes and response properties,
widened enums, request fields that became optional and removed request
fields (servers ignore what clients no longer need to send).

Schemas are compared recursively through ``properties`` and array
``items``; local ``$ref`` pointers are resolved.  Nodes that are not
objects are treated as empty.  Changes are sorted by path, method (in
:data:`HTTP_METHODS` order), location, kind and message, so the result
depends only on the documents' contents.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass

__all__ = ["HTTP_METHODS", "Change", "OpenApiDiff", "diff_openapi"]

#: Keys of an OpenAPI path item that declare operations.
HTTP_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")
_METHOD_ORDER = {method: index for index, method in enumerate(HTTP_METHODS)}

_EMPTY: Mapping = {}


@dataclass(frozen=True)
class Change:
    """One difference between the base and candidate documents.

    ``method`` is the lower-case HTTP method, or ``""`` for path-level
    changes.  ``location`` names the changed element inside the operation,
    for example ``parameters.query.limit``,
    ``requestBody.application/json.address.city`` or
    ``responses.200.application/json.items[].id``; it is ``""`` for path
    and operation changes.
    """

    path: str
    method: str
    location: str
    kind: str
    breaking: bool
    message: str

    def sort_key(self) -> tuple:
        return (
            self.path,
            _METHOD_ORDER.get(self.method, -1),
            self.location,
            self.kind,
            self.message,
        )


@dataclass(frozen=True)
class OpenApiDiff:
    """The sorted changes between two documents."""

    changes: tuple[Change, ...]

    @property
    def has_breaking_changes(self) -> bool:
        return any(change.breaking for change in self.changes)


def _mapping(value: object) -> Mapping:
    return value if isinstance(value, Mapping) else _EMPTY


def _enum_values(schema: Mapping) -> set[str] | None:
    enum = schema.get("enum")
    if not isinstance(enum, list):
        return None
    return {json.dumps(value, sort_keys=True) for value in enum}


class _Comparer:
    def __init__(self, base: Mapping, candidate: Mapping) -> None:
        self.base = base
        self.candidate = candidate
        self.changes: list[Change] = []
        self._path = ""
        self._method = ""

    def _add(self, location: str, kind: str, breaking: bool, message: str) -> None:
        self.changes.append(
            Change(self._path, self._method, location, kind, breaking, message)
        )

    @staticmethod
    def _resolve(document: Mapping, node: object) -> Mapping:
        """Follow local ``$ref`` pointers from ``node``."""
        seen: set[str] = set()
        while isinstance(node, Mapping) and "$ref" in node:
            ref = node["$ref"]
            if not isinstance(ref, str) or not ref.startswith("#/") or ref in seen:
                raise ValueError(f"unsupported or circular $ref {ref!r}")
            seen.add(ref)
            node = document
            for token in ref[2:].split("/"):
                token = token.replace("~1", "/").replace("~0", "~")
                if not isinstance(node, Mapping) or token not in node:
                    raise ValueError(f"unresolved $ref {ref!r}")
                node = node[token]
        return _mapping(node)

    def compare(self) -> None:
        old_paths = _mapping(self.base.get("paths"))
        new_paths = _mapping(self.candidate.get("paths"))
        for path in sorted(old_paths.keys() | new_paths.keys()):
            self._path, self._method = path, ""
            if path not in new_paths:
                self._add("", "path_removed", True, f"path {path} was removed")
            elif path not in old_paths:
                self._add("", "path_added", False, f"path {path} was added")
            else:
                self._compare_path_item(
                    _mapping(old_paths[path]), _mapping(new_paths[path])
                )

    def _compare_path_item(self, old_item: Mapping, new_item: Mapping) -> None:
        for method in HTTP_METHODS:
            self._method = method
            route = f"{method.upper()} {self._path}"
            if method in old_item and method not in new_item:
                self._add("", "operation_removed", True, f"operation {route} was removed")
            elif method in new_item and method not in old_item:
                self._add("", "operation_added", False, f"operation {route} was added")
            elif method in old_item:
                old_operation = _mapping(old_item[method])
                new_operation = _mapping(new_item[method])
                self._compare_parameters(
                    self._parameters(self.base, old_item, old_operation),
                    self._parameters(self.candidate, new_item, new_operation),
                )
                self._compare_request_body(
                    self._resolve(self.base, old_operation.get("requestBody")),
                    self._resolve(self.candidate, new_operation.get("requestBody")),
                )
                self._compare_responses(
                    _mapping(old_operation.get("responses")),
                    _mapping(new_operation.get("responses")),
                )

    def _parameters(
        self, document: Mapping, item: Mapping, operation: Mapping
    ) -> dict[tuple[str, str], Mapping]:
        """Map ``(in, name)`` to the effective parameter of an operation."""
        result: dict[tuple[str, str], Mapping] = {}
        for declared in (item.get("parameters"), operation.get("parameters")):
            for entry in declared if isinstance(declared, list) else ():
                parameter = self._resolve(document, entry)
                result[(str(parameter.get("in")), str(parameter.get("name")))] = parameter
        return result

    @staticmethod
    def _is_required(parameter: Mapping) -> bool:
        return parameter.get("in") == "path" or parameter.get("required") is True

    def _compare_parameters(
        self,
        old: dict[tuple[str, str], Mapping],
        new: dict[tuple[str, str], Mapping],
    ) -> None:
        for key in sorted(new):
            location_in, name = key
            location = f"parameters.{location_in}.{name}"
            required = self._is_required(new[key])
            if key not in old:
                if required:
                    self._add(location, "required_parameter_added", True,
                              f"required {location_in} parameter {name!r} was added")
                else:
                    self._add(location, "optional_parameter_added", False,
                              f"optional {location_in} parameter {name!r} was added")
                continue
            if required and not self._is_required(old[key]):
                self._add(location, "parameter_became_required", True,
                          f"{location_in} parameter {name!r} became required")
            self._compare_schema(
                self._resolve(self.base, old[key].get("schema")),
                self._resolve(self.candidate, new[key].get("schema")),
                location,
                is_request=True,
                stack=set(),
            )

    def _compare_request_body(self, old: Mapping, new: Mapping) -> None:
        if new.get("required") is True and old.get("required") is not True:
            self._add("requestBody", "request_body_became_required", True,
                      "request body became required")
        self._compare_content(
            _mapping(old.get("content")),
            _mapping(new.get("content")),
            "requestBody",
            is_request=True,
        )

    def _compare_responses(self, old: Mapping, new: Mapping) -> None:
        # YAML loaders may parse status codes as integers.
        old = {str(status): response for status, response in old.items()}
        new = {str(status): response for status, response in new.items()}
        for status in sorted(old.keys() | new.keys()):
            location = f"responses.{status}"
            old_response, new_response = old.get(status), new.get(status)
            if new_response is None:
                self._add(location, "response_removed", True,
                          f"response status {status} was removed")
            elif old_response is None:
                self._add(location, "response_added", False,
                          f"response status {status} was added")
            else:
                self._compare_content(
                    _mapping(self._resolve(self.base, old_response).get("content")),
                    _mapping(self._resolve(self.candidate, new_response).get("content")),
                    location,
                    is_request=False,
                )

    def _compare_content(
        self, old: Mapping, new: Mapping, location: str, *, is_request: bool
    ) -> None:
        for media_type in sorted(old):
            media_location = f"{location}.{media_type}"
            if media_type not in new:
                self._add(media_location, "media_type_removed", True,
                          f"media type {media_type} was removed from {location}")
                continue
            self._compare_schema(
                self._resolve(self.base, _mapping(old[media_type]).get("schema")),
                self._resolve(self.candidate, _mapping(new[media_type]).get("schema")),
                media_location,
                is_request=is_request,
                stack=set(),
            )

    def _compare_schema(
        self,
        old: Mapping,
        new: Mapping,
        location: str,
        *,
        is_request: bool,
        stack: set[tuple[int, int]],
    ) -> None:
        pair = (id(old), id(new))
        if pair in stack:  # recursive schema already being compared
            return
        stack = stack | {pair}

        old_type, new_type = old.get("type"), new.get("type")
        if old_type is not None and new_type is not None and old_type != new_type:
            self._add(location, "type_changed", True,
                      f"type changed from {old_type!r} to {new_type!r}")

        self._compare_enum(_enum_values(old), _enum_values(new), location)

        old_props = _mapping(old.get("properties"))
        new_props = _mapping(new.get("properties"))
        old_required = set(old.get("required") or ())
        new_required = set(new.get("required") or ())
        for name in sorted(old_props.keys() | new_props.keys()):
            field = f"{location}.{name}"
            if name not in new_props:
                self._add(field, "field_removed", not is_request,
                          f"field {name!r} was removed")
            elif name not in old_props:
                if is_request and name in new_required:
                    self._add(field, "required_field_added", True,
                              f"required field {name!r} was added")
                else:
                    self._add(field, "optional_field_added" if is_request else "field_added",
                              False, f"field {name!r} was added")
            else:
                if name in new_required and name not in old_required:
                    self._add(field, "field_became_required", is_request,
                              f"field {name!r} became required")
                elif name in old_required and name not in new_required:
                    self._add(field, "field_became_optional", not is_request,
                              f"field {name!r} became optional")
                self._compare_schema(
                    self._resolve(self.base, old_props[name]),
                    self._resolve(self.candidate, new_props[name]),
                    field,
                    is_request=is_request,
                    stack=stack,
                )

        if "items" in old and "items" in new:
            self._compare_schema(
                self._resolve(self.base, old["items"]),
                self._resolve(self.candidate, new["items"]),
                f"{location}[]",
                is_request=is_request,
                stack=stack,
            )

    def _compare_enum(
        self, old: set[str] | None, new: set[str] | None, location: str
    ) -> None:
        if new is None:
            if old is not None:
                self._add(location, "enum_widened", False, "enum restriction was removed")
            return
        if old is None:
            self._add(location, "enum_narrowed", True, "enum restriction was added")
            return
        if old - new:
            removed = ", ".join(sorted(old - new))
            self._add(location, "enum_narrowed", True, f"enum values removed: {removed}")
        if new - old:
            added = ", ".join(sorted(new - old))
            self._add(location, "enum_widened", False, f"enum values added: {added}")


def diff_openapi(base: Mapping, candidate: Mapping) -> OpenApiDiff:
    """Compare OpenAPI document ``base`` with ``candidate``.

    Args:
        base: The current (published) document, as parsed JSON/YAML.
        candidate: The proposed document.

    Returns:
        An :class:`OpenApiDiff` whose ``changes`` are sorted
        deterministically and whose ``has_breaking_changes`` is ``True``
        when any change is breaking.

    Raises:
        TypeError: When either document is not a mapping.
        ValueError: When a ``$ref`` is not local, is circular or cannot be
            resolved.
    """
    for label, document in (("base", base), ("candidate", candidate)):
        if not isinstance(document, Mapping):
            raise TypeError(f"{label} must be a mapping, got {type(document).__name__}")
    comparer = _Comparer(base, candidate)
    comparer.compare()
    return OpenApiDiff(tuple(sorted(comparer.changes, key=Change.sort_key)))
