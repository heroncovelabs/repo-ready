"""Compare two OpenAPI 3.x documents and classify each change as breaking or not.

Pure standard library.  :func:`diff_openapi` walks a subset of the spec --
paths, HTTP methods, parameters, JSON request bodies and response status
codes with their schemas -- and returns a :class:`DiffResult` holding sorted
:class:`Change` records and a ``has_breaking_changes`` gate verdict.

Breaking changes:

* a path or an operation (HTTP method) was removed;
* a response status code was removed;
* a parameter became required (new required parameter, or optional to required);
* a request body became required where there was none or it was optional;
* a request field became required (new required field, or optional to required);
* a property was removed from a response schema;
* enum values were removed (the enum was narrowed);
* a schema ``type`` changed.

Additive changes -- new paths, operations, status codes, optional parameters,
optional request fields, response properties and enum values -- as well as
relaxing a requirement or removing a request field, are non-breaking.

Schemas are compared recursively through ``properties`` and array ``items``.
Local ``$ref`` pointers (``#/components/...``) are resolved; recursive schemas
are compared once per pair of nodes.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass

__all__ = ["HTTP_METHODS", "Change", "DiffResult", "diff_openapi"]

#: Keys of an OpenAPI path item that declare operations.
HTTP_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")

_Record = Callable[[str, bool, str, str], None]


@dataclass(frozen=True, order=True)
class Change:
    """One difference between the base and candidate documents.

    ``method`` is the lower-case HTTP method, or ``""`` for path-level
    changes.  ``location`` names where in the operation the change is, such
    as ``parameter query.limit``, ``request application/json.address.zip`` or
    ``response 200 application/json.items[].id``; it is ``""`` for path and
    operation changes.  Records sort by path, method, location, then kind.
    """

    path: str
    method: str
    location: str
    kind: str
    breaking: bool
    message: str


@dataclass(frozen=True)
class DiffResult:
    """The sorted changes between two documents."""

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


def _parameters(document: Mapping, item: Mapping, operation: Mapping) -> dict[str, Mapping]:
    """Map ``"<in>.<name>"`` to each effective parameter of an operation."""
    result: dict[str, Mapping] = {}
    for declared in (item.get("parameters"), operation.get("parameters")):
        for entry in declared or ():
            parameter = _resolve(document, entry)
            result[f"{parameter.get('in')}.{parameter.get('name')}"] = parameter
    return result


def _is_required(parameter: Mapping) -> bool:
    return parameter.get("in") == "path" or parameter.get("required") is True


class _Comparator:
    def __init__(self, base: Mapping, candidate: Mapping) -> None:
        self.base = base
        self.candidate = candidate
        self.changes: list[Change] = []

    def recorder(self, path: str, method: str) -> _Record:
        def record(kind: str, breaking: bool, location: str, message: str) -> None:
            self.changes.append(Change(path, method, location, kind, breaking, message))

        return record

    def compare(self) -> DiffResult:
        old_paths = _mapping(self.base.get("paths"))
        new_paths = _mapping(self.candidate.get("paths"))
        for path in sorted(old_paths.keys() | new_paths.keys()):
            record = self.recorder(path, "")
            if path not in new_paths:
                record("path_removed", True, "", f"path {path} was removed")
            elif path not in old_paths:
                record("path_added", False, "", f"path {path} was added")
            else:
                self.compare_path(path, _mapping(old_paths[path]), _mapping(new_paths[path]))
        return DiffResult(tuple(sorted(self.changes)))

    def compare_path(self, path: str, old_item: Mapping, new_item: Mapping) -> None:
        for method in HTTP_METHODS:
            old_operation, new_operation = old_item.get(method), new_item.get(method)
            route = f"{method.upper()} {path}"
            record = self.recorder(path, method)
            if old_operation is None and new_operation is None:
                continue
            if new_operation is None:
                record("operation_removed", True, "", f"operation {route} was removed")
            elif old_operation is None:
                record("operation_added", False, "", f"operation {route} was added")
            else:
                old_parameters = _parameters(self.base, old_item, _mapping(old_operation))
                new_parameters = _parameters(self.candidate, new_item, _mapping(new_operation))
                self.compare_parameters(record, route, old_parameters, new_parameters)
                self.compare_request(
                    record, route, _mapping(old_operation), _mapping(new_operation)
                )
                self.compare_responses(
                    record,
                    route,
                    _mapping(_mapping(old_operation).get("responses")),
                    _mapping(_mapping(new_operation).get("responses")),
                )

    def compare_parameters(
        self, record: _Record, route: str, old: dict[str, Mapping], new: dict[str, Mapping]
    ) -> None:
        for key in sorted(old.keys() | new.keys()):
            location = f"parameter {key}"
            if key not in new:
                record("parameter_removed", False, location, f"{route} dropped parameter {key}")
                continue
            required = _is_required(new[key])
            if key not in old:
                if required:
                    record(
                        "required_parameter_added", True, location,
                        f"{route} added required parameter {key}",
                    )
                else:
                    record(
                        "optional_parameter_added", False, location,
                        f"{route} added optional parameter {key}",
                    )
                continue
            was_required = _is_required(old[key])
            if required and not was_required:
                record(
                    "parameter_became_required", True, location,
                    f"{route} parameter {key} became required",
                )
            elif was_required and not required:
                record(
                    "parameter_became_optional", False, location,
                    f"{route} parameter {key} became optional",
                )
            self.compare_schema(
                record, old[key].get("schema"), new[key].get("schema"), location, request=True
            )

    def compare_request(
        self, record: _Record, route: str, old_operation: Mapping, new_operation: Mapping
    ) -> None:
        old_body = _resolve(self.base, old_operation.get("requestBody"))
        new_body = _resolve(self.candidate, new_operation.get("requestBody"))
        if new_body.get("required") is True and old_body.get("required") is not True:
            record("request_body_became_required", True, "request", f"{route} now requires a body")
        old_content = _mapping(old_body.get("content"))
        new_content = _mapping(new_body.get("content"))
        for media_type in sorted(old_content.keys() & new_content.keys()):
            self.compare_schema(
                record,
                _mapping(old_content[media_type]).get("schema"),
                _mapping(new_content[media_type]).get("schema"),
                f"request {media_type}",
                request=True,
            )

    def compare_responses(
        self, record: _Record, route: str, old: Mapping, new: Mapping
    ) -> None:
        # Status codes may be parsed from YAML as integers; compare them as text.
        old = {str(status): response for status, response in old.items()}
        new = {str(status): response for status, response in new.items()}
        for status in sorted(old.keys() | new.keys()):
            old_response, new_response = old.get(status), new.get(status)
            location = f"response {status}"
            if new_response is None:
                record("response_removed", True, location, f"{route} no longer returns {status}")
                continue
            if old_response is None:
                record("response_added", False, location, f"{route} now returns {status}")
                continue
            old_content = _mapping(_resolve(self.base, old_response).get("content"))
            new_content = _mapping(_resolve(self.candidate, new_response).get("content"))
            for media_type in sorted(old_content.keys() & new_content.keys()):
                self.compare_schema(
                    record,
                    _mapping(old_content[media_type]).get("schema"),
                    _mapping(new_content[media_type]).get("schema"),
                    f"{location} {media_type}",
                    request=False,
                )

    def compare_schema(
        self,
        record: _Record,
        old_node: object,
        new_node: object,
        location: str,
        *,
        request: bool,
        seen: frozenset[tuple[int, int]] = frozenset(),
    ) -> None:
        old = _resolve(self.base, old_node)
        new = _resolve(self.candidate, new_node)
        pair = (id(old), id(new))
        if pair in seen:
            return
        seen = seen | {pair}

        if "type" in old and "type" in new and old["type"] != new["type"]:
            record(
                "type_changed", True, location,
                f"{location} type changed from {old['type']!r} to {new['type']!r}",
            )

        if "enum" in old and "enum" in new:
            removed = [value for value in old["enum"] if value not in new["enum"]]
            added = [value for value in new["enum"] if value not in old["enum"]]
            if removed:
                record("enum_narrowed", True, location, f"{location} enum dropped {removed!r}")
            if added:
                record("enum_widened", False, location, f"{location} enum added {added!r}")
        elif "enum" in new:
            record("enum_narrowed", True, location, f"{location} is now restricted to an enum")

        old_properties = _mapping(old.get("properties"))
        new_properties = _mapping(new.get("properties"))
        old_required = set(old.get("required") or ())
        new_required = set(new.get("required") or ())
        for name in sorted(old_properties.keys() | new_properties.keys()):
            field = f"{location}.{name}"
            if name not in new_properties:
                if request:
                    record("request_field_removed", False, field, f"{field} was removed")
                else:
                    record("response_property_removed", True, field, f"{field} was removed")
            elif name not in old_properties:
                if request and name in new_required:
                    record(
                        "required_request_field_added", True, field,
                        f"{field} was added as required",
                    )
                elif request:
                    record("optional_request_field_added", False, field, f"{field} was added")
                else:
                    record("response_property_added", False, field, f"{field} was added")
            else:
                if request and name in new_required and name not in old_required:
                    record(
                        "request_field_became_required", True, field,
                        f"{field} became required",
                    )
                self.compare_schema(
                    record, old_properties[name], new_properties[name], field,
                    request=request, seen=seen,
                )

        if "items" in old and "items" in new:
            self.compare_schema(
                record, old["items"], new["items"], f"{location}[]", request=request, seen=seen
            )


def diff_openapi(base: Mapping, candidate: Mapping) -> DiffResult:
    """Return the changes from OpenAPI document ``base`` to ``candidate``.

    Args:
        base: The current published document, as a mapping.
        candidate: The proposed document, as a mapping.

    Returns:
        A :class:`DiffResult` whose ``changes`` are sorted by path, method,
        location and kind, and whose ``has_breaking_changes`` is ``True``
        when any change would break existing clients.

    Raises:
        TypeError: When a document is not a mapping.
        ValueError: When a ``$ref`` is not local, unresolved or circular.
    """
    for label, document in (("base", base), ("candidate", candidate)):
        if not isinstance(document, Mapping):
            raise TypeError(f"{label} must be a mapping, got {type(document).__name__}")
    return _Comparator(base, candidate).compare()
