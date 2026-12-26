"""Compare two OpenAPI 3.x documents and classify their differences.

Pure standard library.  :func:`compare_openapi` walks a supported subset of
a base and a candidate document -- paths, HTTP methods, parameters, JSON
request body schemas and response status codes with their schemas -- and
returns a :class:`DiffResult` holding one :class:`ChangeRecord` per
difference plus a ``has_breaking_changes`` gate verdict.

Breaking changes:

``endpoint_removed``
    A path of the base document is missing from the candidate.  Its
    operations are not reported separately.
``operation_removed``
    An HTTP method of a kept path is missing from the candidate.
``required_parameter_added``
    A parameter that is required now and was not before: a new required
    parameter or an optional one that became required.
``required_request_field_added``
    A request schema property that is required now and was not before.
``enum_narrowed``
    An ``enum`` of a request or response schema lost values.
``response_status_removed``
    A response status code of a kept operation is missing.
``response_property_removed``
    A property of a response schema is missing.

Non-breaking changes:

``endpoint_added``, ``operation_added``, ``optional_parameter_added``,
``optional_request_field_added``, ``enum_widened``,
``response_status_added`` and ``response_property_added``.

Schemas are compared recursively through ``properties`` and array
``items``; local ``$ref`` pointers are resolved.  Each record's ``location``
names where the change is, e.g. ``requestBody.application/json.address.zip``
or ``responses.200.application/json.items[].id``.  Records are sorted by
path, method, location and kind, so the result depends only on the
documents' contents.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

__all__ = [
    "BREAKING",
    "HTTP_METHODS",
    "NON_BREAKING",
    "ChangeRecord",
    "DiffResult",
    "compare_openapi",
]

BREAKING = "breaking"
NON_BREAKING = "non_breaking"

#: Keys of an OpenAPI path item that declare operations.
HTTP_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")


@dataclass(frozen=True)
class ChangeRecord:
    """One difference between the base and the candidate document.

    ``method`` is the lower-case HTTP method, ``None`` for path-level
    changes.  ``location`` is empty for endpoint and operation changes.
    """

    severity: str
    kind: str
    path: str
    method: str | None
    location: str
    message: str

    @property
    def breaking(self) -> bool:
        return self.severity == BREAKING


@dataclass(frozen=True)
class DiffResult:
    """The sorted change records and the gate verdict derived from them."""

    changes: tuple[ChangeRecord, ...]

    @property
    def has_breaking_changes(self) -> bool:
        return any(change.breaking for change in self.changes)


def _resolve(document: Mapping, node: object) -> tuple[object, str | None]:
    """Follow a local ``$ref`` from ``node``; return the target and the ref."""
    ref = None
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


def _mapping(value: object) -> Mapping:
    return value if isinstance(value, Mapping) else {}


class _Comparer:
    def __init__(self, base: Mapping, candidate: Mapping) -> None:
        if not isinstance(base, Mapping) or not isinstance(candidate, Mapping):
            raise TypeError("base and candidate must be mappings")
        self.base = base
        self.candidate = candidate
        self.changes: list[ChangeRecord] = []

    def record(
        self,
        severity: str,
        kind: str,
        path: str,
        method: str | None,
        location: str,
        message: str,
    ) -> None:
        self.changes.append(ChangeRecord(severity, kind, path, method, location, message))

    def run(self) -> DiffResult:
        old_paths = _mapping(self.base.get("paths"))
        new_paths = _mapping(self.candidate.get("paths"))
        for path in old_paths.keys() - new_paths.keys():
            self.record(BREAKING, "endpoint_removed", path, None, "", f"path {path} was removed")
        for path in new_paths.keys() - old_paths.keys():
            self.record(NON_BREAKING, "endpoint_added", path, None, "", f"path {path} was added")
        for path in old_paths.keys() & new_paths.keys():
            self.compare_path(path, _mapping(old_paths[path]), _mapping(new_paths[path]))
        changes = sorted(
            self.changes,
            key=lambda change: (change.path, change.method or "", change.location, change.kind),
        )
        return DiffResult(tuple(changes))

    def compare_path(self, path: str, old_item: Mapping, new_item: Mapping) -> None:
        for method in HTTP_METHODS:
            old_operation, new_operation = old_item.get(method), new_item.get(method)
            route = f"{method.upper()} {path}"
            if old_operation is None and new_operation is None:
                continue
            if new_operation is None:
                self.record(
                    BREAKING, "operation_removed", path, method, "",
                    f"operation {route} was removed",
                )
            elif old_operation is None:
                self.record(
                    NON_BREAKING, "operation_added", path, method, "",
                    f"operation {route} was added",
                )
            else:
                old_operation, new_operation = _mapping(old_operation), _mapping(new_operation)
                self.compare_parameters(
                    path, method,
                    self.parameters(self.base, old_item, old_operation),
                    self.parameters(self.candidate, new_item, new_operation),
                )
                self.compare_request(path, method, old_operation, new_operation)
                self.compare_responses(path, method, old_operation, new_operation)

    @staticmethod
    def parameters(
        document: Mapping, item: Mapping, operation: Mapping
    ) -> dict[tuple[str, str], bool]:
        """Map each effective parameter's ``(location, name)`` to whether it is required."""
        result: dict[tuple[str, str], bool] = {}
        for declared in (item.get("parameters"), operation.get("parameters")):
            for entry in declared or ():
                parameter = _mapping(_resolve(document, entry)[0])
                name, location = parameter.get("name"), parameter.get("in")
                if isinstance(name, str) and isinstance(location, str):
                    required = location == "path" or parameter.get("required") is True
                    result[(location, name)] = required
        return result

    def compare_parameters(
        self,
        path: str,
        method: str,
        old: dict[tuple[str, str], bool],
        new: dict[tuple[str, str], bool],
    ) -> None:
        route = f"{method.upper()} {path}"
        for (location, name), required in new.items():
            where = f"parameters.{location}.{name}"
            if required and not old.get((location, name), False):
                self.record(
                    BREAKING, "required_parameter_added", path, method, where,
                    f"operation {route} now requires {location} parameter {name!r}",
                )
            elif not required and (location, name) not in old:
                self.record(
                    NON_BREAKING, "optional_parameter_added", path, method, where,
                    f"operation {route} accepts new optional {location} parameter {name!r}",
                )

    def compare_request(
        self, path: str, method: str, old_operation: Mapping, new_operation: Mapping
    ) -> None:
        old_body = _mapping(_resolve(self.base, old_operation.get("requestBody"))[0])
        new_body = _mapping(_resolve(self.candidate, new_operation.get("requestBody"))[0])
        self.compare_content(
            path, method, "requestBody", True,
            _mapping(old_body.get("content")), _mapping(new_body.get("content")),
        )

    def compare_responses(
        self, path: str, method: str, old_operation: Mapping, new_operation: Mapping
    ) -> None:
        route = f"{method.upper()} {path}"
        old_responses = _mapping(old_operation.get("responses"))
        new_responses = _mapping(new_operation.get("responses"))
        for status in old_responses.keys() - new_responses.keys():
            self.record(
                BREAKING, "response_status_removed", path, method, f"responses.{status}",
                f"operation {route} no longer returns status {status}",
            )
        for status in new_responses.keys() - old_responses.keys():
            self.record(
                NON_BREAKING, "response_status_added", path, method, f"responses.{status}",
                f"operation {route} may now return status {status}",
            )
        for status in old_responses.keys() & new_responses.keys():
            old_response = _mapping(_resolve(self.base, old_responses[status])[0])
            new_response = _mapping(_resolve(self.candidate, new_responses[status])[0])
            self.compare_content(
                path, method, f"responses.{status}", False,
                _mapping(old_response.get("content")), _mapping(new_response.get("content")),
            )

    def compare_content(
        self,
        path: str,
        method: str,
        prefix: str,
        is_request: bool,
        old_content: Mapping,
        new_content: Mapping,
    ) -> None:
        for media_type in old_content.keys() & new_content.keys():
            self.compare_schema(
                path, method, f"{prefix}.{media_type}", is_request,
                _mapping(old_content[media_type]).get("schema"),
                _mapping(new_content[media_type]).get("schema"),
                frozenset(),
            )

    def compare_schema(
        self,
        path: str,
        method: str,
        location: str,
        is_request: bool,
        old_node: object,
        new_node: object,
        visited: frozenset[tuple[str | None, str | None]],
    ) -> None:
        old_schema, old_ref = _resolve(self.base, old_node)
        new_schema, new_ref = _resolve(self.candidate, new_node)
        if old_ref is not None or new_ref is not None:
            if (old_ref, new_ref) in visited:
                return
            visited = visited | {(old_ref, new_ref)}
        old_schema, new_schema = _mapping(old_schema), _mapping(new_schema)

        self.compare_enum(path, method, location, old_schema, new_schema)
        if is_request:
            self.compare_request_fields(path, method, location, old_schema, new_schema)
        else:
            self.compare_response_fields(path, method, location, old_schema, new_schema)

        old_properties = _mapping(old_schema.get("properties"))
        new_properties = _mapping(new_schema.get("properties"))
        for name in old_properties.keys() & new_properties.keys():
            self.compare_schema(
                path, method, f"{location}.{name}", is_request,
                old_properties[name], new_properties[name], visited,
            )
        if "items" in old_schema and "items" in new_schema:
            self.compare_schema(
                path, method, f"{location}[]", is_request,
                old_schema["items"], new_schema["items"], visited,
            )

    def compare_enum(
        self, path: str, method: str, location: str, old_schema: Mapping, new_schema: Mapping
    ) -> None:
        old_enum, new_enum = old_schema.get("enum"), new_schema.get("enum")
        if not isinstance(old_enum, list) or not isinstance(new_enum, list):
            return
        removed = [value for value in old_enum if value not in new_enum]
        added = [value for value in new_enum if value not in old_enum]
        if removed:
            self.record(
                BREAKING, "enum_narrowed", path, method, location,
                f"{location} no longer allows {sorted(map(repr, removed))}",
            )
        if added:
            self.record(
                NON_BREAKING, "enum_widened", path, method, location,
                f"{location} now also allows {sorted(map(repr, added))}",
            )

    def compare_request_fields(
        self, path: str, method: str, location: str, old_schema: Mapping, new_schema: Mapping
    ) -> None:
        old_properties = _mapping(old_schema.get("properties"))
        old_required = set(old_schema.get("required") or ())
        new_required = set(new_schema.get("required") or ())
        for name in _mapping(new_schema.get("properties")):
            where = f"{location}.{name}"
            if name in new_required and name not in old_required:
                self.record(
                    BREAKING, "required_request_field_added", path, method, where,
                    f"request field {where} is now required",
                )
            elif name not in old_properties and name not in new_required:
                self.record(
                    NON_BREAKING, "optional_request_field_added", path, method, where,
                    f"optional request field {where} was added",
                )

    def compare_response_fields(
        self, path: str, method: str, location: str, old_schema: Mapping, new_schema: Mapping
    ) -> None:
        old_properties = _mapping(old_schema.get("properties"))
        new_properties = _mapping(new_schema.get("properties"))
        for name in old_properties.keys() - new_properties.keys():
            self.record(
                BREAKING, "response_property_removed", path, method, f"{location}.{name}",
                f"response property {location}.{name} was removed",
            )
        for name in new_properties.keys() - old_properties.keys():
            self.record(
                NON_BREAKING, "response_property_added", path, method, f"{location}.{name}",
                f"response property {location}.{name} was added",
            )


def compare_openapi(base: Mapping, candidate: Mapping) -> DiffResult:
    """Compare OpenAPI document ``base`` with ``candidate``.

    Args:
        base: The current document, as a mapping such as :func:`json.loads` returns.
        candidate: The proposed document.

    Returns:
        A :class:`DiffResult` whose ``changes`` are sorted by path, method,
        location and kind, and whose ``has_breaking_changes`` is true when
        any change is breaking.

    Raises:
        TypeError: When a document is not a mapping.
        ValueError: When a ``$ref`` is not local, is circular or cannot be resolved.
    """
    return _Comparer(base, candidate).run()
