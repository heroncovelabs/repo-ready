"""Compare two OpenAPI 3.x documents and classify each change as breaking or not.

Pure standard library.  :func:`diff_openapi` walks the ``paths`` of a base and
a candidate document and reports one :class:`Change` per difference in:

* paths and HTTP methods (removed is breaking, added is not);
* parameters, identified by location (``in``) and name (a parameter that is
  newly required, or that became required, is breaking; a new optional one
  is not);
* request body schemas (a newly required field, a removed enum value or a
  changed type is breaking; a new optional field is not);
* response status codes (removed is breaking, added is not) and response
  schemas (a removed property, a removed enum value or a changed type is
  breaking; an added property is not).

Schemas are compared recursively through ``properties`` and array ``items``
for every media type both documents declare.  Local ``$ref`` pointers such as
``#/components/schemas/User`` are resolved, and a self-referencing schema is
not descended into again while it is already being compared.

Changes are sorted by path, method, location and kind, so the result depends
only on the documents' contents.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

__all__ = ["HTTP_METHODS", "Change", "DiffResult", "diff_openapi"]

#: Keys of an OpenAPI path item that declare operations, in reporting order.
HTTP_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")
_METHOD_ORDER = {method: index for index, method in enumerate(HTTP_METHODS)}


@dataclass(frozen=True)
class Change:
    """One difference between the base and candidate documents.

    ``method`` is the lower-case HTTP method, or ``""`` for path-level
    changes.  ``location`` names what changed inside the operation, such as
    ``parameter query.limit``, ``request application/json $.address.zip`` or
    ``response 200 application/json $.id``; it is ``""`` for path and
    operation changes.
    """

    path: str
    method: str
    location: str
    kind: str
    breaking: bool
    message: str

    def sort_key(self) -> tuple[str, int, str, str]:
        return (self.path, _METHOD_ORDER.get(self.method, -1), self.location, self.kind)


@dataclass(frozen=True)
class DiffResult:
    """All changes between two documents, sorted by :meth:`Change.sort_key`."""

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


class _Differ:
    """Collect the changes of one comparison, resolving ``$ref`` per document."""

    def __init__(self, base: Mapping, candidate: Mapping) -> None:
        self.base = base
        self.candidate = candidate
        self.changes: list[Change] = []
        # Schema pairs currently being compared, so recursive schemas terminate.
        self.active_schemas: set[tuple[int, int]] = set()

    def add(
        self, path: str, method: str, location: str, kind: str, breaking: bool, message: str
    ) -> None:
        self.changes.append(Change(path, method, location, kind, breaking, message))

    @staticmethod
    def resolve(document: Mapping, node: object) -> Mapping:
        """Follow local ``$ref`` pointers from ``node``; non-objects become ``{}``."""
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
        return node if isinstance(node, Mapping) else {}

    def run(self) -> DiffResult:
        old_paths = self.resolve(self.base, self.base.get("paths"))
        new_paths = self.resolve(self.candidate, self.candidate.get("paths"))
        for path in sorted(old_paths.keys() - new_paths.keys()):
            self.add(path, "", "", "path_removed", True, f"path {path} was removed")
        for path in sorted(new_paths.keys() - old_paths.keys()):
            self.add(path, "", "", "path_added", False, f"path {path} was added")
        for path in sorted(old_paths.keys() & new_paths.keys()):
            self.compare_path(
                path,
                self.resolve(self.base, old_paths[path]),
                self.resolve(self.candidate, new_paths[path]),
            )
        return DiffResult(tuple(sorted(self.changes, key=Change.sort_key)))

    def compare_path(self, path: str, old_item: Mapping, new_item: Mapping) -> None:
        for method in HTTP_METHODS:
            route = f"{method.upper()} {path}"
            if method in old_item and method not in new_item:
                self.add(path, method, "", "operation_removed", True, f"{route} was removed")
            elif method in new_item and method not in old_item:
                self.add(path, method, "", "operation_added", False, f"{route} was added")
            elif method in old_item:
                old_operation = self.resolve(self.base, old_item[method])
                new_operation = self.resolve(self.candidate, new_item[method])
                self.compare_parameters(
                    path,
                    method,
                    self.parameters(self.base, old_item, old_operation),
                    self.parameters(self.candidate, new_item, new_operation),
                )
                self.compare_request(path, method, old_operation, new_operation)
                self.compare_responses(path, method, old_operation, new_operation)

    def parameters(
        self, document: Mapping, item: Mapping, operation: Mapping
    ) -> dict[tuple[str, str], bool]:
        """Map each effective parameter's ``(location, name)`` to whether it is required."""
        result: dict[tuple[str, str], bool] = {}
        for declared in (item.get("parameters") or [], operation.get("parameters") or []):
            for entry in declared:
                parameter = self.resolve(document, entry)
                name, location = parameter.get("name"), parameter.get("in")
                if not isinstance(name, str) or not isinstance(location, str):
                    raise ValueError(f"parameter needs string 'name' and 'in': {parameter!r}")
                result[(location, name)] = location == "path" or parameter.get("required") is True
        return result

    def compare_parameters(
        self,
        path: str,
        method: str,
        old: dict[tuple[str, str], bool],
        new: dict[tuple[str, str], bool],
    ) -> None:
        route = f"{method.upper()} {path}"
        for key in sorted(old.keys() | new.keys()):
            location, name = key
            where = f"parameter {location}.{name}"
            if key not in new:
                self.add(
                    path, method, where, "parameter_removed", False,
                    f"{route} no longer accepts {location} parameter {name!r}",
                )
            elif key not in old:
                if new[key]:
                    self.add(
                        path, method, where, "required_parameter_added", True,
                        f"{route} requires new {location} parameter {name!r}",
                    )
                else:
                    self.add(
                        path, method, where, "optional_parameter_added", False,
                        f"{route} accepts new optional {location} parameter {name!r}",
                    )
            elif new[key] and not old[key]:
                self.add(
                    path, method, where, "parameter_became_required", True,
                    f"{route} now requires {location} parameter {name!r}",
                )
            elif old[key] and not new[key]:
                self.add(
                    path, method, where, "parameter_became_optional", False,
                    f"{route} no longer requires {location} parameter {name!r}",
                )

    def compare_request(
        self, path: str, method: str, old_operation: Mapping, new_operation: Mapping
    ) -> None:
        old_content = self.content(self.base, old_operation.get("requestBody"))
        new_content = self.content(self.candidate, new_operation.get("requestBody"))
        for media_type in sorted(old_content.keys() & new_content.keys()):
            self.compare_schema(
                path, method, f"request {media_type}", "$", True,
                old_content[media_type], new_content[media_type],
            )

    def compare_responses(
        self, path: str, method: str, old_operation: Mapping, new_operation: Mapping
    ) -> None:
        route = f"{method.upper()} {path}"
        old_responses = self.resolve(self.base, old_operation.get("responses"))
        new_responses = self.resolve(self.candidate, new_operation.get("responses"))
        old_statuses = {str(status): body for status, body in old_responses.items()}
        new_statuses = {str(status): body for status, body in new_responses.items()}
        for status in sorted(old_statuses.keys() | new_statuses.keys()):
            where = f"response {status}"
            if status not in new_statuses:
                self.add(
                    path, method, where, "response_status_removed", True,
                    f"{route} no longer returns status {status}",
                )
            elif status not in old_statuses:
                self.add(
                    path, method, where, "response_status_added", False,
                    f"{route} may now return status {status}",
                )
            else:
                old_content = self.content(self.base, old_statuses[status])
                new_content = self.content(self.candidate, new_statuses[status])
                for media_type in sorted(old_content.keys() & new_content.keys()):
                    self.compare_schema(
                        path, method, f"{where} {media_type}", "$", False,
                        old_content[media_type], new_content[media_type],
                    )

    def content(self, document: Mapping, body: object) -> dict[str, Mapping]:
        """Map each media type of a request body or response to its schema."""
        content = self.resolve(document, self.resolve(document, body).get("content"))
        return {
            media_type: self.resolve(document, self.resolve(document, entry).get("schema"))
            for media_type, entry in content.items()
        }

    def compare_schema(
        self,
        path: str,
        method: str,
        prefix: str,
        pointer: str,
        is_request: bool,
        old: Mapping,
        new: Mapping,
    ) -> None:
        pair = (id(old), id(new))
        if pair in self.active_schemas:
            return
        self.active_schemas.add(pair)
        try:
            self.compare_schema_fields(path, method, prefix, pointer, is_request, old, new)
        finally:
            self.active_schemas.discard(pair)

    def compare_schema_fields(
        self,
        path: str,
        method: str,
        prefix: str,
        pointer: str,
        is_request: bool,
        old: Mapping,
        new: Mapping,
    ) -> None:
        route = f"{method.upper()} {path}"
        where = f"{prefix} {pointer}"
        side = "request" if is_request else "response"

        old_type, new_type = old.get("type"), new.get("type")
        if old_type is not None and new_type is not None and old_type != new_type:
            self.add(
                path, method, where, "type_changed", True,
                f"{route} {side} field {pointer} changed type from {old_type} to {new_type}",
            )
            return

        if "enum" in old and "enum" in new:
            removed = [value for value in old["enum"] if value not in new["enum"]]
            added = [value for value in new["enum"] if value not in old["enum"]]
            if removed:
                self.add(
                    path, method, where, "enum_narrowed", True,
                    f"{route} {side} field {pointer} no longer allows {removed!r}",
                )
            if added:
                self.add(
                    path, method, where, "enum_widened", False,
                    f"{route} {side} field {pointer} now allows {added!r}",
                )

        old_properties = self.resolve(self.base, old.get("properties"))
        new_properties = self.resolve(self.candidate, new.get("properties"))
        old_required = set(old.get("required") or [])
        new_required = set(new.get("required") or [])
        for name in sorted(old_properties.keys() | new_properties.keys()):
            child = f"{pointer}.{name}"
            child_where = f"{prefix} {child}"
            if name not in new_properties:
                if is_request:
                    self.add(
                        path, method, child_where, "request_field_removed", False,
                        f"{route} request no longer accepts field {child}",
                    )
                else:
                    self.add(
                        path, method, child_where, "response_property_removed", True,
                        f"{route} response no longer returns property {child}",
                    )
            elif name not in old_properties:
                if not is_request:
                    self.add(
                        path, method, child_where, "response_property_added", False,
                        f"{route} response returns new property {child}",
                    )
                elif name in new_required:
                    self.add(
                        path, method, child_where, "required_request_field_added", True,
                        f"{route} request requires new field {child}",
                    )
                else:
                    self.add(
                        path, method, child_where, "optional_request_field_added", False,
                        f"{route} request accepts new optional field {child}",
                    )
            else:
                if is_request and name in new_required and name not in old_required:
                    self.add(
                        path, method, child_where, "request_field_became_required", True,
                        f"{route} request now requires field {child}",
                    )
                self.compare_schema(
                    path, method, prefix, child, is_request,
                    self.resolve(self.base, old_properties[name]),
                    self.resolve(self.candidate, new_properties[name]),
                )

        if "items" in old and "items" in new:
            self.compare_schema(
                path, method, prefix, f"{pointer}[]", is_request,
                self.resolve(self.base, old["items"]),
                self.resolve(self.candidate, new["items"]),
            )


def diff_openapi(base: Mapping, candidate: Mapping) -> DiffResult:
    """Return every change from OpenAPI document ``base`` to ``candidate``.

    Args:
        base: The currently published document, as a mapping.
        candidate: The proposed document, as a mapping.

    Returns:
        A :class:`DiffResult` whose ``changes`` are sorted by path, method,
        location and kind, and whose ``has_breaking_changes`` is the gate
        verdict.

    Raises:
        TypeError: When a document is not a mapping.
        ValueError: When a parameter lacks a string ``name`` or ``in``, or a
            ``$ref`` is not local, is circular or cannot be resolved.
    """
    for label, document in (("base", base), ("candidate", candidate)):
        if not isinstance(document, Mapping):
            raise TypeError(f"{label} must be a mapping, got {type(document).__name__}")
    return _Differ(base, candidate).run()
