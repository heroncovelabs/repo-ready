"""Compare two OpenAPI 3.x documents and classify each change as breaking or not.

Pure standard library.  :func:`diff_openapi` walks a subset of the spec in a
``base`` and a ``candidate`` document (both mappings, as returned by
:func:`json.loads`) and reports one :class:`ApiChange` per difference:

* endpoints (``paths`` keys) and their HTTP methods;
* parameters, keyed by location (``in``) and name, path-level ones overridden
  by the operation's own; path parameters are always required;
* request body schemas, per media type, recursing into ``properties`` and
  ``items``;
* response status codes and their schemas, per media type, likewise.

Breaking changes are removed endpoints, operations, response status codes and
media types; newly required parameters, request bodies and request fields;
changed schema types; narrowed enums; and removed (or no longer required)
response properties.  Additive optional parameters and fields, new endpoints,
operations and status codes, widened enums and removed request fields or
parameters are non-breaking.

Local ``$ref`` pointers (``#/components/...``) are resolved; a recursive schema
is compared once per pair of references.  Changes are sorted by path, method
in :data:`HTTP_METHODS` order, location, kind and message, so the result
depends only on the documents' contents.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

__all__ = ["HTTP_METHODS", "ApiChange", "OpenApiDiff", "diff_openapi"]

#: Keys of an OpenAPI path item that declare operations.
HTTP_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")
_METHOD_ORDER = {method: index for index, method in enumerate(HTTP_METHODS)}


@dataclass(frozen=True)
class ApiChange:
    """One difference between the base and candidate documents.

    ``method`` is the lower-case HTTP method, ``None`` for endpoint changes.
    ``location`` names the parameter, request or response element changed,
    for example ``"parameter query.limit"`` or
    ``"response 200 application/json $.items[].id"``; it is empty for
    endpoint and operation changes.
    """

    path: str
    method: str | None
    location: str
    kind: str
    breaking: bool
    message: str


@dataclass(frozen=True)
class OpenApiDiff:
    """The sorted changes between two documents and the gate verdict."""

    changes: tuple[ApiChange, ...]

    @property
    def breaking_changes(self) -> tuple[ApiChange, ...]:
        return tuple(change for change in self.changes if change.breaking)

    @property
    def non_breaking_changes(self) -> tuple[ApiChange, ...]:
        return tuple(change for change in self.changes if not change.breaking)

    @property
    def has_breaking_changes(self) -> bool:
        return any(change.breaking for change in self.changes)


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


def _ref(node: object) -> str | None:
    return node.get("$ref") if isinstance(node, Mapping) else None


def _parameters(document: Mapping, declared: object) -> dict[tuple[str, str], bool]:
    """Map each parameter's ``(location, name)`` to whether it is required."""
    result: dict[tuple[str, str], bool] = {}
    for entry in declared if isinstance(declared, list) else ():
        parameter = _resolve(document, entry)
        location, name = parameter.get("in"), parameter.get("name")
        if isinstance(location, str) and isinstance(name, str):
            result[(location, name)] = location == "path" or parameter.get("required") is True
    return result


def _sort_key(change: ApiChange) -> tuple:
    method_order = -1 if change.method is None else _METHOD_ORDER.get(change.method, len(HTTP_METHODS))
    return (change.path, method_order, change.location, change.kind, change.message)


class _Differ:
    def __init__(self, base: Mapping, candidate: Mapping) -> None:
        self.base = base
        self.candidate = candidate
        self.changes: list[ApiChange] = []

    def add(
        self, path: str, method: str | None, location: str, kind: str, breaking: bool, message: str
    ) -> None:
        self.changes.append(ApiChange(path, method, location, kind, breaking, message))

    def paths(self) -> None:
        old_paths = _mapping(self.base.get("paths"))
        new_paths = _mapping(self.candidate.get("paths"))
        for path in sorted(old_paths.keys() - new_paths.keys()):
            self.add(path, None, "", "endpoint_removed", True, f"endpoint {path} was removed")
        for path in sorted(new_paths.keys() - old_paths.keys()):
            self.add(path, None, "", "endpoint_added", False, f"endpoint {path} was added")
        for path in sorted(old_paths.keys() & new_paths.keys()):
            self.path_item(path, _mapping(old_paths[path]), _mapping(new_paths[path]))

    def path_item(self, path: str, old_item: Mapping, new_item: Mapping) -> None:
        for method in HTTP_METHODS:
            old_operation, new_operation = old_item.get(method), new_item.get(method)
            route = f"{method.upper()} {path}"
            if old_operation is None and new_operation is None:
                continue
            if new_operation is None:
                self.add(path, method, "", "operation_removed", True, f"operation {route} was removed")
            elif old_operation is None:
                self.add(path, method, "", "operation_added", False, f"operation {route} was added")
            else:
                old_parameters = {
                    **_parameters(self.base, old_item.get("parameters")),
                    **_parameters(self.base, _mapping(old_operation).get("parameters")),
                }
                new_parameters = {
                    **_parameters(self.candidate, new_item.get("parameters")),
                    **_parameters(self.candidate, _mapping(new_operation).get("parameters")),
                }
                self.parameters(path, method, old_parameters, new_parameters)
                self.request_body(path, method, _mapping(old_operation), _mapping(new_operation))
                self.responses(path, method, _mapping(old_operation), _mapping(new_operation))

    def parameters(
        self,
        path: str,
        method: str,
        old: dict[tuple[str, str], bool],
        new: dict[tuple[str, str], bool],
    ) -> None:
        for location, name in sorted(old.keys() - new.keys()):
            self.add(
                path, method, f"parameter {location}.{name}", "parameter_removed", False,
                f"{location} parameter {name!r} was removed",
            )
        for key, required in sorted(new.items()):
            location, name = key
            where = f"parameter {location}.{name}"
            if key not in old:
                if required:
                    self.add(
                        path, method, where, "required_parameter_added", True,
                        f"new {location} parameter {name!r} is required",
                    )
                else:
                    self.add(
                        path, method, where, "optional_parameter_added", False,
                        f"optional {location} parameter {name!r} was added",
                    )
            elif required and not old[key]:
                self.add(
                    path, method, where, "parameter_became_required", True,
                    f"{location} parameter {name!r} is now required",
                )

    def request_body(self, path: str, method: str, old_operation: Mapping, new_operation: Mapping) -> None:
        old_body = _resolve(self.base, old_operation.get("requestBody"))
        new_body = _resolve(self.candidate, new_operation.get("requestBody"))
        if new_body.get("required") is True and old_body.get("required") is not True:
            self.add(path, method, "request", "request_body_became_required", True, "request body is now required")
        old_content, new_content = _mapping(old_body.get("content")), _mapping(new_body.get("content"))
        for media in sorted(old_content.keys() - new_content.keys()):
            self.add(
                path, method, f"request {media}", "request_media_type_removed", True,
                f"request media type {media} was removed",
            )
        for media in sorted(new_content.keys() - old_content.keys()):
            self.add(
                path, method, f"request {media}", "request_media_type_added", False,
                f"request media type {media} was added",
            )
        for media in sorted(old_content.keys() & new_content.keys()):
            self.schema(
                path, method, f"request {media}", "$", "request",
                _mapping(old_content[media]).get("schema"), _mapping(new_content[media]).get("schema"),
                frozenset(),
            )

    def responses(self, path: str, method: str, old_operation: Mapping, new_operation: Mapping) -> None:
        old_responses = {str(code): value for code, value in _mapping(old_operation.get("responses")).items()}
        new_responses = {str(code): value for code, value in _mapping(new_operation.get("responses")).items()}
        for code in sorted(old_responses.keys() - new_responses.keys()):
            self.add(
                path, method, f"response {code}", "response_status_removed", True,
                f"response status {code} was removed",
            )
        for code in sorted(new_responses.keys() - old_responses.keys()):
            self.add(
                path, method, f"response {code}", "response_status_added", False,
                f"response status {code} was added",
            )
        for code in sorted(old_responses.keys() & new_responses.keys()):
            old_content = _mapping(_resolve(self.base, old_responses[code]).get("content"))
            new_content = _mapping(_resolve(self.candidate, new_responses[code]).get("content"))
            for media in sorted(old_content.keys() - new_content.keys()):
                self.add(
                    path, method, f"response {code} {media}", "response_media_type_removed", True,
                    f"response {code} media type {media} was removed",
                )
            for media in sorted(new_content.keys() - old_content.keys()):
                self.add(
                    path, method, f"response {code} {media}", "response_media_type_added", False,
                    f"response {code} media type {media} was added",
                )
            for media in sorted(old_content.keys() & new_content.keys()):
                self.schema(
                    path, method, f"response {code} {media}", "$", "response",
                    _mapping(old_content[media]).get("schema"), _mapping(new_content[media]).get("schema"),
                    frozenset(),
                )

    def schema(
        self,
        path: str,
        method: str,
        prefix: str,
        pointer: str,
        direction: str,
        old_node: object,
        new_node: object,
        visiting: frozenset[tuple[str | None, str | None]],
    ) -> None:
        """Compare two schemas; ``direction`` is ``"request"`` or ``"response"``."""
        refs = (_ref(old_node), _ref(new_node))
        if refs != (None, None):
            if refs in visiting:
                return
            visiting = visiting | {refs}
        old, new = _resolve(self.base, old_node), _resolve(self.candidate, new_node)
        where = f"{prefix} {pointer}"

        old_type, new_type = old.get("type"), new.get("type")
        if old_type is not None and new_type is not None and old_type != new_type:
            self.add(
                path, method, where, "type_changed", True,
                f"{direction} {pointer} type changed from {old_type!r} to {new_type!r}",
            )
            return

        old_enum, new_enum = old.get("enum"), new.get("enum")
        if isinstance(new_enum, list):
            if not isinstance(old_enum, list):
                self.add(path, method, where, "enum_narrowed", True, f"{direction} {pointer} is now restricted to an enum")
            elif removed := [value for value in old_enum if value not in new_enum]:
                self.add(
                    path, method, where, "enum_narrowed", True,
                    f"{direction} {pointer} enum no longer allows {removed!r}",
                )
        if isinstance(old_enum, list) and (
            not isinstance(new_enum, list) or any(value not in old_enum for value in new_enum)
        ):
            self.add(path, method, where, "enum_widened", False, f"{direction} {pointer} enum allows more values")

        old_properties, new_properties = _mapping(old.get("properties")), _mapping(new.get("properties"))
        old_required, new_required = set(old.get("required") or ()), set(new.get("required") or ())
        if direction == "request":
            self.request_fields(path, method, prefix, pointer, old_properties, new_properties, old_required, new_required)
        else:
            self.response_properties(path, method, prefix, pointer, old_properties, new_properties, old_required, new_required)

        for name in sorted(old_properties.keys() & new_properties.keys()):
            self.schema(
                path, method, prefix, f"{pointer}.{name}", direction,
                old_properties[name], new_properties[name], visiting,
            )
        if "items" in old and "items" in new:
            self.schema(path, method, prefix, f"{pointer}[]", direction, old["items"], new["items"], visiting)

    def request_fields(
        self,
        path: str,
        method: str,
        prefix: str,
        pointer: str,
        old_properties: Mapping,
        new_properties: Mapping,
        old_required: set,
        new_required: set,
    ) -> None:
        for name in sorted(new_required - old_required):
            field = f"{pointer}.{name}"
            if name in old_properties:
                self.add(
                    path, method, f"{prefix} {field}", "request_field_became_required", True,
                    f"request field {field} is now required",
                )
            else:
                self.add(
                    path, method, f"{prefix} {field}", "required_request_field_added", True,
                    f"new request field {field} is required",
                )
        for name in sorted(new_properties.keys() - old_properties.keys() - new_required):
            field = f"{pointer}.{name}"
            self.add(
                path, method, f"{prefix} {field}", "optional_request_field_added", False,
                f"optional request field {field} was added",
            )
        for name in sorted(old_properties.keys() - new_properties.keys()):
            field = f"{pointer}.{name}"
            self.add(
                path, method, f"{prefix} {field}", "request_field_removed", False,
                f"request field {field} was removed",
            )

    def response_properties(
        self,
        path: str,
        method: str,
        prefix: str,
        pointer: str,
        old_properties: Mapping,
        new_properties: Mapping,
        old_required: set,
        new_required: set,
    ) -> None:
        for name in sorted(old_properties.keys() - new_properties.keys()):
            field = f"{pointer}.{name}"
            self.add(
                path, method, f"{prefix} {field}", "response_property_removed", True,
                f"response property {field} was removed",
            )
        for name in sorted((old_required - new_required) & new_properties.keys()):
            field = f"{pointer}.{name}"
            self.add(
                path, method, f"{prefix} {field}", "response_property_became_optional", True,
                f"response property {field} is no longer required",
            )
        for name in sorted(new_properties.keys() - old_properties.keys()):
            field = f"{pointer}.{name}"
            self.add(
                path, method, f"{prefix} {field}", "response_property_added", False,
                f"response property {field} was added",
            )


def diff_openapi(base: Mapping, candidate: Mapping) -> OpenApiDiff:
    """Return the changes from OpenAPI document ``base`` to ``candidate``.

    Args:
        base: The current, published document.
        candidate: The proposed document.

    Returns:
        The changes, sorted by path, method, location, kind and message; its
        ``has_breaking_changes`` is the gate verdict.

    Raises:
        TypeError: When a document is not a mapping.
        ValueError: When a ``$ref`` is not local, circular or unresolved.
    """
    for label, document in (("base", base), ("candidate", candidate)):
        if not isinstance(document, Mapping):
            raise TypeError(f"{label} must be a mapping, got {type(document).__name__}")
    differ = _Differ(base, candidate)
    differ.paths()
    return OpenApiDiff(tuple(sorted(differ.changes, key=_sort_key)))
