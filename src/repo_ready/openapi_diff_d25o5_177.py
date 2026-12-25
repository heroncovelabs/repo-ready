"""Compare two OpenAPI 3.x documents and classify each change as breaking or not.

Pure standard library.  :func:`diff_openapi` walks a subset of an OpenAPI 3.x
document -- paths, HTTP methods, parameters, JSON-like request body schemas and
response status codes with their schemas -- and returns an
:class:`OpenApiDiffResult` holding one :class:`ApiChange` per difference plus
a ``has_breaking_changes`` gate verdict.

Breaking changes (they can make an existing client fail):

* a path or an operation was removed;
* a required parameter was added, or an optional one became required;
* a request body became required;
* a request field was added as required, or an optional one became required;
* an enum accepted in a request (body field or parameter) lost values;
* an enum returned in a response gained values;
* a schema ``type`` changed;
* a response status code, a media type or a response property was removed.

Non-breaking changes: added paths, operations, optional parameters, optional
request fields, response status codes, media types and response properties;
removed parameters and request fields; widened request enums and narrowed
response enums.

Schemas are compared recursively through ``properties`` and array ``items``;
local ``$ref`` pointers (``#/components/...``) are resolved and recursive
schemas are visited once.  Change records are sorted by path, method in
:data:`HTTP_METHODS` order, location, kind and detail, so the result depends
only on the documents' contents.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass

__all__ = [
    "BREAKING",
    "HTTP_METHODS",
    "NON_BREAKING",
    "ApiChange",
    "OpenApiDiffResult",
    "diff_openapi",
]

BREAKING = "breaking"
NON_BREAKING = "non_breaking"

#: Keys of an OpenAPI path item that declare operations.
HTTP_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")
_METHOD_ORDER = {method: index for index, method in enumerate(HTTP_METHODS)}

_REQUEST = "request"
_RESPONSE = "response"
_EMPTY: Mapping = {}


@dataclass(frozen=True)
class ApiChange:
    """One difference between two OpenAPI documents.

    ``method`` is the lower-case HTTP method, ``None`` for path-level changes.
    ``location`` names the changed element inside the operation, for example
    ``parameter[query:limit]``, ``request[application/json].address.zip`` or
    ``response[200][application/json].items[].id``; it is ``""`` for path and
    operation changes.
    """

    kind: str
    severity: str
    path: str
    method: str | None
    location: str
    detail: str

    @property
    def is_breaking(self) -> bool:
        return self.severity == BREAKING

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class OpenApiDiffResult:
    """The sorted changes between two documents and the gate verdict."""

    changes: tuple[ApiChange, ...]
    has_breaking_changes: bool

    @property
    def breaking_changes(self) -> tuple[ApiChange, ...]:
        return tuple(change for change in self.changes if change.is_breaking)

    def to_dict(self) -> dict[str, object]:
        return {
            "has_breaking_changes": self.has_breaking_changes,
            "changes": [change.to_dict() for change in self.changes],
        }


def _mapping(node: object) -> Mapping:
    return node if isinstance(node, Mapping) else _EMPTY


def _sort_key(change: ApiChange) -> tuple:
    return (
        change.path,
        -1 if change.method is None else _METHOD_ORDER[change.method],
        change.location,
        change.kind,
        change.detail,
    )


class _Differ:
    def __init__(self, base: Mapping, candidate: Mapping) -> None:
        self.base = base
        self.candidate = candidate
        self.changes: list[ApiChange] = []
        self.path = ""
        self.method: str | None = None

    def add(self, kind: str, severity: str, location: str, detail: str) -> None:
        self.changes.append(
            ApiChange(kind, severity, self.path, self.method, location, detail)
        )

    def resolve(self, document: Mapping, node: object) -> Mapping:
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

    def run(self) -> None:
        old_paths = _mapping(self.base.get("paths"))
        new_paths = _mapping(self.candidate.get("paths"))
        for path in sorted(old_paths.keys() | new_paths.keys()):
            self.path, self.method = path, None
            if path not in new_paths:
                self.add("path_removed", BREAKING, "", f"path {path} was removed")
            elif path not in old_paths:
                self.add("path_added", NON_BREAKING, "", f"path {path} was added")
            else:
                self.diff_path_item(_mapping(old_paths[path]), _mapping(new_paths[path]))

    def diff_path_item(self, old_item: Mapping, new_item: Mapping) -> None:
        for method in HTTP_METHODS:
            if method not in old_item and method not in new_item:
                continue
            self.method = method
            route = f"{method.upper()} {self.path}"
            if method not in new_item:
                self.add("operation_removed", BREAKING, "", f"operation {route} was removed")
            elif method not in old_item:
                self.add("operation_added", NON_BREAKING, "", f"operation {route} was added")
            else:
                old_operation = _mapping(old_item[method])
                new_operation = _mapping(new_item[method])
                self.diff_parameters(
                    self.parameters(self.base, old_item, old_operation),
                    self.parameters(self.candidate, new_item, new_operation),
                )
                self.diff_request_body(old_operation, new_operation)
                self.diff_responses(old_operation, new_operation)

    def parameters(
        self, document: Mapping, item: Mapping, operation: Mapping
    ) -> dict[tuple[str, str], Mapping]:
        """Map ``(location, name)`` to the effective parameters of an operation."""
        result: dict[tuple[str, str], Mapping] = {}
        for declared in (item.get("parameters"), operation.get("parameters")):
            for entry in declared if isinstance(declared, list) else ():
                parameter = self.resolve(document, entry)
                name, location = parameter.get("name"), parameter.get("in")
                if isinstance(name, str) and isinstance(location, str):
                    result[(location, name)] = parameter
        return result

    def diff_parameters(
        self,
        old_parameters: dict[tuple[str, str], Mapping],
        new_parameters: dict[tuple[str, str], Mapping],
    ) -> None:
        for key in sorted(old_parameters.keys() | new_parameters.keys()):
            location, name = key
            where = f"parameter[{location}:{name}]"
            label = f"{location} parameter {name!r}"
            if key not in new_parameters:
                self.add("parameter_removed", NON_BREAKING, where, f"{label} was removed")
                continue
            new_required = _is_required(new_parameters[key])
            if key not in old_parameters:
                if new_required:
                    self.add("required_parameter_added", BREAKING, where,
                             f"required {label} was added")
                else:
                    self.add("optional_parameter_added", NON_BREAKING, where,
                             f"optional {label} was added")
                continue
            if new_required and not _is_required(old_parameters[key]):
                self.add("parameter_became_required", BREAKING, where,
                         f"{label} became required")
            self.diff_schema(
                old_parameters[key].get("schema"), new_parameters[key].get("schema"),
                where, _REQUEST, frozenset(),
            )

    def diff_request_body(self, old_operation: Mapping, new_operation: Mapping) -> None:
        old_body = self.resolve(self.base, old_operation.get("requestBody"))
        new_body = self.resolve(self.candidate, new_operation.get("requestBody"))
        if new_body.get("required") is True and old_body.get("required") is not True:
            self.add("request_body_became_required", BREAKING, "request",
                     "request body became required")
        self.diff_content(old_body, new_body, "request", _REQUEST)

    def diff_responses(self, old_operation: Mapping, new_operation: Mapping) -> None:
        old_responses = _mapping(old_operation.get("responses"))
        new_responses = _mapping(new_operation.get("responses"))
        for status in sorted(map(str, old_responses.keys() | new_responses.keys())):
            where = f"response[{status}]"
            if status not in new_responses:
                self.add("response_status_removed", BREAKING, where,
                         f"response status {status} was removed")
            elif status not in old_responses:
                self.add("response_status_added", NON_BREAKING, where,
                         f"response status {status} was added")
            else:
                self.diff_content(
                    self.resolve(self.base, old_responses[status]),
                    self.resolve(self.candidate, new_responses[status]),
                    where, _RESPONSE,
                )

    def diff_content(self, old: Mapping, new: Mapping, where: str, direction: str) -> None:
        old_content = _mapping(old.get("content"))
        new_content = _mapping(new.get("content"))
        for media_type in sorted(old_content.keys() | new_content.keys()):
            location = f"{where}[{media_type}]"
            if media_type not in new_content:
                self.add("media_type_removed", BREAKING, location,
                         f"media type {media_type} was removed")
            elif media_type not in old_content:
                self.add("media_type_added", NON_BREAKING, location,
                         f"media type {media_type} was added")
            else:
                self.diff_schema(
                    _mapping(old_content[media_type]).get("schema"),
                    _mapping(new_content[media_type]).get("schema"),
                    location, direction, frozenset(),
                )

    def diff_schema(
        self, old_node: object, new_node: object, location: str, direction: str,
        visited: frozenset,
    ) -> None:
        refs = (_mapping(old_node).get("$ref"), _mapping(new_node).get("$ref"))
        if refs != (None, None):
            if refs in visited:
                return
            visited = visited | {refs}
        old = self.resolve(self.base, old_node)
        new = self.resolve(self.candidate, new_node)

        old_type, new_type = old.get("type"), new.get("type")
        if old_type is not None and new_type is not None and old_type != new_type:
            self.add("type_changed", BREAKING, location,
                     f"type changed from {old_type!r} to {new_type!r}")
            return

        self.diff_enum(old.get("enum"), new.get("enum"), location, direction)
        self.diff_properties(old, new, location, direction, visited)
        if "items" in old and "items" in new:
            self.diff_schema(old["items"], new["items"], f"{location}[]", direction, visited)

    def diff_enum(self, old_enum: object, new_enum: object, location: str, direction: str) -> None:
        """Report lost and gained enum values; a missing enum allows any value."""
        old_is_enum, new_is_enum = isinstance(old_enum, list), isinstance(new_enum, list)
        if old_is_enum and new_is_enum:
            removed_values = [value for value in old_enum if value not in new_enum]
            added_values = [value for value in new_enum if value not in old_enum]
            removed, added = repr(removed_values), repr(added_values)
            narrowed, widened = bool(removed_values), bool(added_values)
        elif new_is_enum:
            removed, narrowed, widened = "values outside the new enum", True, False
        elif old_is_enum:
            added, narrowed, widened = "values outside the old enum", False, True
        else:
            return
        if narrowed:
            severity = BREAKING if direction == _REQUEST else NON_BREAKING
            self.add("enum_narrowed", severity, location, f"enum no longer allows {removed}")
        if widened:
            severity = BREAKING if direction == _RESPONSE else NON_BREAKING
            self.add("enum_widened", severity, location, f"enum now allows {added}")

    def diff_properties(
        self, old: Mapping, new: Mapping, location: str, direction: str, visited: frozenset
    ) -> None:
        old_properties = _mapping(old.get("properties"))
        new_properties = _mapping(new.get("properties"))
        old_required = _required_fields(old)
        new_required = _required_fields(new)
        for name in sorted(old_properties.keys() | new_properties.keys()):
            child = f"{location}.{name}"
            if direction == _RESPONSE:
                if name not in new_properties:
                    self.add("response_property_removed", BREAKING, child,
                             f"response property {name!r} was removed")
                elif name not in old_properties:
                    self.add("response_property_added", NON_BREAKING, child,
                             f"response property {name!r} was added")
                else:
                    self.diff_schema(old_properties[name], new_properties[name],
                                     child, direction, visited)
                continue
            if name not in new_properties:
                self.add("request_field_removed", NON_BREAKING, child,
                         f"request field {name!r} was removed")
            elif name not in old_properties:
                if name in new_required:
                    self.add("required_request_field_added", BREAKING, child,
                             f"required request field {name!r} was added")
                else:
                    self.add("optional_request_field_added", NON_BREAKING, child,
                             f"optional request field {name!r} was added")
            else:
                if name in new_required and name not in old_required:
                    self.add("request_field_became_required", BREAKING, child,
                             f"request field {name!r} became required")
                self.diff_schema(old_properties[name], new_properties[name],
                                 child, direction, visited)


def _is_required(parameter: Mapping) -> bool:
    return parameter.get("in") == "path" or parameter.get("required") is True


def _required_fields(schema: Mapping) -> set[str]:
    required = schema.get("required")
    if not isinstance(required, list):
        return set()
    return {name for name in required if isinstance(name, str)}


def diff_openapi(base: Mapping, candidate: Mapping) -> OpenApiDiffResult:
    """Compare OpenAPI 3.x document ``base`` with its revision ``candidate``.

    Args:
        base: The current document, as a mapping (e.g. from :func:`json.loads`).
        candidate: The proposed document.

    Returns:
        The changes sorted by path, method, location, kind and detail, and
        ``has_breaking_changes`` -- ``True`` when any change is breaking.

    Raises:
        TypeError: When a document is not a mapping.
        ValueError: When a ``$ref`` is not local, cannot be resolved or is
            circular.
    """
    for label, document in (("base", base), ("candidate", candidate)):
        if not isinstance(document, Mapping):
            raise TypeError(f"{label} must be a mapping, got {type(document).__name__}")
    differ = _Differ(base, candidate)
    differ.run()
    changes = tuple(sorted(differ.changes, key=_sort_key))
    return OpenApiDiffResult(changes, any(change.is_breaking for change in changes))
