"""Compare two OpenAPI 3.x documents and classify each change as breaking or not.

Pure standard library.  :func:`diff_openapi` walks a subset of the spec --
paths, HTTP methods, parameters, JSON-like request bodies and responses -- and
returns an :class:`OpenApiDiff` whose ``changes`` are :class:`ApiChange`
records and whose ``has_breaking_changes`` is the gate verdict.

Classification, from the point of view of an existing client:

* Endpoints: a removed path or method is breaking; an added one is not.
* Parameters (path-level merged with operation-level, keyed by ``in`` and
  ``name``): a new required parameter or one that became required is
  breaking; a new optional parameter is not.  Path parameters are always
  required.
* Request bodies: a body that became required, a new required field or a
  field that became required is breaking; a new optional field is not.
* Responses: a removed status code or response property is breaking; an
  added status code or property is not.
* Schemas are compared recursively through ``properties`` and array
  ``items``.  A changed ``type`` is breaking.  Enum changes depend on the
  direction: removing values (narrowing) breaks requests, while adding values
  (widening) breaks responses; the opposite change is non-breaking.

Local ``$ref`` pointers (``#/components/...``) are resolved and recursive
schemas are compared once per pair of references.  Only media types present
in both documents are compared.

Changes are sorted by path, method in :data:`HTTP_METHODS` order, location,
kind and message, so the result depends only on the documents' contents.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

__all__ = [
    "BREAKING",
    "HTTP_METHODS",
    "NON_BREAKING",
    "ApiChange",
    "OpenApiDiff",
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

    ``method`` is the lower-case HTTP method, or ``""`` for path-level
    changes.  ``location`` names the changed element inside the operation,
    for example ``parameters.query.limit``,
    ``requestBody.application/json.address.zip`` or
    ``responses.200.application/json.items[].id``; it is ``""`` for path and
    method changes.
    """

    kind: str
    severity: str
    path: str
    method: str
    location: str
    message: str

    @property
    def is_breaking(self) -> bool:
        return self.severity == BREAKING


@dataclass(frozen=True)
class OpenApiDiff:
    """The sorted changes between two documents and the gate verdict."""

    changes: tuple[ApiChange, ...]

    @property
    def has_breaking_changes(self) -> bool:
        return any(change.is_breaking for change in self.changes)

    @property
    def breaking(self) -> tuple[ApiChange, ...]:
        return tuple(change for change in self.changes if change.is_breaking)


def _mapping(value: object) -> Mapping:
    return value if isinstance(value, Mapping) else {}


def _resolve(document: Mapping, node: object) -> object:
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
    return node


def _join(location: str, name: str) -> str:
    return f"{location}.{name}" if location else name


def _sort_key(change: ApiChange) -> tuple:
    return (
        change.path,
        _METHOD_ORDER.get(change.method, -1),
        change.location,
        change.kind,
        change.message,
    )


class _Differ:
    def __init__(self, base: Mapping, candidate: Mapping) -> None:
        self.base = base
        self.candidate = candidate
        self.changes: list[ApiChange] = []

    def add(
        self, kind: str, breaking: bool, path: str, method: str, location: str, message: str
    ) -> None:
        severity = BREAKING if breaking else NON_BREAKING
        self.changes.append(ApiChange(kind, severity, path, method, location, message))

    def paths(self) -> None:
        old_paths = _mapping(self.base.get("paths"))
        new_paths = _mapping(self.candidate.get("paths"))
        for path in old_paths.keys() - new_paths.keys():
            self.add("path_removed", True, path, "", "", f"path {path} was removed")
        for path in new_paths.keys() - old_paths.keys():
            self.add("path_added", False, path, "", "", f"path {path} was added")
        for path in old_paths.keys() & new_paths.keys():
            self.methods(path, _mapping(old_paths[path]), _mapping(new_paths[path]))

    def methods(self, path: str, old_item: Mapping, new_item: Mapping) -> None:
        for method in HTTP_METHODS:
            route = f"{method.upper()} {path}"
            if method in old_item and method not in new_item:
                self.add("operation_removed", True, path, method, "", f"{route} was removed")
            elif method in new_item and method not in old_item:
                self.add("operation_added", False, path, method, "", f"{route} was added")
            elif method in old_item:
                old_operation = _mapping(old_item[method])
                new_operation = _mapping(new_item[method])
                self.parameters(
                    path,
                    method,
                    self.collect_parameters(self.base, old_item, old_operation),
                    self.collect_parameters(self.candidate, new_item, new_operation),
                )
                self.request_body(path, method, old_operation, new_operation)
                self.responses(path, method, old_operation, new_operation)

    @staticmethod
    def collect_parameters(
        document: Mapping, item: Mapping, operation: Mapping
    ) -> dict[tuple[str, str], Mapping]:
        """Map ``(in, name)`` to each effective parameter of an operation."""
        result: dict[tuple[str, str], Mapping] = {}
        for declared in (item.get("parameters"), operation.get("parameters")):
            for entry in declared if isinstance(declared, list) else []:
                parameter = _mapping(_resolve(document, entry))
                name, location = parameter.get("name"), parameter.get("in")
                if isinstance(name, str) and isinstance(location, str):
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
        for key, new_parameter in new_parameters.items():
            location, name = key
            where = f"parameters.{location}.{name}"
            required = location == "path" or new_parameter.get("required") is True
            old_parameter = old_parameters.get(key)
            if old_parameter is None:
                kind = "required_parameter_added" if required else "optional_parameter_added"
                state = "required" if required else "optional"
                self.add(
                    kind, required, path, method, where,
                    f"{route} added {state} {location} parameter {name!r}",
                )
                continue
            was_required = location == "path" or old_parameter.get("required") is True
            if required and not was_required:
                self.add(
                    "parameter_became_required", True, path, method, where,
                    f"{route} now requires {location} parameter {name!r}",
                )
            self.schema(
                path, method, where, _REQUEST,
                old_parameter.get("schema"), new_parameter.get("schema"), frozenset(),
            )

    def request_body(
        self, path: str, method: str, old_operation: Mapping, new_operation: Mapping
    ) -> None:
        old_body = _mapping(_resolve(self.base, old_operation.get("requestBody")))
        new_body = _mapping(_resolve(self.candidate, new_operation.get("requestBody")))
        if new_body.get("required") is True and old_body.get("required") is not True:
            self.add(
                "request_body_became_required", True, path, method, "requestBody",
                f"{method.upper()} {path} now requires a request body",
            )
        self.content(path, method, "requestBody", _REQUEST, old_body, new_body)

    def responses(
        self, path: str, method: str, old_operation: Mapping, new_operation: Mapping
    ) -> None:
        route = f"{method.upper()} {path}"
        old_responses = {str(k): v for k, v in _mapping(old_operation.get("responses")).items()}
        new_responses = {str(k): v for k, v in _mapping(new_operation.get("responses")).items()}
        for status in old_responses.keys() - new_responses.keys():
            self.add(
                "response_status_removed", True, path, method, f"responses.{status}",
                f"{route} no longer returns status {status}",
            )
        for status in new_responses.keys() - old_responses.keys():
            self.add(
                "response_status_added", False, path, method, f"responses.{status}",
                f"{route} may now return status {status}",
            )
        for status in old_responses.keys() & new_responses.keys():
            self.content(
                path, method, f"responses.{status}", _RESPONSE,
                _mapping(_resolve(self.base, old_responses[status])),
                _mapping(_resolve(self.candidate, new_responses[status])),
            )

    def content(
        self, path: str, method: str, where: str, direction: str, old: Mapping, new: Mapping
    ) -> None:
        old_content = _mapping(old.get("content"))
        new_content = _mapping(new.get("content"))
        for media_type in sorted(old_content.keys() & new_content.keys()):
            self.schema(
                path, method, _join(where, media_type), direction,
                _mapping(old_content[media_type]).get("schema"),
                _mapping(new_content[media_type]).get("schema"),
                frozenset(),
            )

    def schema(
        self,
        path: str,
        method: str,
        where: str,
        direction: str,
        old_node: object,
        new_node: object,
        seen: frozenset,
    ) -> None:
        refs = (_mapping(old_node).get("$ref"), _mapping(new_node).get("$ref"))
        if refs != (None, None):
            if refs in seen:
                return
            seen = seen | {refs}
        old = _resolve(self.base, old_node)
        new = _resolve(self.candidate, new_node)
        if not isinstance(old, Mapping) or not isinstance(new, Mapping):
            return

        old_type, new_type = old.get("type"), new.get("type")
        if old_type is not None and new_type is not None and old_type != new_type:
            self.add(
                "type_changed", True, path, method, where,
                f"{where} changed type from {old_type!r} to {new_type!r}",
            )
            return

        self.enum(path, method, where, direction, old.get("enum"), new.get("enum"))
        self.properties(path, method, where, direction, old, new, seen)
        if "items" in old and "items" in new:
            self.schema(
                path, method, f"{where}[]", direction, old["items"], new["items"], seen
            )

    def enum(
        self, path: str, method: str, where: str, direction: str, old: object, new: object
    ) -> None:
        if not isinstance(old, list) or not isinstance(new, list):
            return
        removed = [value for value in old if value not in new]
        added = [value for value in new if value not in old]
        if removed:
            self.add(
                "enum_narrowed", direction == _REQUEST, path, method, where,
                f"{where} no longer allows {removed!r}",
            )
        if added:
            self.add(
                "enum_widened", direction == _RESPONSE, path, method, where,
                f"{where} now allows {added!r}",
            )

    def properties(
        self,
        path: str,
        method: str,
        where: str,
        direction: str,
        old: Mapping,
        new: Mapping,
        seen: frozenset,
    ) -> None:
        old_properties = _mapping(old.get("properties"))
        new_properties = _mapping(new.get("properties"))
        old_required = set(old.get("required") or ())
        new_required = set(new.get("required") or ())

        for name in old_properties.keys() - new_properties.keys():
            if direction == _RESPONSE:
                field = _join(where, name)
                self.add(
                    "response_field_removed", True, path, method, field,
                    f"response property {field} was removed",
                )
        for name in new_properties.keys() - old_properties.keys():
            field = _join(where, name)
            if direction == _RESPONSE:
                self.add(
                    "response_field_added", False, path, method, field,
                    f"response property {field} was added",
                )
            elif name in new_required:
                self.add(
                    "required_request_field_added", True, path, method, field,
                    f"request field {field} was added as required",
                )
            else:
                self.add(
                    "optional_request_field_added", False, path, method, field,
                    f"optional request field {field} was added",
                )
        for name in old_properties.keys() & new_properties.keys():
            field = _join(where, name)
            if direction == _REQUEST and name in new_required and name not in old_required:
                self.add(
                    "request_field_became_required", True, path, method, field,
                    f"request field {field} is now required",
                )
            self.schema(
                path, method, field, direction,
                old_properties[name], new_properties[name], seen,
            )


def diff_openapi(base: Mapping, candidate: Mapping) -> OpenApiDiff:
    """Compare OpenAPI document ``base`` with ``candidate``.

    Args:
        base: The current document, as a mapping (e.g. from :func:`json.loads`).
        candidate: The proposed document.

    Returns:
        The sorted changes; ``has_breaking_changes`` is ``True`` when any of
        them would break an existing client.

    Raises:
        TypeError: When a document is not a mapping.
        ValueError: When a ``$ref`` is not local, cannot be resolved or is
            circular without reaching an object.
    """
    for label, document in (("base", base), ("candidate", candidate)):
        if not isinstance(document, Mapping):
            raise TypeError(f"{label} must be a mapping, got {type(document).__name__}")
    differ = _Differ(base, candidate)
    differ.paths()
    return OpenApiDiff(tuple(sorted(differ.changes, key=_sort_key)))
