"""Compare two OpenAPI 3.x documents and classify each change as breaking or not.

Pure standard library.  :func:`diff_openapi` walks a supported subset of a
base and a candidate document:

* paths and their HTTP methods (an endpoint is one method of one path);
* operation parameters, keyed by location (``in``) and name, with path-level
  parameters overridden by the operation's own;
* the request body schema (``application/json``, or else the first media
  type in sorted order), compared recursively through ``properties``,
  ``required``, ``enum``, ``type`` and array ``items``;
* response status codes and each kept response's schema, chosen the same way.

Local ``$ref`` pointers such as ``#/components/schemas/User`` are resolved.

Breaking changes are removed endpoints, newly required parameters or request
fields, narrowed enums, changed types, removed response status codes and
removed response properties.  Added endpoints, optional parameters, optional
request fields, response properties and status codes, widened enums and
relaxed requirements are non-breaking.

The records are sorted by path, method, location and kind, so the result
depends only on the documents' contents.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass

__all__ = ["HTTP_METHODS", "Change", "DiffResult", "diff_openapi"]

#: Keys of an OpenAPI path item that declare operations.
HTTP_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")

_PREFERRED_MEDIA_TYPE = "application/json"


@dataclass(frozen=True, order=True)
class Change:
    """One difference between the base and candidate documents.

    ``location`` names the changed element within the endpoint, for example
    ``parameter.query.limit``, ``request.address.zip``, ``response.200`` or
    ``response.200.items[].id``; it is empty for endpoint-level changes.
    """

    path: str
    method: str
    location: str
    kind: str
    breaking: bool
    message: str

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class DiffResult:
    """The sorted change records and the gate verdict derived from them."""

    changes: tuple[Change, ...]

    @property
    def has_breaking_changes(self) -> bool:
        return any(change.breaking for change in self.changes)

    def to_dict(self) -> dict[str, object]:
        return {
            "has_breaking_changes": self.has_breaking_changes,
            "changes": [change.to_dict() for change in self.changes],
        }


_Emit = Callable[[str, str, bool, str], None]


class _Document:
    """An OpenAPI document with ``$ref`` resolution."""

    def __init__(self, spec: object, label: str) -> None:
        if not isinstance(spec, Mapping):
            raise TypeError(f"{label} must be a mapping, got {type(spec).__name__}")
        self.spec = spec
        self.label = label

    def resolve(self, node: object) -> object:
        seen: set[str] = set()
        while isinstance(node, Mapping) and "$ref" in node:
            ref = node["$ref"]
            if not isinstance(ref, str) or not ref.startswith("#/"):
                raise ValueError(f"{self.label}: only local $ref pointers are supported, got {ref!r}")
            if ref in seen:
                raise ValueError(f"{self.label}: circular $ref {ref!r}")
            seen.add(ref)
            node = self.spec
            for token in ref[2:].split("/"):
                token = token.replace("~1", "/").replace("~0", "~")
                if not isinstance(node, Mapping) or token not in node:
                    raise ValueError(f"{self.label}: unresolved $ref {ref!r}")
                node = node[token]
        return node

    def mapping(self, node: object) -> Mapping:
        node = self.resolve(node)
        return node if isinstance(node, Mapping) else {}

    def operations(self) -> dict[tuple[str, str], Mapping]:
        """Map each ``(path, method)`` endpoint to the path item declaring it."""
        endpoints: dict[tuple[str, str], Mapping] = {}
        for path, item in self.mapping(self.spec.get("paths")).items():
            item = self.mapping(item)
            for method in HTTP_METHODS:
                if isinstance(item.get(method), Mapping):
                    endpoints[(path, method)] = item
        return endpoints

    def parameters(self, item: Mapping, method: str) -> dict[tuple[str, str], bool]:
        """Map each parameter's ``(location, name)`` to whether it is required."""
        result: dict[tuple[str, str], bool] = {}
        for declared in (item.get("parameters"), item[method].get("parameters")):
            for entry in declared or ():
                parameter = self.mapping(entry)
                name, location = parameter.get("name"), parameter.get("in")
                if isinstance(name, str) and isinstance(location, str):
                    required = location == "path" or parameter.get("required") is True
                    result[(location, name)] = required
        return result

    def content_schema(self, holder: object) -> Mapping | None:
        """Return the schema of a request body or response, if it declares one."""
        content = self.mapping(self.mapping(holder).get("content"))
        if not content:
            return None
        media_type = _PREFERRED_MEDIA_TYPE if _PREFERRED_MEDIA_TYPE in content else sorted(content)[0]
        schema = self.mapping(content[media_type]).get("schema")
        return None if schema is None else self.mapping(schema)


def _compare_schema(
    base: _Document,
    candidate: _Document,
    old: Mapping,
    new: Mapping,
    location: str,
    direction: str,
    emit: _Emit,
) -> None:
    """Report differences between two schemas, recursing into nested ones."""
    old_type, new_type = old.get("type"), new.get("type")
    if old_type is not None and new_type is not None and old_type != new_type:
        emit(location, "type_changed", True, f"type changed from {old_type!r} to {new_type!r}")
        return

    if "enum" in old or "enum" in new:
        old_values = old.get("enum")
        new_values = new.get("enum")
        if new_values is not None and (
            old_values is None or any(value not in new_values for value in old_values)
        ):
            emit(location, "enum_narrowed", True, "enum no longer accepts every previous value")
        elif old_values is not None and (
            new_values is None or any(value not in old_values for value in new_values)
        ):
            emit(location, "enum_widened", False, "enum accepts additional values")

    old_properties = base.mapping(old.get("properties"))
    new_properties = candidate.mapping(new.get("properties"))
    old_required = set(old.get("required") or ())
    new_required = set(new.get("required") or ())
    for name in sorted(set(old_properties) | set(new_properties)):
        field = f"{location}.{name}"
        if name not in new_properties:
            if direction == "response":
                emit(field, "response_field_removed", True, f"response property {name!r} was removed")
            else:
                emit(field, "request_field_removed", False, f"request property {name!r} was removed")
        elif name not in old_properties:
            if direction == "response":
                emit(field, "response_field_added", False, f"response property {name!r} was added")
            elif name in new_required:
                emit(field, "request_field_added_required", True, f"required request property {name!r} was added")
            else:
                emit(field, "request_field_added_optional", False, f"optional request property {name!r} was added")
        else:
            if direction == "request" and name in new_required and name not in old_required:
                emit(field, "request_field_became_required", True, f"request property {name!r} is now required")
            _compare_schema(
                base,
                candidate,
                base.mapping(old_properties[name]),
                candidate.mapping(new_properties[name]),
                field,
                direction,
                emit,
            )

    if "items" in old and "items" in new:
        _compare_schema(
            base,
            candidate,
            base.mapping(old["items"]),
            candidate.mapping(new["items"]),
            f"{location}.items[]",
            direction,
            emit,
        )


def _compare_operation(
    base: _Document,
    candidate: _Document,
    old_item: Mapping,
    new_item: Mapping,
    method: str,
    emit: _Emit,
) -> None:
    old_parameters = base.parameters(old_item, method)
    new_parameters = candidate.parameters(new_item, method)
    for location, name in sorted(set(old_parameters) | set(new_parameters)):
        where = f"parameter.{location}.{name}"
        if (location, name) not in new_parameters:
            emit(where, "parameter_removed", False, f"{location} parameter {name!r} was removed")
        elif (location, name) not in old_parameters:
            if new_parameters[(location, name)]:
                emit(where, "parameter_added_required", True, f"required {location} parameter {name!r} was added")
            else:
                emit(where, "parameter_added_optional", False, f"optional {location} parameter {name!r} was added")
        elif new_parameters[(location, name)] and not old_parameters[(location, name)]:
            emit(where, "parameter_became_required", True, f"{location} parameter {name!r} is now required")

    old_operation, new_operation = old_item[method], new_item[method]
    old_body = base.content_schema(old_operation.get("requestBody"))
    new_body = candidate.content_schema(new_operation.get("requestBody"))
    if old_body is not None and new_body is not None:
        _compare_schema(base, candidate, old_body, new_body, "request", "request", emit)

    old_responses = base.mapping(old_operation.get("responses"))
    new_responses = candidate.mapping(new_operation.get("responses"))
    for status in sorted(set(map(str, old_responses)) | set(map(str, new_responses))):
        where = f"response.{status}"
        old_response = _lookup_status(old_responses, status)
        new_response = _lookup_status(new_responses, status)
        if new_response is None:
            emit(where, "response_status_removed", True, f"response status {status} was removed")
        elif old_response is None:
            emit(where, "response_status_added", False, f"response status {status} was added")
        else:
            old_schema = base.content_schema(old_response)
            new_schema = candidate.content_schema(new_response)
            if old_schema is not None and new_schema is not None:
                _compare_schema(base, candidate, old_schema, new_schema, where, "response", emit)


def _lookup_status(responses: Mapping, status: str) -> object:
    """Find a response by status code, tolerating integer keys from YAML."""
    for key, response in responses.items():
        if str(key) == status:
            return response
    return None


def diff_openapi(base: Mapping, candidate: Mapping) -> DiffResult:
    """Compare OpenAPI document ``base`` with ``candidate``.

    Args:
        base: The currently published document, as a mapping.
        candidate: The proposed document, as a mapping.

    Returns:
        A :class:`DiffResult` whose ``changes`` are sorted by path, method,
        location and kind, and whose ``has_breaking_changes`` is ``True``
        when any change is breaking.

    Raises:
        TypeError: When a document is not a mapping.
        ValueError: When a ``$ref`` is not local, circular or unresolved.
    """
    base_document = _Document(base, "base")
    candidate_document = _Document(candidate, "candidate")
    old_endpoints = base_document.operations()
    new_endpoints = candidate_document.operations()
    changes: list[Change] = []

    for path, method in sorted(set(old_endpoints) | set(new_endpoints)):
        route = f"{method.upper()} {path}"

        def emit(location: str, kind: str, breaking: bool, message: str) -> None:
            text = f"{route}: {message}" if not location else f"{route} {location}: {message}"
            changes.append(Change(path, method, location, kind, breaking, text))

        if (path, method) not in new_endpoints:
            emit("", "endpoint_removed", True, "endpoint was removed")
        elif (path, method) not in old_endpoints:
            emit("", "endpoint_added", False, "endpoint was added")
        else:
            _compare_operation(
                base_document,
                candidate_document,
                old_endpoints[(path, method)],
                new_endpoints[(path, method)],
                method,
                emit,
            )

    return DiffResult(tuple(sorted(changes)))
