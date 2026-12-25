"""Compare two OpenAPI 3.x documents and classify each change as breaking or not.

Pure standard library.  :func:`diff_openapi` walks a subset of the spec --
paths, HTTP methods, parameters, JSON request body schemas and response
status codes with their schemas -- and returns an :class:`OpenApiDiff`
holding one :class:`ApiChange` per difference.

Breaking kinds (see :data:`BREAKING_KINDS`):

``path_removed`` / ``operation_removed`` / ``response_removed``
    A path, an HTTP method of a kept path, or a status code of a kept
    operation that the base declares and the candidate does not.
``required_parameter_added`` / ``parameter_became_required``
    A parameter a kept operation now requires and did not require before.
``required_request_field_added`` / ``request_field_became_required``
    A request schema property that clients must now send.
``enum_narrowed``
    An enum that lost values, or a schema that gained an enum.
``response_property_removed``
    A response schema property that clients may rely on and is gone.

Non-breaking kinds are the additive counterparts: ``path_added``,
``operation_added``, ``response_added``, ``optional_parameter_added``,
``optional_request_field_added``, ``enum_widened`` and
``response_property_added``.

Schemas are compared recursively through ``properties`` and array ``items``;
local ``$ref`` pointers are resolved, and a ``$ref`` already being compared
higher up the same branch is not entered again, so recursive schemas end.
Request and response schemas are compared for each media type present in
both documents.

Changes are sorted by path, method in :data:`HTTP_METHODS` order, location
and kind, so the result depends only on the documents' contents.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from dataclasses import asdict, dataclass

__all__ = [
    "BREAKING_KINDS",
    "HTTP_METHODS",
    "ApiChange",
    "OpenApiDiff",
    "diff_openapi",
]

#: Keys of an OpenAPI path item that declare operations.
HTTP_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")
_METHOD_ORDER = {method: index for index, method in enumerate(HTTP_METHODS)}

#: Change kinds that can break existing clients.
BREAKING_KINDS = frozenset(
    {
        "path_removed",
        "operation_removed",
        "response_removed",
        "required_parameter_added",
        "parameter_became_required",
        "required_request_field_added",
        "request_field_became_required",
        "enum_narrowed",
        "response_property_removed",
    }
)


@dataclass(frozen=True)
class ApiChange:
    """One difference between the base and candidate documents.

    ``method`` is the lower-case HTTP method, ``None`` for path-level changes.
    ``location`` names the changed element within the operation, for example
    ``parameter[query].limit``, ``request[application/json].address.zip`` or
    ``response[200][application/json].items[].id``; it is ``""`` for path
    and operation changes.
    """

    kind: str
    path: str
    method: str | None
    location: str
    message: str

    @property
    def breaking(self) -> bool:
        return self.kind in BREAKING_KINDS

    def to_dict(self) -> dict[str, object]:
        return {**asdict(self), "breaking": self.breaking}


@dataclass(frozen=True)
class OpenApiDiff:
    """All changes between two documents, in deterministic order."""

    changes: tuple[ApiChange, ...]

    @property
    def breaking_changes(self) -> tuple[ApiChange, ...]:
        return tuple(change for change in self.changes if change.breaking)

    @property
    def has_breaking_changes(self) -> bool:
        return any(change.breaking for change in self.changes)

    def to_dict(self) -> dict[str, object]:
        return {
            "has_breaking_changes": self.has_breaking_changes,
            "changes": [change.to_dict() for change in self.changes],
        }


class _Document:
    """A loaded OpenAPI document with local ``$ref`` resolution."""

    def __init__(self, document: object, label: str) -> None:
        if not isinstance(document, Mapping):
            raise TypeError(f"{label} must be a mapping, got {type(document).__name__}")
        self.root = document
        self.label = label

    def resolve(self, node: object) -> tuple[object, frozenset[str]]:
        """Follow ``$ref`` pointers from ``node``; return it and the refs followed."""
        seen: set[str] = set()
        while isinstance(node, Mapping) and "$ref" in node:
            ref = node["$ref"]
            if not isinstance(ref, str) or not ref.startswith("#/"):
                raise ValueError(f"{self.label}: only local $ref pointers are supported, got {ref!r}")
            if ref in seen:
                raise ValueError(f"{self.label}: circular $ref {ref!r}")
            seen.add(ref)
            node = self.root
            for token in ref[2:].split("/"):
                token = token.replace("~1", "/").replace("~0", "~")
                if not isinstance(node, Mapping) or token not in node:
                    raise ValueError(f"{self.label}: unresolved $ref {ref!r}")
                node = node[token]
        return node, frozenset(seen)

    def mapping(self, node: object) -> Mapping:
        resolved, _ = self.resolve(node)
        return resolved if isinstance(resolved, Mapping) else {}

    def paths(self) -> Mapping:
        return self.mapping(self.root.get("paths"))

    def operations(self, item: Mapping) -> dict[str, Mapping]:
        return {
            method: self.mapping(item[method]) for method in HTTP_METHODS if method in item
        }

    def parameters(self, item: Mapping, operation: Mapping) -> dict[tuple[str, str], bool]:
        """Map each effective parameter's ``(location, name)`` to whether it is required."""
        result: dict[tuple[str, str], bool] = {}
        for declared in (item.get("parameters"), operation.get("parameters")):
            for entry in declared if isinstance(declared, list) else ():
                parameter = self.mapping(entry)
                name, location = parameter.get("name"), parameter.get("in")
                if isinstance(name, str) and isinstance(location, str):
                    required = location == "path" or parameter.get("required") is True
                    result[(location, name)] = required
        return result

    def content_schemas(self, node: object) -> dict[str, object]:
        """Map each media type of a request body or response to its schema."""
        content = self.mapping(node).get("content")
        if not isinstance(content, Mapping):
            return {}
        return {
            media: self.mapping(entry).get("schema")
            for media, entry in content.items()
            if "schema" in self.mapping(entry)
        }

    def responses(self, operation: Mapping) -> dict[str, object]:
        responses = self.mapping(operation.get("responses"))
        return {str(status): response for status, response in responses.items()}


def _diff_schema(
    base: _Document,
    candidate: _Document,
    old_node: object,
    new_node: object,
    location: str,
    request: bool,
    seen: frozenset[str] = frozenset(),
) -> Iterator[tuple[str, str, str]]:
    """Yield ``(kind, location, message)`` for each difference between two schemas."""
    old, old_refs = base.resolve(old_node)
    new, new_refs = candidate.resolve(new_node)
    branch = frozenset(f"base{ref}" for ref in old_refs) | {f"cand{ref}" for ref in new_refs}
    if not isinstance(old, Mapping) or not isinstance(new, Mapping) or branch & seen:
        return
    seen = seen | branch

    old_enum, new_enum = old.get("enum"), new.get("enum")
    if isinstance(new_enum, list):
        if not isinstance(old_enum, list):
            yield "enum_narrowed", location, f"{location} is now restricted to {new_enum!r}"
        else:
            removed = [value for value in old_enum if value not in new_enum]
            added = [value for value in new_enum if value not in old_enum]
            if removed:
                yield "enum_narrowed", location, f"{location} no longer allows {removed!r}"
            if added:
                yield "enum_widened", location, f"{location} now also allows {added!r}"

    old_props = base.mapping(old.get("properties"))
    new_props = candidate.mapping(new.get("properties"))
    old_required = set(old.get("required") or ())
    new_required = set(new.get("required") or ())
    for name in sorted(set(old_props) | set(new_props)):
        field = f"{location}.{name}"
        if name in old_props and name in new_props:
            if request and name in new_required and name not in old_required:
                yield "request_field_became_required", field, f"request field {field} is now required"
            yield from _diff_schema(
                base, candidate, old_props[name], new_props[name], field, request, seen
            )
        elif name in new_props:
            if not request:
                yield "response_property_added", field, f"response property {field} was added"
            elif name in new_required:
                yield "required_request_field_added", field, f"required request field {field} was added"
            else:
                yield "optional_request_field_added", field, f"optional request field {field} was added"
        elif not request:
            yield "response_property_removed", field, f"response property {field} was removed"

    if "items" in old and "items" in new:
        yield from _diff_schema(
            base, candidate, old["items"], new["items"], f"{location}[]", request, seen
        )


def _diff_operation(
    base: _Document,
    candidate: _Document,
    old_item: Mapping,
    new_item: Mapping,
    old_operation: Mapping,
    new_operation: Mapping,
) -> Iterator[tuple[str, str, str]]:
    """Yield ``(kind, location, message)`` for each change within a kept operation."""
    old_parameters = base.parameters(old_item, old_operation)
    new_parameters = candidate.parameters(new_item, new_operation)
    for (where, name), required in new_parameters.items():
        location = f"parameter[{where}].{name}"
        if (where, name) not in old_parameters:
            if required:
                yield "required_parameter_added", location, f"required {where} parameter {name!r} was added"
            else:
                yield "optional_parameter_added", location, f"optional {where} parameter {name!r} was added"
        elif required and not old_parameters[(where, name)]:
            yield "parameter_became_required", location, f"{where} parameter {name!r} is now required"

    old_bodies = base.content_schemas(old_operation.get("requestBody"))
    new_bodies = candidate.content_schemas(new_operation.get("requestBody"))
    for media in sorted(set(old_bodies) & set(new_bodies)):
        yield from _diff_schema(
            base, candidate, old_bodies[media], new_bodies[media], f"request[{media}]", True
        )

    old_responses = base.responses(old_operation)
    new_responses = candidate.responses(new_operation)
    for status in sorted(set(old_responses) | set(new_responses)):
        location = f"response[{status}]"
        if status not in new_responses:
            yield "response_removed", location, f"response {status} was removed"
        elif status not in old_responses:
            yield "response_added", location, f"response {status} was added"
        else:
            old_schemas = base.content_schemas(old_responses[status])
            new_schemas = candidate.content_schemas(new_responses[status])
            for media in sorted(set(old_schemas) & set(new_schemas)):
                yield from _diff_schema(
                    base, candidate, old_schemas[media], new_schemas[media],
                    f"{location}[{media}]", False,
                )


def _sort_key(change: ApiChange) -> tuple:
    method = -1 if change.method is None else _METHOD_ORDER[change.method]
    return (change.path, method, change.location, change.kind, change.message)


def diff_openapi(base: object, candidate: object) -> OpenApiDiff:
    """Compare OpenAPI document ``base`` with its proposed replacement ``candidate``.

    Args:
        base: The current document, as a mapping such as :func:`json.loads` returns.
        candidate: The proposed document, in the same form.

    Returns:
        Every detected change, sorted by path, method, location and kind.
        ``has_breaking_changes`` is ``False`` when ``candidate`` is
        compatible with ``base``.

    Raises:
        TypeError: When a document is not a mapping.
        ValueError: When a ``$ref`` is not local, cannot be resolved or is circular.
    """
    old = _Document(base, "base")
    new = _Document(candidate, "candidate")
    old_paths, new_paths = old.paths(), new.paths()
    changes: list[ApiChange] = []

    for path in set(old_paths) - set(new_paths):
        changes.append(ApiChange("path_removed", path, None, "", f"path {path} was removed"))
    for path in set(new_paths) - set(old_paths):
        changes.append(ApiChange("path_added", path, None, "", f"path {path} was added"))

    for path in set(old_paths) & set(new_paths):
        old_item, new_item = old.mapping(old_paths[path]), new.mapping(new_paths[path])
        old_operations, new_operations = old.operations(old_item), new.operations(new_item)
        for method in set(old_operations) | set(new_operations):
            route = f"{method.upper()} {path}"
            if method not in new_operations:
                changes.append(
                    ApiChange("operation_removed", path, method, "", f"operation {route} was removed")
                )
            elif method not in old_operations:
                changes.append(
                    ApiChange("operation_added", path, method, "", f"operation {route} was added")
                )
            else:
                for kind, location, message in _diff_operation(
                    old, new, old_item, new_item, old_operations[method], new_operations[method]
                ):
                    changes.append(ApiChange(kind, path, method, location, f"{route}: {message}"))

    return OpenApiDiff(tuple(sorted(changes, key=_sort_key)))
