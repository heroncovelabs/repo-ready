"""Compare two OpenAPI 3.x documents and classify their differences.

Pure standard library.  :func:`diff_openapi` compares a ``base`` and a
``candidate`` document (mappings, as returned by :func:`json.loads`) across
paths, HTTP methods, parameters, request body schemas and response status
codes, and returns a :class:`DiffResult` whose ``changes`` are sorted
:class:`Change` records and whose ``has_breaking_changes`` is the gate verdict.

Every change kind has a fixed severity, listed in :data:`CHANGE_KINDS`:

* Endpoints: a removed path or operation is breaking; an added one is not.
* Parameters: a new required parameter, or an optional one that became
  required, is breaking; a new optional parameter is not.  An operation's
  parameters are the path-level ones overridden by its own, identified by
  location (``in``) and name; path parameters are always required.
* Request bodies: a body that became required is breaking.  Within the
  schema of each media type that both documents declare, a new required
  field or an existing field that became required is breaking, a new
  optional field is not, and an enum that lost values is breaking.
* Responses: a removed status code is breaking; an added one is not.
  Within the schema of each media type that both documents declare, a
  removed property is breaking, a new property is not, and an enum that
  gained values is breaking (clients may not handle the new values).
* A schema whose ``type`` changed is breaking in either direction.

Schemas are compared recursively through ``properties`` and array
``items``; local ``$ref`` pointers such as ``#/components/schemas/User``
are resolved, and recursive schemas are compared once per pair.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass

__all__ = [
    "CHANGE_KINDS",
    "HTTP_METHODS",
    "Change",
    "DiffResult",
    "diff_openapi",
]

#: Keys of an OpenAPI path item that declare operations, in report order.
HTTP_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")
_METHOD_ORDER = {method: index for index, method in enumerate(HTTP_METHODS)}

#: Every change kind mapped to whether it is breaking.
CHANGE_KINDS: Mapping[str, bool] = {
    "path_removed": True,
    "path_added": False,
    "operation_removed": True,
    "operation_added": False,
    "required_parameter_added": True,
    "parameter_became_required": True,
    "optional_parameter_added": False,
    "request_body_became_required": True,
    "request_field_required_added": True,
    "request_field_became_required": True,
    "request_field_optional_added": False,
    "request_enum_narrowed": True,
    "request_enum_widened": False,
    "response_removed": True,
    "response_added": False,
    "response_property_removed": True,
    "response_property_added": False,
    "response_enum_widened": True,
    "response_enum_narrowed": False,
    "schema_type_changed": True,
}

_REQUEST = "request"
_RESPONSE = "response"


@dataclass(frozen=True)
class Change:
    """One difference between the base and candidate documents.

    ``method`` is the lower-case HTTP method, or ``None`` for path-level
    changes.  ``location`` names what changed inside the operation, for
    example ``parameter query:limit``, ``request application/json .user.zip``
    or ``response 200 application/json .items[].id``; it is empty for
    endpoint-level changes.
    """

    kind: str
    path: str
    method: str | None
    location: str
    message: str

    @property
    def breaking(self) -> bool:
        return CHANGE_KINDS[self.kind]

    def to_dict(self) -> dict[str, object]:
        return {**asdict(self), "breaking": self.breaking}


@dataclass(frozen=True)
class DiffResult:
    """The sorted changes between two documents and the gate verdict."""

    changes: tuple[Change, ...]

    @property
    def has_breaking_changes(self) -> bool:
        return any(change.breaking for change in self.changes)

    @property
    def breaking_changes(self) -> tuple[Change, ...]:
        return tuple(change for change in self.changes if change.breaking)

    def to_dict(self) -> dict[str, object]:
        return {
            "has_breaking_changes": self.has_breaking_changes,
            "changes": [change.to_dict() for change in self.changes],
        }


def _mapping(node: object) -> Mapping:
    return node if isinstance(node, Mapping) else {}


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


def _parameters(document: Mapping, *declared: object) -> dict[str, bool]:
    """Map each parameter's ``location:name`` to whether it is required."""
    result: dict[str, bool] = {}
    for entries in declared:
        for entry in entries if isinstance(entries, list) else ():
            parameter = _mapping(_resolve(document, entry))
            name, location = parameter.get("name"), parameter.get("in")
            if isinstance(name, str) and isinstance(location, str):
                result[f"{location}:{name}"] = (
                    location == "path" or parameter.get("required") is True
                )
    return result


def _operations(item: Mapping) -> dict[str, Mapping]:
    return {method: _mapping(item[method]) for method in HTTP_METHODS if method in item}


def _media_schemas(document: Mapping, holder: object) -> dict[str, object]:
    """Map each media type of a request body or response to its schema."""
    content = _mapping(_mapping(_resolve(document, holder)).get("content"))
    return {media: _mapping(entry).get("schema") for media, entry in content.items()}


def _enum_values(values: list) -> str:
    return ", ".join(sorted(repr(value) for value in values))


class _Differ:
    def __init__(self, base: Mapping, candidate: Mapping) -> None:
        self.base = base
        self.candidate = candidate
        self.changes: list[Change] = []

    def add(self, kind: str, path: str, method: str | None, location: str, message: str) -> None:
        self.changes.append(Change(kind, path, method, location, message))

    def run(self) -> list[Change]:
        base_paths = _mapping(self.base.get("paths"))
        candidate_paths = _mapping(self.candidate.get("paths"))
        for path in base_paths.keys() - candidate_paths.keys():
            self.add("path_removed", path, None, "", f"path {path} was removed")
        for path in candidate_paths.keys() - base_paths.keys():
            self.add("path_added", path, None, "", f"path {path} was added")
        for path in base_paths.keys() & candidate_paths.keys():
            self.compare_path(path, _mapping(base_paths[path]), _mapping(candidate_paths[path]))
        return sorted(self.changes, key=_sort_key)

    def compare_path(self, path: str, base_item: Mapping, candidate_item: Mapping) -> None:
        base_operations = _operations(base_item)
        candidate_operations = _operations(candidate_item)
        for method in base_operations.keys() - candidate_operations.keys():
            self.add("operation_removed", path, method, "",
                     f"operation {method.upper()} {path} was removed")
        for method in candidate_operations.keys() - base_operations.keys():
            self.add("operation_added", path, method, "",
                     f"operation {method.upper()} {path} was added")
        for method in base_operations.keys() & candidate_operations.keys():
            base_operation = base_operations[method]
            candidate_operation = candidate_operations[method]
            self.compare_parameters(
                path, method,
                _parameters(self.base, base_item.get("parameters"),
                            base_operation.get("parameters")),
                _parameters(self.candidate, candidate_item.get("parameters"),
                            candidate_operation.get("parameters")),
            )
            self.compare_request_body(
                path, method,
                base_operation.get("requestBody"), candidate_operation.get("requestBody"),
            )
            self.compare_responses(
                path, method,
                _mapping(base_operation.get("responses")),
                _mapping(candidate_operation.get("responses")),
            )

    def compare_parameters(
        self, path: str, method: str, base: dict[str, bool], candidate: dict[str, bool]
    ) -> None:
        for key, required in candidate.items():
            location = f"parameter {key}"
            if key not in base:
                kind = "required_parameter_added" if required else "optional_parameter_added"
                state = "required" if required else "optional"
                self.add(kind, path, method, location, f"new {state} parameter {key}")
            elif required and not base[key]:
                self.add("parameter_became_required", path, method, location,
                         f"parameter {key} became required")

    def compare_request_body(
        self, path: str, method: str, base_body: object, candidate_body: object
    ) -> None:
        base_resolved = _mapping(_resolve(self.base, base_body))
        candidate_resolved = _mapping(_resolve(self.candidate, candidate_body))
        if candidate_resolved.get("required") is True and base_resolved.get("required") is not True:
            self.add("request_body_became_required", path, method, "request",
                     "request body became required")
        base_schemas = _media_schemas(self.base, base_resolved)
        candidate_schemas = _media_schemas(self.candidate, candidate_resolved)
        for media in base_schemas.keys() & candidate_schemas.keys():
            self.compare_schema(path, method, f"request {media}", "",
                                base_schemas[media], candidate_schemas[media], _REQUEST, set())

    def compare_responses(
        self, path: str, method: str, base: Mapping, candidate: Mapping
    ) -> None:
        base_codes = {str(code): response for code, response in base.items()}
        candidate_codes = {str(code): response for code, response in candidate.items()}
        for code in base_codes.keys() - candidate_codes.keys():
            self.add("response_removed", path, method, f"response {code}",
                     f"response {code} was removed")
        for code in candidate_codes.keys() - base_codes.keys():
            self.add("response_added", path, method, f"response {code}",
                     f"response {code} was added")
        for code in base_codes.keys() & candidate_codes.keys():
            base_schemas = _media_schemas(self.base, base_codes[code])
            candidate_schemas = _media_schemas(self.candidate, candidate_codes[code])
            for media in base_schemas.keys() & candidate_schemas.keys():
                self.compare_schema(path, method, f"response {code} {media}", "",
                                    base_schemas[media], candidate_schemas[media],
                                    _RESPONSE, set())

    def compare_schema(
        self,
        path: str,
        method: str,
        prefix: str,
        field: str,
        base_node: object,
        candidate_node: object,
        direction: str,
        seen: set[tuple[int, int]],
    ) -> None:
        base = _resolve(self.base, base_node)
        candidate = _resolve(self.candidate, candidate_node)
        if not isinstance(base, Mapping) or not isinstance(candidate, Mapping):
            return
        pair = (id(base), id(candidate))
        if pair in seen:
            return
        seen = seen | {pair}
        location = f"{prefix} {field}".rstrip()
        label = field or "body"

        def add(kind: str, message: str) -> None:
            self.add(kind, path, method, location, message)

        base_type, candidate_type = base.get("type"), candidate.get("type")
        if base_type is not None and candidate_type is not None and base_type != candidate_type:
            add("schema_type_changed",
                f"{direction} {label} type changed from {base_type!r} to {candidate_type!r}")

        base_enum, candidate_enum = base.get("enum"), candidate.get("enum")
        if isinstance(base_enum, list) and isinstance(candidate_enum, list):
            removed = [value for value in base_enum if value not in candidate_enum]
            added = [value for value in candidate_enum if value not in base_enum]
            if removed:
                add(f"{direction}_enum_narrowed",
                    f"{direction} {label} enum lost {_enum_values(removed)}")
            if added:
                add(f"{direction}_enum_widened",
                    f"{direction} {label} enum gained {_enum_values(added)}")

        base_properties = _mapping(base.get("properties"))
        candidate_properties = _mapping(candidate.get("properties"))
        base_required = set(base.get("required") or ())
        candidate_required = set(candidate.get("required") or ())
        for name in candidate_properties.keys() - base_properties.keys():
            child = f"{field}.{name}"
            if direction == _REQUEST and name in candidate_required:
                self.add("request_field_required_added", path, method, f"{prefix} {child}",
                         f"new required request field {child}")
            elif direction == _REQUEST:
                self.add("request_field_optional_added", path, method, f"{prefix} {child}",
                         f"new optional request field {child}")
            else:
                self.add("response_property_added", path, method, f"{prefix} {child}",
                         f"new response property {child}")
        if direction == _RESPONSE:
            for name in base_properties.keys() - candidate_properties.keys():
                child = f"{field}.{name}"
                self.add("response_property_removed", path, method, f"{prefix} {child}",
                         f"response property {child} was removed")
        for name in base_properties.keys() & candidate_properties.keys():
            child = f"{field}.{name}"
            if (direction == _REQUEST and name in candidate_required
                    and name not in base_required):
                self.add("request_field_became_required", path, method, f"{prefix} {child}",
                         f"request field {child} became required")
            self.compare_schema(path, method, prefix, child, base_properties[name],
                                candidate_properties[name], direction, seen)

        if "items" in base and "items" in candidate:
            self.compare_schema(path, method, prefix, f"{field}[]", base["items"],
                                candidate["items"], direction, seen)


def _sort_key(change: Change) -> tuple:
    return (
        change.path,
        -1 if change.method is None else _METHOD_ORDER[change.method],
        change.location,
        change.kind,
        change.message,
    )


def diff_openapi(base: Mapping, candidate: Mapping) -> DiffResult:
    """Return the changes from OpenAPI document ``base`` to ``candidate``.

    Changes are sorted by path, method in :data:`HTTP_METHODS` order,
    location, kind and message, so the result depends only on the
    documents' contents.

    Raises:
        TypeError: When either document is not a mapping.
        ValueError: When a ``$ref`` is not local, circular or unresolved.
    """
    for label, document in (("base", base), ("candidate", candidate)):
        if not isinstance(document, Mapping):
            raise TypeError(f"{label} must be a mapping, got {type(document).__name__}")
    return DiffResult(tuple(_Differ(base, candidate).run()))
