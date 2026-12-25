"""Compare two OpenAPI 3.x documents and classify each change as breaking or not.

Pure standard library.  :func:`diff_openapi` walks a subset of the spec that
matters for client compatibility:

* ``paths`` and their HTTP methods: a removed path or method is breaking, an
  added one is not.
* Operation parameters, identified by ``in`` and ``name`` and merged from the
  path item and the operation: a new required parameter, or an optional one
  that became required, is breaking; a new optional parameter and a removed
  parameter are not.  Path parameters are always required.
* ``requestBody`` schemas per media type: a new required field, a field that
  became required, a changed ``type`` and a narrowed ``enum`` are breaking;
  a new optional field, a removed field and a widened ``enum`` are not.
* ``responses`` status codes and their schemas per media type: a removed
  status code, a removed property, a changed ``type`` and a narrowed ``enum``
  are breaking; a new status code, a new property and a widened ``enum`` are
  not.

Schemas are compared recursively through ``properties`` and array ``items``;
local ``$ref`` pointers (``#/components/schemas/User``) are resolved and
recursive schemas are visited once.  A removed media type is breaking and an
added one is not.

Change records are sorted by path, method, location and kind, so the result
depends only on the documents' contents.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

__all__ = [
    "BREAKING",
    "HTTP_METHODS",
    "NON_BREAKING",
    "Change",
    "DiffResult",
    "diff_openapi",
]

BREAKING = "breaking"
NON_BREAKING = "non-breaking"

#: Keys of an OpenAPI path item that declare operations.
HTTP_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")

_REQUEST = "request"
_RESPONSE = "response"


@dataclass(frozen=True, order=True)
class Change:
    """One difference between the base and candidate documents.

    ``method`` is the lower-case HTTP method, or ``""`` for path-level
    changes.  ``location`` names the parameter, request body or response the
    change is in, followed by the field path within its schema (``$`` is the
    schema root), or is ``""`` for path and method changes.
    """

    path: str
    method: str
    location: str
    kind: str
    severity: str
    message: str

    @property
    def breaking(self) -> bool:
        return self.severity == BREAKING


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


class _Differ:
    def __init__(self, base: Mapping, candidate: Mapping) -> None:
        self.base = base
        self.candidate = candidate
        self.changes: list[Change] = []

    def add(
        self, severity: str, kind: str, path: str, method: str, location: str, message: str
    ) -> None:
        self.changes.append(Change(path, method, location, kind, severity, message))

    def run(self) -> None:
        base_paths = _mapping(self.base.get("paths"))
        candidate_paths = _mapping(self.candidate.get("paths"))
        for path in sorted(base_paths.keys() | candidate_paths.keys()):
            if path not in candidate_paths:
                self.add(BREAKING, "endpoint_removed", path, "", "", f"path {path} was removed")
            elif path not in base_paths:
                self.add(NON_BREAKING, "endpoint_added", path, "", "", f"path {path} was added")
            else:
                self.diff_path_item(
                    path,
                    _resolve(self.base, base_paths[path]),
                    _resolve(self.candidate, candidate_paths[path]),
                )

    def diff_path_item(self, path: str, base_item: Mapping, candidate_item: Mapping) -> None:
        for method in HTTP_METHODS:
            route = f"{method.upper()} {path}"
            if method in base_item and method not in candidate_item:
                self.add(
                    BREAKING, "operation_removed", path, method, "",
                    f"operation {route} was removed",
                )
            elif method in candidate_item and method not in base_item:
                self.add(
                    NON_BREAKING, "operation_added", path, method, "",
                    f"operation {route} was added",
                )
            elif method in base_item:
                base_operation = _mapping(base_item[method])
                candidate_operation = _mapping(candidate_item[method])
                self.diff_parameters(
                    path, method,
                    self.parameters(self.base, base_item, method),
                    self.parameters(self.candidate, candidate_item, method),
                )
                self.diff_content(
                    path, method, _REQUEST, "request",
                    _mapping(_resolve(self.base, base_operation.get("requestBody")).get("content")),
                    _mapping(
                        _resolve(self.candidate, candidate_operation.get("requestBody")).get("content")
                    ),
                )
                self.diff_responses(
                    path, method,
                    _mapping(base_operation.get("responses")),
                    _mapping(candidate_operation.get("responses")),
                )

    @staticmethod
    def parameters(document: Mapping, item: Mapping, method: str) -> dict[tuple[str, str], bool]:
        """Map each effective parameter's ``(in, name)`` to whether it is required."""
        result: dict[tuple[str, str], bool] = {}
        declared = [
            *(item.get("parameters") or []),
            *(_mapping(item[method]).get("parameters") or []),
        ]
        for entry in declared:
            parameter = _resolve(document, entry)
            location, name = parameter.get("in"), parameter.get("name")
            if isinstance(location, str) and isinstance(name, str):
                result[(location, name)] = location == "path" or parameter.get("required") is True
        return result

    def diff_parameters(
        self,
        path: str,
        method: str,
        base_parameters: dict[tuple[str, str], bool],
        candidate_parameters: dict[tuple[str, str], bool],
    ) -> None:
        for key in sorted(base_parameters.keys() | candidate_parameters.keys()):
            location, name = key
            where = f"parameter {location}:{name}"
            if key not in candidate_parameters:
                self.add(
                    NON_BREAKING, "parameter_removed", path, method, where,
                    f"{location} parameter {name!r} was removed",
                )
            elif key not in base_parameters:
                if candidate_parameters[key]:
                    self.add(
                        BREAKING, "required_parameter_added", path, method, where,
                        f"required {location} parameter {name!r} was added",
                    )
                else:
                    self.add(
                        NON_BREAKING, "optional_parameter_added", path, method, where,
                        f"optional {location} parameter {name!r} was added",
                    )
            elif candidate_parameters[key] and not base_parameters[key]:
                self.add(
                    BREAKING, "parameter_became_required", path, method, where,
                    f"{location} parameter {name!r} became required",
                )

    def diff_responses(
        self, path: str, method: str, base_responses: Mapping, candidate_responses: Mapping
    ) -> None:
        # YAML loaders may parse status codes as integers.
        base_responses = {str(status): value for status, value in base_responses.items()}
        candidate_responses = {str(status): value for status, value in candidate_responses.items()}
        for status in sorted(base_responses.keys() | candidate_responses.keys()):
            where = f"response {status}"
            base_response = base_responses.get(status)
            candidate_response = candidate_responses.get(status)
            if candidate_response is None:
                self.add(
                    BREAKING, "response_status_removed", path, method, where,
                    f"response status {status} was removed",
                )
            elif base_response is None:
                self.add(
                    NON_BREAKING, "response_status_added", path, method, where,
                    f"response status {status} was added",
                )
            else:
                self.diff_content(
                    path, method, _RESPONSE, where,
                    _mapping(_resolve(self.base, base_response).get("content")),
                    _mapping(_resolve(self.candidate, candidate_response).get("content")),
                )

    def diff_content(
        self,
        path: str,
        method: str,
        direction: str,
        where: str,
        base_content: Mapping,
        candidate_content: Mapping,
    ) -> None:
        for media_type in sorted(base_content.keys() | candidate_content.keys()):
            location = f"{where} {media_type}"
            if media_type not in candidate_content:
                self.add(
                    BREAKING, f"{direction}_media_type_removed", path, method, location,
                    f"{where} media type {media_type} was removed",
                )
            elif media_type not in base_content:
                self.add(
                    NON_BREAKING, f"{direction}_media_type_added", path, method, location,
                    f"{where} media type {media_type} was added",
                )
            else:
                self.diff_schema(
                    path, method, direction, location, "$",
                    _mapping(base_content[media_type]).get("schema"),
                    _mapping(candidate_content[media_type]).get("schema"),
                    set(),
                )

    def diff_schema(
        self,
        path: str,
        method: str,
        direction: str,
        where: str,
        field: str,
        base_schema: object,
        candidate_schema: object,
        visited: set[tuple[int, int]],
    ) -> None:
        base = _resolve(self.base, base_schema)
        candidate = _resolve(self.candidate, candidate_schema)
        if (id(base), id(candidate)) in visited:
            return
        visited = visited | {(id(base), id(candidate))}
        location = f"{where} {field}"

        def add(severity: str, kind: str, message: str) -> None:
            self.add(severity, kind, path, method, location, f"{direction} {field}: {message}")

        if "type" in base and "type" in candidate and base["type"] != candidate["type"]:
            add(BREAKING, "type_changed", f"type changed from {base['type']!r} to {candidate['type']!r}")

        base_enum, candidate_enum = base.get("enum"), candidate.get("enum")
        if candidate_enum is not None:
            removed = [] if base_enum is None else [v for v in base_enum if v not in candidate_enum]
            if base_enum is None or removed:
                detail = "enum constraint added" if base_enum is None else f"enum values removed: {removed!r}"
                add(BREAKING, "enum_narrowed", detail)
            added = [] if base_enum is None else [v for v in candidate_enum if v not in base_enum]
            if added:
                add(NON_BREAKING, "enum_widened", f"enum values added: {added!r}")
        elif base_enum is not None:
            add(NON_BREAKING, "enum_widened", "enum constraint removed")

        base_properties = _mapping(base.get("properties"))
        candidate_properties = _mapping(candidate.get("properties"))
        base_required = set(base.get("required") or [])
        candidate_required = set(candidate.get("required") or [])
        for name in sorted(base_properties.keys() | candidate_properties.keys()):
            child = f"{field}.{name}"
            child_location = f"{where} {child}"
            if name not in candidate_properties:
                severity = BREAKING if direction == _RESPONSE else NON_BREAKING
                self.add(
                    severity, f"{direction}_property_removed", path, method, child_location,
                    f"{direction} property {child} was removed",
                )
            elif name not in base_properties:
                if direction == _REQUEST and name in candidate_required:
                    self.add(
                        BREAKING, "request_required_property_added", path, method,
                        child_location, f"required request property {child} was added",
                    )
                else:
                    self.add(
                        NON_BREAKING, f"{direction}_property_added", path, method,
                        child_location, f"{direction} property {child} was added",
                    )
            else:
                if direction == _REQUEST and name in candidate_required - base_required:
                    self.add(
                        BREAKING, "request_property_became_required", path, method,
                        child_location, f"request property {child} became required",
                    )
                self.diff_schema(
                    path, method, direction, where, child,
                    base_properties[name], candidate_properties[name], visited,
                )

        if "items" in base and "items" in candidate:
            self.diff_schema(
                path, method, direction, where, f"{field}[]",
                base["items"], candidate["items"], visited,
            )


def diff_openapi(base: Mapping, candidate: Mapping) -> DiffResult:
    """Compare OpenAPI 3.x document ``base`` with its proposed ``candidate``.

    Args:
        base: The currently published document, as parsed JSON or YAML.
        candidate: The proposed document.

    Returns:
        The sorted change records; ``has_breaking_changes`` is the gate verdict.

    Raises:
        TypeError: When a document is not a mapping.
        ValueError: When a ``$ref`` is not local, cannot be resolved or only
            points to other ``$ref`` pointers in a cycle.
    """
    for label, document in (("base", base), ("candidate", candidate)):
        if not isinstance(document, Mapping):
            raise TypeError(f"{label} must be a mapping, got {type(document).__name__}")
    differ = _Differ(base, candidate)
    differ.run()
    return DiffResult(tuple(sorted(differ.changes)))
