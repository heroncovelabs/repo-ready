"""Compare two OpenAPI 3.x documents and classify their changes.

Pure standard library.  :func:`compare_openapi` walks a supported subset of
an OpenAPI 3.x document -- paths, HTTP methods, parameters, JSON request
bodies and responses -- and returns an :class:`OpenApiDiffReport` holding one
:class:`ChangeRecord` per difference plus a ``has_breaking_changes`` verdict
suitable for a CI gate.

Breaking changes (a client built against ``base`` may fail on ``candidate``):

* a path or an HTTP method is removed;
* a required parameter is added, or an optional one becomes required;
* the request body becomes required;
* a required request field is added, or an optional one becomes required;
* an enum loses values, or a schema changes ``type``;
* a media type or a response status code is removed;
* a response property is removed.

Non-breaking changes: added paths, methods, optional parameters, optional
request fields, response properties, status codes, media types and enum
values, and removed parameters or request fields (the server just stops
reading them).

Schemas are compared recursively through ``properties`` and array
``items``; local ``$ref`` pointers are resolved and recursive schemas are
visited once.  Records sort by path, method, pointer, kind and message, so
the result depends only on the documents' contents.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass

__all__ = [
    "BREAKING",
    "HTTP_METHODS",
    "NON_BREAKING",
    "ChangeRecord",
    "OpenApiDiffReport",
    "compare_openapi",
]

BREAKING = "breaking"
NON_BREAKING = "non_breaking"

#: Keys of an OpenAPI path item that declare operations.
HTTP_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")


@dataclass(frozen=True, order=True)
class ChangeRecord:
    """One difference between two OpenAPI documents.

    ``method`` is the lower-case HTTP method, or ``""`` for path-level
    changes.  ``pointer`` locates the change inside the operation, e.g.
    ``parameters.query.limit``, ``requestBody.application/json.address.city``
    or ``responses.200.application/json.items[].id``; it is ``""`` for path
    and method changes.
    """

    path: str
    method: str
    pointer: str
    kind: str
    severity: str
    message: str

    @property
    def is_breaking(self) -> bool:
        return self.severity == BREAKING

    def to_dict(self) -> dict[str, str]:
        return asdict(self)


@dataclass(frozen=True)
class OpenApiDiffReport:
    """Sorted change records and the gate verdict derived from them."""

    changes: tuple[ChangeRecord, ...]
    has_breaking_changes: bool

    @property
    def breaking_changes(self) -> tuple[ChangeRecord, ...]:
        return tuple(change for change in self.changes if change.is_breaking)

    def to_dict(self) -> dict[str, object]:
        return {
            "has_breaking_changes": self.has_breaking_changes,
            "changes": [change.to_dict() for change in self.changes],
        }


def _mapping(node: object) -> Mapping:
    return node if isinstance(node, Mapping) else {}


class _Differ:
    def __init__(self, base: Mapping, candidate: Mapping) -> None:
        self.base = base
        self.candidate = candidate
        self.changes: list[ChangeRecord] = []
        self.path = ""
        self.method = ""

    def record(self, pointer: str, kind: str, severity: str, message: str) -> None:
        self.changes.append(
            ChangeRecord(self.path, self.method, pointer, kind, severity, message)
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

    def compare(self) -> None:
        base_paths = _mapping(self.base.get("paths"))
        candidate_paths = _mapping(self.candidate.get("paths"))
        for path in sorted(base_paths.keys() | candidate_paths.keys()):
            self.path, self.method = path, ""
            if path not in candidate_paths:
                self.record("", "endpoint_removed", BREAKING, f"path {path} was removed")
            elif path not in base_paths:
                self.record("", "endpoint_added", NON_BREAKING, f"path {path} was added")
            else:
                self.compare_path_item(
                    self.resolve(self.base, base_paths[path]),
                    self.resolve(self.candidate, candidate_paths[path]),
                )

    def compare_path_item(self, base_item: Mapping, candidate_item: Mapping) -> None:
        for method in HTTP_METHODS:
            self.method = method
            route = f"{method.upper()} {self.path}"
            in_base, in_candidate = method in base_item, method in candidate_item
            if in_base and not in_candidate:
                self.record("", "operation_removed", BREAKING, f"operation {route} was removed")
            elif in_candidate and not in_base:
                self.record("", "operation_added", NON_BREAKING, f"operation {route} was added")
            elif in_base:
                base_operation = self.resolve(self.base, base_item[method])
                candidate_operation = self.resolve(self.candidate, candidate_item[method])
                self.compare_parameters(
                    self.parameters(self.base, base_item, base_operation),
                    self.parameters(self.candidate, candidate_item, candidate_operation),
                )
                self.compare_request_body(
                    self.resolve(self.base, base_operation.get("requestBody")),
                    self.resolve(self.candidate, candidate_operation.get("requestBody")),
                )
                self.compare_responses(
                    _mapping(base_operation.get("responses")),
                    _mapping(candidate_operation.get("responses")),
                )

    def parameters(
        self, document: Mapping, item: Mapping, operation: Mapping
    ) -> dict[tuple[str, str], bool]:
        """Map each effective parameter's ``(location, name)`` to whether it is required."""
        result: dict[tuple[str, str], bool] = {}
        for declared in (item.get("parameters"), operation.get("parameters")):
            for entry in declared if isinstance(declared, list) else []:
                parameter = self.resolve(document, entry)
                name, location = parameter.get("name"), parameter.get("in")
                if isinstance(name, str) and isinstance(location, str):
                    required = location == "path" or parameter.get("required") is True
                    result[(location, name)] = required
        return result

    def compare_parameters(
        self, base: dict[tuple[str, str], bool], candidate: dict[tuple[str, str], bool]
    ) -> None:
        for location, name in sorted(base.keys() | candidate.keys()):
            pointer = f"parameters.{location}.{name}"
            label = f"{location} parameter {name!r}"
            if (location, name) not in candidate:
                self.record(pointer, "parameter_removed", NON_BREAKING, f"{label} was removed")
            elif (location, name) not in base:
                if candidate[(location, name)]:
                    self.record(
                        pointer, "required_parameter_added", BREAKING,
                        f"required {label} was added",
                    )
                else:
                    self.record(
                        pointer, "optional_parameter_added", NON_BREAKING,
                        f"optional {label} was added",
                    )
            elif candidate[(location, name)] and not base[(location, name)]:
                self.record(
                    pointer, "parameter_became_required", BREAKING, f"{label} became required"
                )

    def compare_request_body(self, base: Mapping, candidate: Mapping) -> None:
        if candidate.get("required") is True and base.get("required") is not True:
            self.record(
                "requestBody", "request_body_became_required", BREAKING,
                "request body became required",
            )
        self.compare_content(
            "requestBody", _mapping(base.get("content")), _mapping(candidate.get("content")),
            "request",
        )

    def compare_responses(self, base: Mapping, candidate: Mapping) -> None:
        # YAML loaders may parse status codes as integers.
        base = {str(status): response for status, response in base.items()}
        candidate = {str(status): response for status, response in candidate.items()}
        for status in sorted(base.keys() | candidate.keys()):
            pointer = f"responses.{status}"
            base_response, candidate_response = base.get(status), candidate.get(status)
            if candidate_response is None:
                self.record(
                    pointer, "response_status_removed", BREAKING,
                    f"response status {status} was removed",
                )
            elif base_response is None:
                self.record(
                    pointer, "response_status_added", NON_BREAKING,
                    f"response status {status} was added",
                )
            else:
                self.compare_content(
                    pointer,
                    _mapping(self.resolve(self.base, base_response).get("content")),
                    _mapping(self.resolve(self.candidate, candidate_response).get("content")),
                    "response",
                )

    def compare_content(
        self, pointer: str, base: Mapping, candidate: Mapping, direction: str
    ) -> None:
        for media_type in sorted(base.keys() | candidate.keys()):
            media_pointer = f"{pointer}.{media_type}"
            if media_type not in candidate:
                self.record(
                    media_pointer, "media_type_removed", BREAKING,
                    f"{direction} media type {media_type} was removed",
                )
            elif media_type not in base:
                self.record(
                    media_pointer, "media_type_added", NON_BREAKING,
                    f"{direction} media type {media_type} was added",
                )
            else:
                self.compare_schema(
                    media_pointer,
                    _mapping(base[media_type]).get("schema"),
                    _mapping(candidate[media_type]).get("schema"),
                    direction,
                    frozenset(),
                )

    def compare_schema(
        self,
        pointer: str,
        base_node: object,
        candidate_node: object,
        direction: str,
        visited: frozenset[tuple[int, int]],
    ) -> None:
        base = self.resolve(self.base, base_node)
        candidate = self.resolve(self.candidate, candidate_node)
        pair = (id(base), id(candidate))
        if pair in visited:
            return
        visited = visited | {pair}

        if "type" in base and "type" in candidate and base["type"] != candidate["type"]:
            self.record(
                pointer, "type_changed", BREAKING,
                f"{direction} schema type changed from {base['type']!r} to {candidate['type']!r}",
            )
            return
        self.compare_enum(pointer, base.get("enum"), candidate.get("enum"), direction)

        base_properties = _mapping(base.get("properties"))
        candidate_properties = _mapping(candidate.get("properties"))
        base_required = set(base.get("required") or ())
        candidate_required = set(candidate.get("required") or ())
        for name in sorted(base_properties.keys() | candidate_properties.keys()):
            field = f"{pointer}.{name}"
            if direction == "request":
                self.compare_request_field(
                    field, name in base_properties, name in candidate_properties,
                    name in base_required, name in candidate_required,
                )
            elif name not in candidate_properties:
                self.record(
                    field, "response_property_removed", BREAKING,
                    f"response property {name!r} was removed",
                )
            elif name not in base_properties:
                self.record(
                    field, "response_property_added", NON_BREAKING,
                    f"response property {name!r} was added",
                )
            if name in base_properties and name in candidate_properties:
                self.compare_schema(
                    field, base_properties[name], candidate_properties[name], direction, visited
                )

        if "items" in base and "items" in candidate:
            self.compare_schema(
                f"{pointer}[]", base["items"], candidate["items"], direction, visited
            )

    def compare_request_field(
        self,
        pointer: str,
        in_base: bool,
        in_candidate: bool,
        required_in_base: bool,
        required_in_candidate: bool,
    ) -> None:
        name = pointer.rsplit(".", 1)[-1]
        if not in_candidate:
            self.record(
                pointer, "request_property_removed", NON_BREAKING,
                f"request field {name!r} was removed",
            )
        elif not in_base:
            if required_in_candidate:
                self.record(
                    pointer, "required_request_property_added", BREAKING,
                    f"required request field {name!r} was added",
                )
            else:
                self.record(
                    pointer, "optional_request_property_added", NON_BREAKING,
                    f"optional request field {name!r} was added",
                )
        elif required_in_candidate and not required_in_base:
            self.record(
                pointer, "request_property_became_required", BREAKING,
                f"request field {name!r} became required",
            )

    def compare_enum(
        self, pointer: str, base: object, candidate: object, direction: str
    ) -> None:
        if not isinstance(base, list) or not isinstance(candidate, list):
            return
        removed = [value for value in base if value not in candidate]
        added = [value for value in candidate if value not in base]
        if removed:
            self.record(
                pointer, "enum_narrowed", BREAKING,
                f"{direction} enum values removed: {sorted(map(repr, removed))}",
            )
        if added:
            self.record(
                pointer, "enum_widened", NON_BREAKING,
                f"{direction} enum values added: {sorted(map(repr, added))}",
            )


def compare_openapi(base: Mapping, candidate: Mapping) -> OpenApiDiffReport:
    """Compare OpenAPI document ``base`` with ``candidate``.

    Args:
        base: The currently published document, as parsed JSON/YAML.
        candidate: The proposed document.

    Returns:
        The sorted change records and whether any of them is breaking.

    Raises:
        TypeError: When either document is not a mapping.
        ValueError: When a ``$ref`` is not local, cannot be resolved or only
            points back to itself through other ``$ref`` pointers.
    """
    for label, document in (("base", base), ("candidate", candidate)):
        if not isinstance(document, Mapping):
            raise TypeError(f"{label} must be a mapping, got {type(document).__name__}")
    differ = _Differ(base, candidate)
    differ.compare()
    changes = tuple(sorted(differ.changes))
    return OpenApiDiffReport(
        changes=changes,
        has_breaking_changes=any(change.is_breaking for change in changes),
    )
