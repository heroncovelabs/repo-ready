"""Compare two OpenAPI 3.x documents and classify each change as breaking or not.

Pure standard library.  :func:`diff_openapi` walks a supported subset of a
base and a candidate OpenAPI document, both plain dicts as returned by
:func:`json.loads`:

* ``paths`` and their HTTP methods: a removed path or method is breaking,
  an added one is not.
* Parameters, keyed by ``(in, name)`` with path-level parameters overridden
  by the operation's own: a new required parameter, or an optional one that
  became required, is breaking; a new optional parameter is not.  Path
  parameters are always required.
* ``requestBody`` schemas per media type: a new required field, an optional
  field that became required, a narrowed enum or a changed type is
  breaking; a new optional field or a widened enum is not.
* ``responses`` per status code and media type: a removed status code,
  removed property, property that became optional, widened enum or changed
  type is breaking; an added status code or property is not.

Schemas are compared recursively through ``properties`` and array
``items``, so nested fields are reported with dotted locations such as
``user.address.zip`` or ``items[].id``.  Local ``$ref`` pointers are
resolved; a recursive schema is compared once per pair of nodes.

Changes are sorted by path, method, location and kind, so the report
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
    "DiffReport",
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

    ``method`` is the lower-case HTTP method, or ``""`` for a path-level
    change.  ``location`` names the parameter, body field or response
    property within the operation, or is ``""`` for the operation itself.
    """

    path: str
    method: str
    location: str
    kind: str
    severity: str
    message: str

    @property
    def is_breaking(self) -> bool:
        return self.severity == BREAKING


@dataclass(frozen=True)
class DiffReport:
    """The sorted changes between two documents and the gate verdict."""

    changes: tuple[Change, ...]

    @property
    def breaking_changes(self) -> tuple[Change, ...]:
        return tuple(change for change in self.changes if change.is_breaking)

    @property
    def has_breaking_changes(self) -> bool:
        return any(change.is_breaking for change in self.changes)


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


def _mapping(value: object) -> Mapping:
    return value if isinstance(value, Mapping) else {}


def _join(prefix: str, name: str) -> str:
    return f"{prefix}.{name}" if prefix else name


class _Differ:
    def __init__(self, base: Mapping, candidate: Mapping) -> None:
        self.base = base
        self.candidate = candidate
        self.changes: list[Change] = []
        self.path = ""
        self.method = ""

    def emit(self, location: str, kind: str, severity: str, message: str) -> None:
        self.changes.append(Change(self.path, self.method, location, kind, severity, message))

    def diff(self) -> None:
        base_paths = _mapping(self.base.get("paths"))
        candidate_paths = _mapping(self.candidate.get("paths"))
        for path in sorted(set(base_paths) | set(candidate_paths)):
            self.path, self.method = path, ""
            if path not in candidate_paths:
                self.emit("", "path_removed", BREAKING, f"path {path} was removed")
            elif path not in base_paths:
                self.emit("", "path_added", NON_BREAKING, f"path {path} was added")
            else:
                self.diff_path_item(
                    _mapping(_resolve(self.base, base_paths[path])),
                    _mapping(_resolve(self.candidate, candidate_paths[path])),
                )

    def diff_path_item(self, base_item: Mapping, candidate_item: Mapping) -> None:
        for method in HTTP_METHODS:
            if method not in base_item and method not in candidate_item:
                continue
            self.method = method
            route = f"{method.upper()} {self.path}"
            if method not in candidate_item:
                self.emit("", "method_removed", BREAKING, f"operation {route} was removed")
            elif method not in base_item:
                self.emit("", "method_added", NON_BREAKING, f"operation {route} was added")
            else:
                base_operation = _mapping(base_item[method])
                candidate_operation = _mapping(candidate_item[method])
                self.diff_parameters(
                    self.parameters(self.base, base_item, base_operation),
                    self.parameters(self.candidate, candidate_item, candidate_operation),
                )
                self.diff_request_body(
                    _mapping(_resolve(self.base, base_operation.get("requestBody"))),
                    _mapping(_resolve(self.candidate, candidate_operation.get("requestBody"))),
                )
                self.diff_responses(
                    _mapping(base_operation.get("responses")),
                    _mapping(candidate_operation.get("responses")),
                )

    @staticmethod
    def parameters(
        document: Mapping, item: Mapping, operation: Mapping
    ) -> dict[tuple[str, str], Mapping]:
        """Map each effective parameter's ``(in, name)`` to its definition."""
        result: dict[tuple[str, str], Mapping] = {}
        for declared in (item.get("parameters"), operation.get("parameters")):
            for entry in declared or ():
                parameter = _mapping(_resolve(document, entry))
                result[(str(parameter.get("in")), str(parameter.get("name")))] = parameter
        return result

    def diff_parameters(
        self,
        base_parameters: dict[tuple[str, str], Mapping],
        candidate_parameters: dict[tuple[str, str], Mapping],
    ) -> None:
        def required(key: tuple[str, str], parameter: Mapping) -> bool:
            return key[0] == "path" or parameter.get("required") is True

        for key in sorted(set(base_parameters) | set(candidate_parameters)):
            location = f"parameter {key[0]}.{key[1]}"
            if key not in candidate_parameters:
                self.emit(location, "parameter_removed", NON_BREAKING,
                          f"{key[0]} parameter {key[1]!r} was removed")
                continue
            candidate_parameter = candidate_parameters[key]
            now_required = required(key, candidate_parameter)
            if key not in base_parameters:
                if now_required:
                    self.emit(location, "required_parameter_added", BREAKING,
                              f"required {key[0]} parameter {key[1]!r} was added")
                else:
                    self.emit(location, "optional_parameter_added", NON_BREAKING,
                              f"optional {key[0]} parameter {key[1]!r} was added")
                continue
            base_parameter = base_parameters[key]
            if now_required and not required(key, base_parameter):
                self.emit(location, "parameter_became_required", BREAKING,
                          f"{key[0]} parameter {key[1]!r} became required")
            self.diff_schema(base_parameter.get("schema"), candidate_parameter.get("schema"),
                             location, "", _REQUEST, set())

    def diff_request_body(self, base_body: Mapping, candidate_body: Mapping) -> None:
        if candidate_body.get("required") is True and base_body.get("required") is not True:
            self.emit("request", "request_body_became_required", BREAKING,
                      "request body became required")
        self.diff_content(_mapping(base_body.get("content")),
                          _mapping(candidate_body.get("content")), "request", _REQUEST)

    def diff_responses(self, base_responses: Mapping, candidate_responses: Mapping) -> None:
        base = {str(code): response for code, response in base_responses.items()}
        candidate = {str(code): response for code, response in candidate_responses.items()}
        for code in sorted(set(base) | set(candidate)):
            location = f"response {code}"
            if code not in candidate:
                self.emit(location, "response_removed", BREAKING,
                          f"response status {code} was removed")
            elif code not in base:
                self.emit(location, "response_added", NON_BREAKING,
                          f"response status {code} was added")
            else:
                self.diff_content(
                    _mapping(_mapping(_resolve(self.base, base[code])).get("content")),
                    _mapping(_mapping(_resolve(self.candidate, candidate[code])).get("content")),
                    location,
                    _RESPONSE,
                )

    def diff_content(
        self, base_content: Mapping, candidate_content: Mapping, prefix: str, direction: str
    ) -> None:
        for media_type in sorted(set(base_content) | set(candidate_content)):
            location = f"{prefix} {media_type}"
            if media_type not in candidate_content:
                self.emit(location, "media_type_removed", BREAKING,
                          f"{prefix} media type {media_type} was removed")
            elif media_type not in base_content:
                self.emit(location, "media_type_added", NON_BREAKING,
                          f"{prefix} media type {media_type} was added")
            else:
                self.diff_schema(
                    _mapping(base_content[media_type]).get("schema"),
                    _mapping(candidate_content[media_type]).get("schema"),
                    location, "", direction, set(),
                )

    def diff_schema(
        self,
        base_schema: object,
        candidate_schema: object,
        prefix: str,
        field: str,
        direction: str,
        seen: set[tuple[int, int]],
    ) -> None:
        base = _mapping(_resolve(self.base, base_schema))
        candidate = _mapping(_resolve(self.candidate, candidate_schema))
        if (id(base), id(candidate)) in seen:
            return
        seen = seen | {(id(base), id(candidate))}
        location = f"{prefix} {field}" if field else prefix
        label = f"{direction} field {field!r}" if field else f"{direction} schema"

        if "type" in base and "type" in candidate and base["type"] != candidate["type"]:
            self.emit(location, "type_changed", BREAKING,
                      f"{label} type changed from {base['type']!r} to {candidate['type']!r}")
        self.diff_enum(base.get("enum"), candidate.get("enum"), location, label, direction)

        base_properties = _mapping(base.get("properties"))
        candidate_properties = _mapping(candidate.get("properties"))
        base_required = set(base.get("required") or ())
        candidate_required = set(candidate.get("required") or ())
        for name in sorted(set(base_properties) | set(candidate_properties)):
            child = _join(field, name)
            child_location = f"{prefix} {child}"
            if name not in candidate_properties:
                if direction == _RESPONSE:
                    self.emit(child_location, "response_property_removed", BREAKING,
                              f"response property {child!r} was removed")
                else:
                    self.emit(child_location, "request_field_removed", NON_BREAKING,
                              f"request field {child!r} was removed")
            elif name not in base_properties:
                if direction == _RESPONSE:
                    self.emit(child_location, "response_property_added", NON_BREAKING,
                              f"response property {child!r} was added")
                elif name in candidate_required:
                    self.emit(child_location, "required_request_field_added", BREAKING,
                              f"required request field {child!r} was added")
                else:
                    self.emit(child_location, "optional_request_field_added", NON_BREAKING,
                              f"optional request field {child!r} was added")
            else:
                was_required = name in base_required
                is_required = name in candidate_required
                if direction == _REQUEST and is_required and not was_required:
                    self.emit(child_location, "request_field_became_required", BREAKING,
                              f"request field {child!r} became required")
                elif direction == _RESPONSE and was_required and not is_required:
                    self.emit(child_location, "response_property_became_optional", BREAKING,
                              f"response property {child!r} became optional")
                self.diff_schema(base_properties[name], candidate_properties[name],
                                 prefix, child, direction, seen)

        if "items" in base and "items" in candidate:
            self.diff_schema(base["items"], candidate["items"],
                             prefix, f"{field}[]", direction, seen)

    def diff_enum(
        self, base_enum: object, candidate_enum: object, location: str, label: str, direction: str
    ) -> None:
        if not isinstance(base_enum, list) or not isinstance(candidate_enum, list):
            return
        removed = sorted(repr(value) for value in base_enum if value not in candidate_enum)
        added = sorted(repr(value) for value in candidate_enum if value not in base_enum)
        # Clients send request values and receive response values, so fewer
        # accepted request values or more possible response values break them.
        if removed:
            severity = BREAKING if direction == _REQUEST else NON_BREAKING
            self.emit(location, "enum_narrowed", severity,
                      f"{label} enum no longer allows {', '.join(removed)}")
        if added:
            severity = BREAKING if direction == _RESPONSE else NON_BREAKING
            self.emit(location, "enum_widened", severity,
                      f"{label} enum now also allows {', '.join(added)}")


def diff_openapi(base: Mapping, candidate: Mapping) -> DiffReport:
    """Return the changes from OpenAPI document ``base`` to ``candidate``.

    Args:
        base: The current document, as a dict.
        candidate: The proposed document, as a dict.

    Returns:
        A :class:`DiffReport` whose ``changes`` are sorted by path, method,
        location and kind, and whose ``has_breaking_changes`` is ``True``
        when any change is breaking.

    Raises:
        TypeError: When a document is not a mapping.
        ValueError: When a ``$ref`` is not local, circular or unresolved.
    """
    for label, document in (("base", base), ("candidate", candidate)):
        if not isinstance(document, Mapping):
            raise TypeError(f"{label} must be a mapping, got {type(document).__name__}")
    differ = _Differ(base, candidate)
    differ.diff()
    return DiffReport(tuple(sorted(differ.changes)))
