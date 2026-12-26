"""Compare two OpenAPI 3.x documents and classify each change as breaking or not.

Pure standard library.  :func:`compare_openapi` walks the ``paths`` of a base
and a candidate document and reports one :class:`ApiChange` per difference
in this subset of the specification:

* paths and HTTP methods: removing either is breaking, adding is not;
* parameters (path-level merged with operation-level, keyed by ``in`` and
  ``name``): a new required parameter, or an optional one that became
  required, is breaking; a new optional parameter is not;
* request body schemas (per media type kept in both documents): a new
  required field, or an optional one that became required, is breaking; a
  new optional field is not;
* enums of parameter and request body schemas: removing accepted values (or
  adding an enum where there was none) is breaking, adding values is not;
* response status codes: removing one is breaking, adding one is not;
* response body schemas (per media type kept in both documents): removing a
  property is breaking, adding one is not.

Schemas are compared recursively through ``properties`` and array ``items``,
following local ``$ref`` pointers.  Fields added in the candidate are not
descended into, so required fields inside a new optional object are only
reported as that optional field.

Changes are sorted by path, method in :data:`HTTP_METHODS` order, location
and kind, so the result depends only on the documents' contents.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass

__all__ = [
    "BREAKING",
    "CHANGE_SEVERITY",
    "HTTP_METHODS",
    "NON_BREAKING",
    "ApiChange",
    "OpenApiDiff",
    "compare_openapi",
]

BREAKING = "breaking"
NON_BREAKING = "non_breaking"

#: Severity of every change kind this module reports.
CHANGE_SEVERITY = {
    "endpoint_removed": BREAKING,
    "endpoint_added": NON_BREAKING,
    "method_removed": BREAKING,
    "method_added": NON_BREAKING,
    "required_parameter_added": BREAKING,
    "optional_parameter_added": NON_BREAKING,
    "required_request_field_added": BREAKING,
    "optional_request_field_added": NON_BREAKING,
    "enum_narrowed": BREAKING,
    "enum_widened": NON_BREAKING,
    "response_status_removed": BREAKING,
    "response_status_added": NON_BREAKING,
    "response_property_removed": BREAKING,
    "response_property_added": NON_BREAKING,
}

#: Keys of an OpenAPI path item that declare operations.
HTTP_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")
_METHOD_ORDER = {method: index for index, method in enumerate(HTTP_METHODS)}


@dataclass(frozen=True)
class ApiChange:
    """One difference between the base and candidate documents.

    ``method`` is the lower-case HTTP method, ``None`` for endpoint changes.
    ``location`` names what changed inside the operation, such as
    ``query.limit``, ``request.application/json.address.zip`` or
    ``response.200.application/json.items[].id``; it is empty for endpoint
    and method changes.
    """

    path: str
    method: str | None
    location: str
    kind: str
    severity: str
    message: str

    @property
    def is_breaking(self) -> bool:
        return self.severity == BREAKING

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class OpenApiDiff:
    """All changes between two documents, in deterministic order."""

    changes: tuple[ApiChange, ...]

    @property
    def has_breaking_changes(self) -> bool:
        return any(change.is_breaking for change in self.changes)

    @property
    def breaking_changes(self) -> tuple[ApiChange, ...]:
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


def _sort_key(change: ApiChange) -> tuple:
    return (
        change.path,
        -1 if change.method is None else _METHOD_ORDER[change.method],
        change.location,
        change.kind,
    )


class _Comparator:
    def __init__(self, base: Mapping, candidate: Mapping) -> None:
        self.base = base
        self.candidate = candidate
        self.changes: list[ApiChange] = []

    def emit(self, kind: str, path: str, method: str | None, location: str, message: str) -> None:
        self.changes.append(
            ApiChange(path, method, location, kind, CHANGE_SEVERITY[kind], message)
        )

    def resolve_pair(
        self, old: object, new: object, seen: frozenset
    ) -> tuple[Mapping, Mapping, frozenset] | None:
        """Resolve a base/candidate schema pair, or ``None`` if not comparable."""
        old = _resolve(self.base, old)
        new = _resolve(self.candidate, new)
        if not isinstance(old, Mapping) or not isinstance(new, Mapping):
            return None
        pair = (id(old), id(new))
        if pair in seen:
            return None
        return old, new, seen | {pair}

    def compare(self) -> None:
        old_paths = _mapping(self.base.get("paths"))
        new_paths = _mapping(self.candidate.get("paths"))
        for path in sorted(old_paths.keys() | new_paths.keys()):
            if path not in new_paths:
                self.emit("endpoint_removed", path, None, "", f"path {path} was removed")
            elif path not in old_paths:
                self.emit("endpoint_added", path, None, "", f"path {path} was added")
            else:
                self.compare_path_item(path, _mapping(old_paths[path]), _mapping(new_paths[path]))

    def compare_path_item(self, path: str, old_item: Mapping, new_item: Mapping) -> None:
        for method in HTTP_METHODS:
            route = f"{method.upper()} {path}"
            if method in old_item and method not in new_item:
                self.emit("method_removed", path, method, "", f"operation {route} was removed")
            elif method in new_item and method not in old_item:
                self.emit("method_added", path, method, "", f"operation {route} was added")
            elif method in old_item:
                self.compare_parameters(path, method, old_item, new_item)
                old_operation = _mapping(old_item[method])
                new_operation = _mapping(new_item[method])
                self.compare_request_body(path, method, old_operation, new_operation)
                self.compare_responses(path, method, old_operation, new_operation)

    def parameters(self, document: Mapping, item: Mapping, method: str) -> dict[tuple[str, str], Mapping]:
        """Map each effective parameter's ``(in, name)`` to its resolved object."""
        declared = [
            *(item.get("parameters") or []),
            *(_mapping(item[method]).get("parameters") or []),
        ]
        result: dict[tuple[str, str], Mapping] = {}
        for entry in declared:
            parameter = _mapping(_resolve(document, entry))
            result[(str(parameter.get("in")), str(parameter.get("name")))] = parameter
        return result

    def compare_parameters(self, path: str, method: str, old_item: Mapping, new_item: Mapping) -> None:
        old_parameters = self.parameters(self.base, old_item, method)
        new_parameters = self.parameters(self.candidate, new_item, method)
        route = f"{method.upper()} {path}"
        for key in sorted(new_parameters):
            location, name = key
            where = f"{location}.{name}"
            new_parameter = new_parameters[key]
            required = location == "path" or new_parameter.get("required") is True
            if key not in old_parameters:
                kind = "required_parameter_added" if required else "optional_parameter_added"
                state = "required" if required else "optional"
                self.emit(kind, path, method, where, f"{route} added {state} {location} parameter {name!r}")
                continue
            old_parameter = old_parameters[key]
            was_required = location == "path" or old_parameter.get("required") is True
            if required and not was_required:
                self.emit(
                    "required_parameter_added", path, method, where,
                    f"{route} now requires {location} parameter {name!r}",
                )
            schemas = self.resolve_pair(old_parameter.get("schema"), new_parameter.get("schema"), frozenset())
            if schemas is not None:
                self.compare_enum(path, method, where, schemas[0], schemas[1])

    def compare_enum(self, path: str, method: str, where: str, old: Mapping, new: Mapping) -> None:
        old_enum, new_enum = old.get("enum"), new.get("enum")
        if not isinstance(new_enum, list):
            if isinstance(old_enum, list):
                self.emit("enum_widened", path, method, where, f"{where} no longer restricts values to an enum")
            return
        if not isinstance(old_enum, list):
            self.emit("enum_narrowed", path, method, where, f"{where} now only accepts {new_enum!r}")
            return
        removed = [value for value in old_enum if value not in new_enum]
        added = [value for value in new_enum if value not in old_enum]
        if removed:
            self.emit("enum_narrowed", path, method, where, f"{where} no longer accepts {removed!r}")
        elif added:
            self.emit("enum_widened", path, method, where, f"{where} now also accepts {added!r}")

    def compare_request_body(self, path: str, method: str, old_operation: Mapping, new_operation: Mapping) -> None:
        old_content = _mapping(_mapping(_resolve(self.base, old_operation.get("requestBody"))).get("content"))
        new_content = _mapping(_mapping(_resolve(self.candidate, new_operation.get("requestBody"))).get("content"))
        for media in sorted(old_content.keys() & new_content.keys()):
            self.compare_request_schema(
                path, method, f"request.{media}",
                _mapping(old_content[media]).get("schema"),
                _mapping(new_content[media]).get("schema"),
                frozenset(),
            )

    def compare_request_schema(
        self, path: str, method: str, where: str, old: object, new: object, seen: frozenset
    ) -> None:
        schemas = self.resolve_pair(old, new, seen)
        if schemas is None:
            return
        old, new, seen = schemas
        self.compare_enum(path, method, where, old, new)
        old_properties = _mapping(old.get("properties"))
        new_properties = _mapping(new.get("properties"))
        old_required = set(old.get("required") or [])
        new_required = set(new.get("required") or [])
        for name in sorted(new_properties):
            field = f"{where}.{name}"
            if name not in old_properties:
                if name in new_required:
                    self.emit("required_request_field_added", path, method, field, f"required request field {field} was added")
                else:
                    self.emit("optional_request_field_added", path, method, field, f"optional request field {field} was added")
                continue
            if name in new_required and name not in old_required:
                self.emit("required_request_field_added", path, method, field, f"request field {field} became required")
            self.compare_request_schema(path, method, field, old_properties[name], new_properties[name], seen)
        if "items" in old and "items" in new:
            self.compare_request_schema(path, method, f"{where}[]", old["items"], new["items"], seen)

    def compare_responses(self, path: str, method: str, old_operation: Mapping, new_operation: Mapping) -> None:
        # Status codes may be written as integers when a document is built in Python.
        old_responses = {str(code): response for code, response in _mapping(old_operation.get("responses")).items()}
        new_responses = {str(code): response for code, response in _mapping(new_operation.get("responses")).items()}
        route = f"{method.upper()} {path}"
        for status in sorted(old_responses.keys() | new_responses.keys()):
            old_response = old_responses.get(status)
            new_response = new_responses.get(status)
            where = f"response.{status}"
            if new_response is None:
                self.emit("response_status_removed", path, method, where, f"{route} no longer returns {status}")
                continue
            if old_response is None:
                self.emit("response_status_added", path, method, where, f"{route} now also returns {status}")
                continue
            old_content = _mapping(_mapping(_resolve(self.base, old_response)).get("content"))
            new_content = _mapping(_mapping(_resolve(self.candidate, new_response)).get("content"))
            for media in sorted(old_content.keys() & new_content.keys()):
                self.compare_response_schema(
                    path, method, f"{where}.{media}",
                    _mapping(old_content[media]).get("schema"),
                    _mapping(new_content[media]).get("schema"),
                    frozenset(),
                )

    def compare_response_schema(
        self, path: str, method: str, where: str, old: object, new: object, seen: frozenset
    ) -> None:
        schemas = self.resolve_pair(old, new, seen)
        if schemas is None:
            return
        old, new, seen = schemas
        old_properties = _mapping(old.get("properties"))
        new_properties = _mapping(new.get("properties"))
        for name in sorted(old_properties.keys() | new_properties.keys()):
            field = f"{where}.{name}"
            if name not in new_properties:
                self.emit("response_property_removed", path, method, field, f"response property {field} was removed")
            elif name not in old_properties:
                self.emit("response_property_added", path, method, field, f"response property {field} was added")
            else:
                self.compare_response_schema(path, method, field, old_properties[name], new_properties[name], seen)
        if "items" in old and "items" in new:
            self.compare_response_schema(path, method, f"{where}[]", old["items"], new["items"], seen)


def compare_openapi(base: Mapping, candidate: Mapping) -> OpenApiDiff:
    """Compare OpenAPI document ``base`` with ``candidate``.

    Args:
        base: The current document, as a mapping (e.g. from :func:`json.loads`).
        candidate: The proposed document.

    Returns:
        The changes, sorted by path, method, location and kind, with a
        ``has_breaking_changes`` verdict for gating.

    Raises:
        TypeError: When a document is not a mapping.
        ValueError: When a ``$ref`` is not local, is circular or cannot be
            resolved.
    """
    for label, document in (("base", base), ("candidate", candidate)):
        if not isinstance(document, Mapping):
            raise TypeError(f"{label} must be a mapping, got {type(document).__name__}")
    comparator = _Comparator(base, candidate)
    comparator.compare()
    return OpenApiDiff(tuple(sorted(comparator.changes, key=_sort_key)))
