"""Compare two OpenAPI 3.x documents and classify their changes.

Pure standard library.  :func:`diff_openapi` compares a base document with a
candidate and returns an :class:`OpenApiDiff` holding every detected change
and a ``has_breaking_changes`` gate verdict.  The supported subset is:

* paths and HTTP methods: removing either is breaking, adding is not;
* parameters (path-level merged with operation-level, keyed by ``in`` and
  ``name``): a new required parameter or an optional one becoming required
  is breaking; a new optional parameter or a removed parameter is not;
* request body schemas, per shared media type: a new required field or an
  optional field becoming required is breaking; a new optional field or a
  removed field is not;
* response status codes: removing one is breaking, adding one is not;
* response schemas, per shared status code and media type: a removed
  property is breaking, an added property is not;
* enums anywhere in a compared schema: removing values (or adding an enum
  where there was none) narrows it and is breaking; adding values is not.

Schemas are compared recursively through ``properties`` and array ``items``,
and local ``$ref`` pointers such as ``#/components/schemas/User`` are
resolved.  Change records are sorted by path, method, location and kind, so
the result depends only on the documents' contents.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass, field

__all__ = [
    "BREAKING",
    "HTTP_METHODS",
    "NON_BREAKING",
    "ChangeRecord",
    "OpenApiDiff",
    "diff_openapi",
]

BREAKING = "breaking"
NON_BREAKING = "non-breaking"

#: Keys of an OpenAPI path item that declare operations, in report order.
HTTP_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")
_METHOD_ORDER = {method: index for index, method in enumerate(HTTP_METHODS)}


@dataclass(frozen=True)
class ChangeRecord:
    """One change between the base and candidate documents.

    ``method`` is the lower-case HTTP method, or ``""`` for a path-level
    change.  ``location`` names the changed element, for example
    ``parameter.query.limit``, ``request.application/json.address.city`` or
    ``response.200.application/json.items[].id``; it is ``""`` for path and
    operation changes.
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

    def to_dict(self) -> dict[str, str]:
        return asdict(self)


@dataclass(frozen=True)
class OpenApiDiff:
    """All changes, sorted, and whether any of them is breaking."""

    changes: tuple[ChangeRecord, ...]
    has_breaking_changes: bool

    @property
    def breaking(self) -> tuple[ChangeRecord, ...]:
        return tuple(change for change in self.changes if change.is_breaking)

    @property
    def non_breaking(self) -> tuple[ChangeRecord, ...]:
        return tuple(change for change in self.changes if not change.is_breaking)


def _mapping(node: object, label: str) -> Mapping:
    if node is None:
        return {}
    if not isinstance(node, Mapping):
        raise ValueError(f"{label} must be an object")
    return node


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


def _join(where: str, name: str) -> str:
    return f"{where}.{name}" if where else name


@dataclass
class _Differ:
    base: Mapping
    candidate: Mapping
    changes: list[ChangeRecord] = field(default_factory=list)

    def emit(
        self, path: str, method: str, location: str, kind: str, severity: str, message: str
    ) -> None:
        self.changes.append(ChangeRecord(path, method, location, kind, severity, message))

    def run(self) -> None:
        base_paths = _mapping(self.base.get("paths"), "base 'paths'")
        candidate_paths = _mapping(self.candidate.get("paths"), "candidate 'paths'")
        for path in base_paths.keys() - candidate_paths.keys():
            self.emit(path, "", "", "endpoint_removed", BREAKING, f"path {path} was removed")
        for path in candidate_paths.keys() - base_paths.keys():
            self.emit(path, "", "", "endpoint_added", NON_BREAKING, f"path {path} was added")
        for path in base_paths.keys() & candidate_paths.keys():
            self.compare_path(
                path,
                _mapping(base_paths[path], f"base path {path!r}"),
                _mapping(candidate_paths[path], f"candidate path {path!r}"),
            )

    def compare_path(self, path: str, old_item: Mapping, new_item: Mapping) -> None:
        for method in HTTP_METHODS:
            old_op, new_op = old_item.get(method), new_item.get(method)
            route = f"{method.upper()} {path}"
            if old_op is None and new_op is None:
                continue
            if new_op is None:
                self.emit(path, method, "", "operation_removed", BREAKING,
                          f"operation {route} was removed")
            elif old_op is None:
                self.emit(path, method, "", "operation_added", NON_BREAKING,
                          f"operation {route} was added")
            else:
                old_op, new_op = _mapping(old_op, route), _mapping(new_op, route)
                op = _Operation(self, path, method)
                op.compare_parameters(
                    self.parameters(self.base, old_item, old_op),
                    self.parameters(self.candidate, new_item, new_op),
                )
                op.compare_request(
                    _mapping(_resolve(self.base, old_op.get("requestBody")), route),
                    _mapping(_resolve(self.candidate, new_op.get("requestBody")), route),
                )
                op.compare_responses(
                    _mapping(old_op.get("responses"), f"{route} responses"),
                    _mapping(new_op.get("responses"), f"{route} responses"),
                )

    @staticmethod
    def parameters(
        document: Mapping, item: Mapping, operation: Mapping
    ) -> dict[tuple[str, str], Mapping]:
        """Map each effective parameter's ``(location, name)`` to its definition."""
        result: dict[tuple[str, str], Mapping] = {}
        for declared in (item.get("parameters"), operation.get("parameters")):
            for entry in declared or []:
                parameter = _mapping(_resolve(document, entry), "parameter")
                name, location = parameter.get("name"), parameter.get("in")
                if not isinstance(name, str) or not isinstance(location, str):
                    raise ValueError(f"parameter needs string 'name' and 'in': {parameter!r}")
                result[(location, name)] = parameter
        return result


@dataclass
class _Operation:
    differ: _Differ
    path: str
    method: str

    def emit(self, location: str, kind: str, severity: str, message: str) -> None:
        route = f"{self.method.upper()} {self.path}"
        self.differ.emit(self.path, self.method, location, kind, severity,
                         f"{route}: {message}")

    def compare_parameters(
        self,
        old: dict[tuple[str, str], Mapping],
        new: dict[tuple[str, str], Mapping],
    ) -> None:
        for key in old.keys() | new.keys():
            location, name = key
            where = f"parameter.{location}.{name}"
            if key not in new:
                self.emit(where, "parameter_removed", NON_BREAKING,
                          f"{location} parameter {name!r} was removed")
                continue
            new_required = _is_required(new[key])
            if key not in old:
                if new_required:
                    self.emit(where, "required_parameter_added", BREAKING,
                              f"new required {location} parameter {name!r}")
                else:
                    self.emit(where, "optional_parameter_added", NON_BREAKING,
                              f"new optional {location} parameter {name!r}")
                continue
            if new_required and not _is_required(old[key]):
                self.emit(where, "parameter_became_required", BREAKING,
                          f"{location} parameter {name!r} is now required")
            self.compare_schema(old[key].get("schema"), new[key].get("schema"), where, True)

    def compare_request(self, old_body: Mapping, new_body: Mapping) -> None:
        self.compare_content(old_body.get("content"), new_body.get("content"), "request", True)

    def compare_responses(self, old: Mapping, new: Mapping) -> None:
        for status in old.keys() - new.keys():
            self.emit(f"response.{status}", "response_status_removed", BREAKING,
                      f"response status {status} was removed")
        for status in new.keys() - old.keys():
            self.emit(f"response.{status}", "response_status_added", NON_BREAKING,
                      f"response status {status} was added")
        for status in old.keys() & new.keys():
            old_response = _mapping(_resolve(self.differ.base, old[status]), "response")
            new_response = _mapping(_resolve(self.differ.candidate, new[status]), "response")
            self.compare_content(old_response.get("content"), new_response.get("content"),
                                 f"response.{status}", False)

    def compare_content(self, old: object, new: object, where: str, request: bool) -> None:
        old_content = _mapping(old, f"{where} content")
        new_content = _mapping(new, f"{where} content")
        for media_type in old_content.keys() & new_content.keys():
            self.compare_schema(
                _mapping(old_content[media_type], media_type).get("schema"),
                _mapping(new_content[media_type], media_type).get("schema"),
                f"{where}.{media_type}",
                request,
            )

    def compare_schema(
        self,
        old: object,
        new: object,
        where: str,
        request: bool,
        visited: frozenset[tuple[int, int]] = frozenset(),
    ) -> None:
        old_schema = _mapping(_resolve(self.differ.base, old), f"{where} schema")
        new_schema = _mapping(_resolve(self.differ.candidate, new), f"{where} schema")
        pair = (id(old_schema), id(new_schema))
        if pair in visited:
            return
        visited = visited | {pair}

        self.compare_enum(old_schema.get("enum"), new_schema.get("enum"), where)

        old_props = _mapping(old_schema.get("properties"), f"{where} properties")
        new_props = _mapping(new_schema.get("properties"), f"{where} properties")
        old_required = set(old_schema.get("required") or [])
        new_required = set(new_schema.get("required") or [])
        for name in old_props.keys() - new_props.keys():
            if request:
                self.emit(_join(where, name), "request_field_removed", NON_BREAKING,
                          f"request field {name!r} was removed")
            else:
                self.emit(_join(where, name), "response_property_removed", BREAKING,
                          f"response property {name!r} was removed")
        for name in new_props.keys() - old_props.keys():
            if not request:
                self.emit(_join(where, name), "response_property_added", NON_BREAKING,
                          f"response property {name!r} was added")
            elif name in new_required:
                self.emit(_join(where, name), "required_request_field_added", BREAKING,
                          f"new required request field {name!r}")
            else:
                self.emit(_join(where, name), "optional_request_field_added", NON_BREAKING,
                          f"new optional request field {name!r}")
        for name in old_props.keys() & new_props.keys():
            if request and name in new_required and name not in old_required:
                self.emit(_join(where, name), "request_field_became_required", BREAKING,
                          f"request field {name!r} is now required")
            self.compare_schema(old_props[name], new_props[name], _join(where, name),
                                request, visited)

        if "items" in old_schema and "items" in new_schema:
            self.compare_schema(old_schema["items"], new_schema["items"], f"{where}[]",
                                request, visited)

    def compare_enum(self, old: object, new: object, where: str) -> None:
        if new is None:
            if old is not None:
                self.emit(where, "enum_widened", NON_BREAKING, "enum restriction was removed")
            return
        if old is None:
            self.emit(where, "enum_narrowed", BREAKING, "enum restriction was added")
            return
        removed = [value for value in old if value not in new]
        added = [value for value in new if value not in old]
        if removed:
            self.emit(where, "enum_narrowed", BREAKING, f"enum values removed: {removed!r}")
        if added:
            self.emit(where, "enum_widened", NON_BREAKING, f"enum values added: {added!r}")


def _is_required(parameter: Mapping) -> bool:
    return parameter.get("in") == "path" or parameter.get("required") is True


def _sort_key(change: ChangeRecord) -> tuple:
    return (
        change.path,
        _METHOD_ORDER.get(change.method, -1),
        change.location,
        change.kind,
        change.message,
    )


def diff_openapi(base: Mapping, candidate: Mapping) -> OpenApiDiff:
    """Compare OpenAPI document ``base`` with ``candidate``.

    Args:
        base: The current document, as a mapping (for example from
            :func:`json.loads`).
        candidate: The proposed document.

    Returns:
        The sorted change records and whether any of them is breaking.

    Raises:
        TypeError: When a document is not a mapping.
        ValueError: When a compared element is malformed or a ``$ref`` is
            not local, circular or unresolved.
    """
    for label, document in (("base", base), ("candidate", candidate)):
        if not isinstance(document, Mapping):
            raise TypeError(f"{label} must be a mapping, got {type(document).__name__}")
    differ = _Differ(base, candidate)
    differ.run()
    changes = tuple(sorted(differ.changes, key=_sort_key))
    return OpenApiDiff(changes, any(change.is_breaking for change in changes))
