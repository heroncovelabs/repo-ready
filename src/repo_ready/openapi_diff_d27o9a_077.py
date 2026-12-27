"""Compare two OpenAPI 3.x documents and classify each change as breaking or not.

Pure standard library.  :func:`compare_openapi` walks a supported subset of a
base and a candidate document and returns an :class:`OpenApiDiff` holding one
:class:`ApiChange` per difference plus a ``has_breaking_changes`` verdict that
a CI gate can act on.

The subset compared is:

* paths and their HTTP methods: removing either is breaking, adding is not;
* operation parameters, identified by location (``in``) and name, with
  path-level parameters overridden by the operation's own: a parameter that
  is newly required (added as required, or optional before) is breaking,
  a new optional parameter or a removed parameter is not;
* request body schemas, per media type present in both documents: a field
  that is newly required is breaking, a new optional field or a removed
  field is not;
* response status codes: removing one is breaking, adding one is not;
* response body schemas, per status code and media type present in both
  documents: removing a property is breaking, adding one is not.

Schemas are compared recursively through ``properties`` and array ``items``.
In both request and response schemas a changed ``type`` and a narrowed
``enum`` (a value removed, or an enum introduced) are breaking, while a
widened enum is not.  Local ``$ref`` pointers are resolved; recursive schemas
are compared once per branch.

Changes are sorted by path, method (in :data:`HTTP_METHODS` order), location
and kind, so the result depends only on the documents' contents.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass

__all__ = [
    "BREAKING",
    "HTTP_METHODS",
    "NON_BREAKING",
    "ApiChange",
    "OpenApiDiff",
    "compare_openapi",
]

BREAKING = "breaking"
NON_BREAKING = "non-breaking"

#: Keys of an OpenAPI path item that declare operations.
HTTP_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")
_METHOD_ORDER = {method: index for index, method in enumerate(HTTP_METHODS)}

_REQUEST = "request"
_RESPONSE = "response"


@dataclass(frozen=True)
class ApiChange:
    """One difference between the base and candidate documents.

    ``method`` is ``None`` for path-level changes.  ``location`` names what
    changed inside the operation, e.g. ``parameter query:limit`` or
    ``response 200 application/json body.items[].id``; it is empty for path
    and operation changes.
    """

    severity: str
    kind: str
    path: str
    method: str | None
    location: str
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

    @property
    def non_breaking_changes(self) -> tuple[ApiChange, ...]:
        return tuple(change for change in self.changes if not change.is_breaking)

    def to_dict(self) -> dict[str, object]:
        return {
            "has_breaking_changes": self.has_breaking_changes,
            "changes": [change.to_dict() for change in self.changes],
        }


_Record = Callable[[str, str, str, str], None]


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


def _parameters(document: Mapping, *declared: object) -> dict[tuple[str, str], bool]:
    """Map each parameter's ``(location, name)`` to whether it is required."""
    result: dict[tuple[str, str], bool] = {}
    for parameters in declared:
        for entry in parameters if isinstance(parameters, list) else ():
            parameter = _mapping(_resolve(document, entry))
            name, location = parameter.get("name"), parameter.get("in")
            if isinstance(name, str) and isinstance(location, str):
                result[(location, name)] = location == "path" or parameter.get("required") is True
    return result


def _schemas(document: Mapping, body: object) -> dict[str, object]:
    """Map each media type of a request body or response to its schema."""
    content = _mapping(_mapping(_resolve(document, body)).get("content"))
    return {media: _mapping(entry).get("schema") for media, entry in content.items()}


def _format_values(values: list[object]) -> str:
    return ", ".join(sorted(json.dumps(value, sort_keys=True) for value in values))


def _diff_enum(old: Mapping, new: Mapping, field: str, record: _Record) -> None:
    old_enum, new_enum = old.get("enum"), new.get("enum")
    if old_enum is None and new_enum is None:
        return
    if old_enum is None:
        record(BREAKING, "enum_narrowed", field, f"{field} is now restricted to an enum")
        return
    if new_enum is None:
        record(NON_BREAKING, "enum_widened", field, f"{field} is no longer restricted to an enum")
        return
    removed = [value for value in old_enum if value not in new_enum]
    added = [value for value in new_enum if value not in old_enum]
    if removed:
        record(
            BREAKING, "enum_narrowed", field,
            f"{field} no longer allows {_format_values(removed)}",
        )
    if added:
        record(NON_BREAKING, "enum_widened", field, f"{field} now allows {_format_values(added)}")


def _diff_properties(
    old: Mapping, new: Mapping, field: str, direction: str, record: _Record
) -> list[tuple[object, object, str]]:
    """Record property additions and removals; return the pairs to recurse into."""
    old_properties = _mapping(old.get("properties"))
    new_properties = _mapping(new.get("properties"))
    old_required = set(old.get("required") or ())
    new_required = set(new.get("required") or ())
    shared: list[tuple[object, object, str]] = []

    for name in sorted(set(old_properties) | set(new_properties)):
        child = f"{field}.{name}"
        if name not in new_properties:
            if direction == _REQUEST:
                record(NON_BREAKING, "request_field_removed", child, f"{child} was removed")
            else:
                record(BREAKING, "response_field_removed", child, f"{child} was removed")
            continue
        newly_required = name in new_required and name not in old_required
        if direction == _REQUEST and newly_required:
            record(BREAKING, "request_field_required", child, f"{child} is now required")
        if name not in old_properties:
            if direction == _RESPONSE:
                record(NON_BREAKING, "response_field_added", child, f"{child} was added")
            elif not newly_required:
                record(NON_BREAKING, "request_field_added", child, f"optional {child} was added")
            continue
        shared.append((old_properties[name], new_properties[name], child))
    return shared


def _diff_schema(
    old_document: Mapping,
    new_document: Mapping,
    old_node: object,
    new_node: object,
    field: str,
    direction: str,
    record: _Record,
    seen: frozenset[tuple[int, int]] = frozenset(),
) -> None:
    old = _resolve(old_document, old_node)
    new = _resolve(new_document, new_node)
    if not isinstance(old, Mapping) or not isinstance(new, Mapping):
        return
    key = (id(old), id(new))
    if key in seen:
        return
    seen = seen | {key}

    old_type, new_type = old.get("type"), new.get("type")
    if old_type is not None and new_type is not None and old_type != new_type:
        record(
            BREAKING, "type_changed", field,
            f"{field} changed type from {old_type!r} to {new_type!r}",
        )
        return
    _diff_enum(old, new, field, record)

    children = _diff_properties(old, new, field, direction, record)
    if "items" in old and "items" in new:
        children.append((old["items"], new["items"], f"{field}[]"))
    for old_child, new_child, child in children:
        _diff_schema(
            old_document, new_document, old_child, new_child, child, direction, record, seen
        )


def _diff_operation(
    old_document: Mapping,
    new_document: Mapping,
    old_item: Mapping,
    new_item: Mapping,
    method: str,
    emit: _Record,
) -> None:
    old_operation = _mapping(old_item[method])
    new_operation = _mapping(new_item[method])

    old_parameters = _parameters(
        old_document, old_item.get("parameters"), old_operation.get("parameters")
    )
    new_parameters = _parameters(
        new_document, new_item.get("parameters"), new_operation.get("parameters")
    )
    for location, name in sorted(set(old_parameters) | set(new_parameters)):
        where = f"parameter {location}:{name}"
        if (location, name) not in new_parameters:
            emit(NON_BREAKING, "parameter_removed", where, f"{where} was removed")
        elif new_parameters[(location, name)] and not old_parameters.get((location, name)):
            emit(BREAKING, "required_parameter_added", where, f"{where} is now required")
        elif (location, name) not in old_parameters:
            emit(NON_BREAKING, "optional_parameter_added", where, f"optional {where} was added")

    def diff_bodies(old_body: object, new_body: object, prefix: str, direction: str) -> None:
        old_schemas = _schemas(old_document, old_body)
        new_schemas = _schemas(new_document, new_body)
        for media in sorted(set(old_schemas) & set(new_schemas)):
            scope = f"{prefix} {media}"

            def record(severity: str, kind: str, field: str, message: str) -> None:
                emit(severity, kind, f"{scope} {field}", f"{scope}: {message}")

            _diff_schema(
                old_document, new_document, old_schemas[media], new_schemas[media],
                "body", direction, record,
            )

    diff_bodies(
        old_operation.get("requestBody"), new_operation.get("requestBody"), _REQUEST, _REQUEST
    )

    old_responses = _mapping(old_operation.get("responses"))
    new_responses = _mapping(new_operation.get("responses"))
    for status in sorted(set(map(str, old_responses)) | set(map(str, new_responses))):
        old_response = old_responses.get(status, old_responses.get(_status_int(status)))
        new_response = new_responses.get(status, new_responses.get(_status_int(status)))
        where = f"response {status}"
        if new_response is None:
            emit(BREAKING, "response_status_removed", where, f"{where} was removed")
        elif old_response is None:
            emit(NON_BREAKING, "response_status_added", where, f"{where} was added")
        else:
            diff_bodies(old_response, new_response, where, _RESPONSE)


def _status_int(status: str) -> int | None:
    """YAML loaders may turn status code keys into integers."""
    return int(status) if status.isdigit() else None


def _emitter(changes: list[ApiChange], path: str, method: str) -> _Record:
    """Return a recorder that appends changes of operation ``method path``."""
    route = f"{method.upper()} {path}"

    def emit(severity: str, kind: str, location: str, message: str) -> None:
        changes.append(ApiChange(severity, kind, path, method, location, f"{route} {message}"))

    return emit


def _sort_key(change: ApiChange) -> tuple:
    return (
        change.path,
        -1 if change.method is None else _METHOD_ORDER[change.method],
        change.location,
        change.kind,
        change.message,
    )


def compare_openapi(base: Mapping, candidate: Mapping) -> OpenApiDiff:
    """Return the changes from OpenAPI document ``base`` to ``candidate``.

    Args:
        base: The currently published document, as a mapping.
        candidate: The proposed document, as a mapping.

    Returns:
        An :class:`OpenApiDiff` whose changes are sorted by path, method,
        location and kind.

    Raises:
        TypeError: When either document is not a mapping.
        ValueError: When a ``$ref`` is not local, unresolved or circular.
    """
    for label, document in (("base", base), ("candidate", candidate)):
        if not isinstance(document, Mapping):
            raise TypeError(f"{label} must be a mapping, got {type(document).__name__}")

    changes: list[ApiChange] = []
    old_paths = _mapping(base.get("paths"))
    new_paths = _mapping(candidate.get("paths"))

    for path in sorted(set(old_paths) | set(new_paths)):
        if path not in new_paths:
            changes.append(
                ApiChange(BREAKING, "path_removed", path, None, "", f"path {path} was removed")
            )
            continue
        if path not in old_paths:
            changes.append(
                ApiChange(NON_BREAKING, "path_added", path, None, "", f"path {path} was added")
            )
            continue
        old_item, new_item = _mapping(old_paths[path]), _mapping(new_paths[path])
        for method in HTTP_METHODS:
            emit = _emitter(changes, path, method)
            if method in old_item and method not in new_item:
                emit(BREAKING, "operation_removed", "", "was removed")
            elif method in new_item and method not in old_item:
                emit(NON_BREAKING, "operation_added", "", "was added")
            elif method in old_item:
                _diff_operation(base, candidate, old_item, new_item, method, emit)

    return OpenApiDiff(tuple(sorted(changes, key=_sort_key)))
