"""Compare two OpenAPI 3.x documents and classify each change as breaking or not.

Pure standard library.  :func:`diff_openapi` walks the ``paths`` of a base
and a candidate document and compares, for every endpoint (path and HTTP
method):

* whether the endpoint still exists;
* its parameters (path-level and operation-level, keyed by ``in`` and
  ``name``), including whether each is required and its schema;
* its request body schema per media type;
* its response status codes and their response schemas per media type.

Schemas are compared recursively through ``properties`` and ``items``.  A
request schema is something clients send, so newly required fields and
narrowed enums break them; a response schema is something clients read, so
removed properties and widened enums break them.  The severity of each kind
of change is fixed in :data:`CHANGE_SEVERITY`.

Local ``$ref`` pointers (``#/components/...``) are resolved, and recursive
schemas are compared once per cycle.

Each change is an :class:`OpenApiChange`; the returned :class:`OpenApiDiff`
holds them sorted by path, method, location, kind and message, so the result
depends only on the documents' contents.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from dataclasses import dataclass

__all__ = [
    "BREAKING",
    "CHANGE_SEVERITY",
    "HTTP_METHODS",
    "NON_BREAKING",
    "OpenApiChange",
    "OpenApiDiff",
    "diff_openapi",
]

BREAKING = "breaking"
NON_BREAKING = "non_breaking"

#: Severity of every kind of change :func:`diff_openapi` reports.
CHANGE_SEVERITY: dict[str, str] = {
    "endpoint_removed": BREAKING,
    "endpoint_added": NON_BREAKING,
    "parameter_required_added": BREAKING,
    "parameter_added": NON_BREAKING,
    "parameter_removed": NON_BREAKING,
    "request_media_type_removed": BREAKING,
    "request_field_required_added": BREAKING,
    "request_field_added": NON_BREAKING,
    "request_field_removed": NON_BREAKING,
    "request_enum_narrowed": BREAKING,
    "request_enum_widened": NON_BREAKING,
    "response_status_removed": BREAKING,
    "response_status_added": NON_BREAKING,
    "response_media_type_removed": BREAKING,
    "response_property_removed": BREAKING,
    "response_property_added": NON_BREAKING,
    "response_enum_widened": BREAKING,
    "response_enum_narrowed": NON_BREAKING,
    "type_changed": BREAKING,
}

#: Keys of an OpenAPI path item that declare operations.
HTTP_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")

# (kind, location, message) produced while comparing one endpoint.
_Record = tuple[str, str, str]


@dataclass(frozen=True, order=True)
class OpenApiChange:
    """One difference between the base and candidate documents.

    ``location`` names the changed element within the endpoint, for example
    ``parameters[query:limit]``, ``requestBody[application/json].address.zip``
    or ``responses[200][application/json].items[].id``; it is empty for
    ``endpoint_removed`` and ``endpoint_added``.
    """

    path: str
    method: str
    location: str
    kind: str
    message: str

    @property
    def severity(self) -> str:
        return CHANGE_SEVERITY[self.kind]

    @property
    def breaking(self) -> bool:
        return self.severity == BREAKING


@dataclass(frozen=True)
class OpenApiDiff:
    """All changes between two documents, sorted, plus the gate verdict."""

    changes: tuple[OpenApiChange, ...]

    @property
    def has_breaking_changes(self) -> bool:
        return any(change.breaking for change in self.changes)


def _mapping(node: object) -> Mapping:
    return node if isinstance(node, Mapping) else {}


def _list(node: object) -> list:
    return node if isinstance(node, list) else []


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


def _parameters(document: Mapping, item: Mapping, operation: Mapping) -> dict[tuple[str, str], Mapping]:
    """Map ``(in, name)`` to each effective parameter; operation ones win."""
    result: dict[tuple[str, str], Mapping] = {}
    for entry in [*_list(item.get("parameters")), *_list(operation.get("parameters"))]:
        parameter = _mapping(_resolve(document, entry))
        result[(str(parameter.get("in")), str(parameter.get("name")))] = parameter
    return result


def _is_required(parameter: Mapping) -> bool:
    return parameter.get("in") == "path" or parameter.get("required") is True


def _content(document: Mapping, node: object) -> dict[str, object]:
    """Map each media type of a request body or response to its schema."""
    content = _mapping(_mapping(_resolve(document, node)).get("content"))
    return {str(media): _mapping(entry).get("schema") for media, entry in content.items()}


def _enum_changes(old: Mapping, new: Mapping, direction: str, location: str) -> Iterator[_Record]:
    old_enum, new_enum = old.get("enum"), new.get("enum")
    if old_enum == new_enum:
        return
    if new_enum is not None:
        if old_enum is None:
            yield f"{direction}_enum_narrowed", location, f"values restricted to {new_enum!r}"
        else:
            dropped = [value for value in old_enum if value not in new_enum]
            if dropped:
                yield f"{direction}_enum_narrowed", location, f"enum values {dropped!r} removed"
    if old_enum is not None:
        if new_enum is None:
            yield f"{direction}_enum_widened", location, "enum restriction removed"
        else:
            added = [value for value in new_enum if value not in old_enum]
            if added:
                yield f"{direction}_enum_widened", location, f"enum values {added!r} added"


def _schema_changes(
    docs: tuple[Mapping, Mapping],
    old_node: object,
    new_node: object,
    direction: str,
    location: str,
    active: frozenset[tuple[int, int]] = frozenset(),
) -> Iterator[_Record]:
    """Compare two schemas; ``direction`` is ``"request"`` or ``"response"``."""
    old = _mapping(_resolve(docs[0], old_node))
    new = _mapping(_resolve(docs[1], new_node))
    pair = (id(old), id(new))
    if pair in active:
        return
    active = active | {pair}

    old_type, new_type = old.get("type"), new.get("type")
    if old_type is not None and new_type is not None and old_type != new_type:
        yield "type_changed", location, f"type changed from {old_type!r} to {new_type!r}"
    yield from _enum_changes(old, new, direction, location)

    old_properties = _mapping(old.get("properties"))
    new_properties = _mapping(new.get("properties"))
    old_required = set(_list(old.get("required")))
    new_required = set(_list(new.get("required")))
    for name in sorted(old_properties.keys() | new_properties.keys()):
        field = f"{location}.{name}"
        if name not in new_properties:
            kind = "response_property_removed" if direction == "response" else "request_field_removed"
            yield kind, field, f"property {name!r} removed"
        elif name not in old_properties:
            if direction == "response":
                yield "response_property_added", field, f"property {name!r} added"
            elif name in new_required:
                yield "request_field_required_added", field, f"required property {name!r} added"
            else:
                yield "request_field_added", field, f"optional property {name!r} added"
        else:
            if direction == "request" and name in new_required and name not in old_required:
                yield "request_field_required_added", field, f"property {name!r} is now required"
            yield from _schema_changes(
                docs, old_properties[name], new_properties[name], direction, field, active
            )

    if "items" in old and "items" in new:
        yield from _schema_changes(docs, old["items"], new["items"], direction, f"{location}[]", active)


def _endpoint_changes(
    docs: tuple[Mapping, Mapping],
    old_item: Mapping,
    new_item: Mapping,
    old_operation: Mapping,
    new_operation: Mapping,
) -> Iterator[_Record]:
    """Compare one endpoint that exists in both documents."""
    base, candidate = docs

    old_parameters = _parameters(base, old_item, old_operation)
    new_parameters = _parameters(candidate, new_item, new_operation)
    for key in sorted(old_parameters.keys() | new_parameters.keys()):
        where = f"parameters[{key[0]}:{key[1]}]"
        label = f"{key[0]} parameter {key[1]!r}"
        old, new = old_parameters.get(key), new_parameters.get(key)
        if new is None:
            yield "parameter_removed", where, f"{label} removed"
            continue
        if _is_required(new) and (old is None or not _is_required(old)):
            yield "parameter_required_added", where, f"{label} is now required"
        elif old is None:
            yield "parameter_added", where, f"optional {label} added"
        if old is not None:
            yield from _schema_changes(docs, old.get("schema"), new.get("schema"), "request", where)

    old_body = _content(base, old_operation.get("requestBody"))
    new_body = _content(candidate, new_operation.get("requestBody"))
    for media in sorted(old_body):
        where = f"requestBody[{media}]"
        if media not in new_body:
            yield "request_media_type_removed", where, f"request media type {media!r} removed"
        else:
            yield from _schema_changes(docs, old_body[media], new_body[media], "request", where)

    old_responses = {str(status): node for status, node in _mapping(old_operation.get("responses")).items()}
    new_responses = {str(status): node for status, node in _mapping(new_operation.get("responses")).items()}
    for status in sorted(old_responses.keys() | new_responses.keys()):
        where = f"responses[{status}]"
        if status not in new_responses:
            yield "response_status_removed", where, f"response {status} removed"
        elif status not in old_responses:
            yield "response_status_added", where, f"response {status} added"
        else:
            old_content = _content(base, old_responses[status])
            new_content = _content(candidate, new_responses[status])
            for media in sorted(old_content):
                media_where = f"{where}[{media}]"
                if media not in new_content:
                    yield "response_media_type_removed", media_where, (
                        f"response {status} media type {media!r} removed"
                    )
                else:
                    yield from _schema_changes(
                        docs, old_content[media], new_content[media], "response", media_where
                    )


def diff_openapi(base: Mapping, candidate: Mapping) -> OpenApiDiff:
    """Return every change from OpenAPI document ``base`` to ``candidate``.

    Args:
        base: The current document, as a mapping (e.g. from ``json.load``).
        candidate: The proposed document.

    Returns:
        The sorted changes; ``has_breaking_changes`` is the gate verdict.

    Raises:
        TypeError: When a document is not a mapping.
        ValueError: When a ``$ref`` is not local, circular or unresolved.
    """
    for label, document in (("base", base), ("candidate", candidate)):
        if not isinstance(document, Mapping):
            raise TypeError(f"{label} must be a mapping, got {type(document).__name__}")
    docs = (base, candidate)
    old_paths = _mapping(base.get("paths"))
    new_paths = _mapping(candidate.get("paths"))
    changes: list[OpenApiChange] = []

    for path in sorted(old_paths.keys() | new_paths.keys()):
        old_item = _mapping(old_paths.get(path))
        new_item = _mapping(new_paths.get(path))
        old_operations = {m: _mapping(old_item[m]) for m in HTTP_METHODS if m in old_item}
        new_operations = {m: _mapping(new_item[m]) for m in HTTP_METHODS if m in new_item}
        for method in sorted(old_operations.keys() | new_operations.keys()):
            route = f"{method.upper()} {path}"
            records: Iterator[_Record] | list[_Record]
            if method not in new_operations:
                records = [("endpoint_removed", "", f"endpoint {route} removed")]
            elif method not in old_operations:
                records = [("endpoint_added", "", f"endpoint {route} added")]
            else:
                records = _endpoint_changes(
                    docs, old_item, new_item, old_operations[method], new_operations[method]
                )
            changes.extend(
                OpenApiChange(path, method, location, kind, message)
                for kind, location, message in records
            )

    return OpenApiDiff(tuple(sorted(changes)))
