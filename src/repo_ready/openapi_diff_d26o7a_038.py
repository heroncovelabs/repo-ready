"""Compare two OpenAPI 3.x documents and classify each change as breaking or not.

Pure standard library.  :func:`compare_openapi` walks the subset of an
OpenAPI document that clients depend on and returns an
:class:`OpenApiComparison`:

* ``paths`` and HTTP methods (``operations``): removals are breaking,
  additions are not.
* ``parameters`` (matched by ``(in, name)``): a newly required parameter, or
  an optional one that became required, is breaking; removing or relaxing a
  parameter is not.
* ``requestBody`` and its media types: a body that became required, a body
  added as required, or a removed media type is breaking.
* ``responses`` by status code and media type: removed status codes and
  media types are breaking, added ones are not.
* Schemas of parameters, request bodies and responses, recursing into
  ``properties`` and ``items``.  A changed ``type`` is breaking.  Enums
  follow one rule for requests and responses alike: any narrowing (an enum
  added where there was none, or a value removed) is breaking, and any
  widening (a value added, or the enum removed) is not.  For request fields,
  a new required field and a field that became required are breaking, while
  removing a field or making it optional is not.  For response fields,
  removing a field or making it optional is breaking, while adding a field
  or making it required is not.

Each document is a mapping, as returned by :func:`json.loads`.  Only local
``$ref`` pointers (``#/...``) are resolved.  Schema composition keywords
(``allOf``, ``oneOf``, ``anyOf``) are not analysed.

Changes are sorted by path, method (in :data:`HTTP_METHODS` order), status,
location, subject and kind, so the result depends only on the documents'
contents.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass

__all__ = [
    "HTTP_METHODS",
    "ChangeRecord",
    "OpenApiComparison",
    "compare_openapi",
]

#: Keys of an OpenAPI path item that declare operations, in report order.
HTTP_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")
_METHOD_ORDER = {method: index for index, method in enumerate(HTTP_METHODS)}

_REQUEST_BODY = "requestBody"
_RESPONSE = "response"


@dataclass(frozen=True)
class ChangeRecord:
    """One change between two OpenAPI documents.

    ``method`` is the lower-case HTTP method, ``None`` for path-level changes.
    ``location`` is a parameter's ``in`` value, ``"requestBody"``,
    ``"response"``, or ``None`` for path and operation changes.  ``status``
    is set for response changes.  ``subject`` names the parameter, the
    dotted field path (``address.zip``, ``items[].id``), or the media type;
    it is ``""`` when the change is about the whole schema.
    """

    kind: str
    breaking: bool
    path: str
    method: str | None
    location: str | None
    status: str | None
    subject: str
    message: str

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class OpenApiComparison:
    """The sorted changes between two documents and the gate verdict."""

    changes: tuple[ChangeRecord, ...]

    @property
    def breaking_changes(self) -> tuple[ChangeRecord, ...]:
        return tuple(change for change in self.changes if change.breaking)

    @property
    def has_breaking_changes(self) -> bool:
        """True when at least one change is breaking; the CI gate verdict."""
        return any(change.breaking for change in self.changes)

    def to_dict(self) -> dict[str, object]:
        return {
            "has_breaking_changes": self.has_breaking_changes,
            "changes": [change.to_dict() for change in self.changes],
        }


@dataclass(frozen=True)
class _Where:
    """Where a change is found: its operation, location and status, plus a label."""

    path: str
    method: str | None
    location: str | None
    status: str | None
    label: str


@dataclass(frozen=True)
class _Parameter:
    required: bool
    schema: object


@dataclass(frozen=True)
class _Operation:
    node: Mapping
    parameters: dict[tuple[str, str], _Parameter]


class _Sink:
    """Collects change records and holds the two documents for ``$ref`` lookups."""

    def __init__(self, old_document: Mapping, new_document: Mapping) -> None:
        self.old_document = old_document
        self.new_document = new_document
        self.changes: list[ChangeRecord] = []

    def emit(
        self,
        where: _Where,
        subject: str,
        kind: str,
        breaking: bool,
        message: str,
    ) -> None:
        self.changes.append(
            ChangeRecord(
                kind=kind,
                breaking=breaking,
                path=where.path,
                method=where.method,
                location=where.location,
                status=where.status,
                subject=subject,
                message=f"{where.label}: {message}",
            )
        )


def _load(document: object, label: str) -> Mapping:
    if not isinstance(document, Mapping):
        raise TypeError(f"{label} must be a mapping, got {type(document).__name__}")
    return document


def _mapping(value: object, label: str) -> Mapping:
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise ValueError(f"{label} must be an object, got {type(value).__name__}")
    return value


def _resolve(document: Mapping, node: object, label: str) -> object:
    """Follow local ``$ref`` pointers from ``node`` to the object they name."""
    seen: set[str] = set()
    while isinstance(node, Mapping) and "$ref" in node:
        ref = node["$ref"]
        if not isinstance(ref, str) or not ref.startswith("#/"):
            raise ValueError(f"{label}: only local $ref pointers are supported, got {ref!r}")
        if ref in seen:
            raise ValueError(f"{label}: circular $ref {ref!r}")
        seen.add(ref)
        node = document
        for token in ref[2:].split("/"):
            token = token.replace("~1", "/").replace("~0", "~")
            if not isinstance(node, Mapping) or token not in node:
                raise ValueError(f"{label}: unresolved $ref {ref!r}")
            node = node[token]
    return node


def _resolved_mapping(document: Mapping, node: object, label: str) -> Mapping:
    resolved = _resolve(document, node, label)
    if not isinstance(resolved, Mapping):
        raise ValueError(f"{label} must be an object, got {type(resolved).__name__}")
    return resolved


def _schema(document: Mapping, node: object, label: str) -> Mapping:
    """A schema as a mapping; a missing schema places no constraints and is ``{}``."""
    if node is None:
        return {}
    return _resolved_mapping(document, node, label)


def _parameters(document: Mapping, declared: object, label: str) -> dict[tuple[str, str], _Parameter]:
    """Map each parameter's ``(location, name)`` to its requiredness and schema."""
    if declared is None:
        return {}
    if not isinstance(declared, list):
        raise ValueError(f"{label}: 'parameters' must be an array")
    result: dict[tuple[str, str], _Parameter] = {}
    for entry in declared:
        parameter = _resolved_mapping(document, entry, f"{label} parameter")
        name, location = parameter.get("name"), parameter.get("in")
        if not isinstance(name, str) or not isinstance(location, str):
            raise ValueError(f"{label}: parameter needs string 'name' and 'in': {parameter!r}")
        required = location == "path" or parameter.get("required") is True
        result[(location, name)] = _Parameter(required, parameter.get("schema"))
    return result


def _operations(document: Mapping, item: Mapping, label: str) -> dict[str, _Operation]:
    """Map each method of path ``item`` to its operation and effective parameters."""
    shared = _parameters(document, item.get("parameters"), label)
    operations: dict[str, _Operation] = {}
    for method in HTTP_METHODS:
        if item.get(method) is None:
            continue
        node = _mapping(item[method], f"{label} {method}")
        own = _parameters(document, node.get("parameters"), f"{label} {method}")
        operations[method] = _Operation(node, {**shared, **own})
    return operations


def _join(subject: str, name: str) -> str:
    return name if not subject else f"{subject}.{name}"


def _describe(values: list) -> str:
    return ", ".join(repr(value) for value in sorted(values, key=repr))


def _compare_schema(
    sink: _Sink,
    where: _Where,
    response: bool,
    subject: str,
    old_node: object,
    new_node: object,
    active: frozenset[tuple[int, int]] = frozenset(),
) -> None:
    """Compare two schemas, recording type, enum and nested field changes.

    ``response`` selects the direction that makes a field removal or an
    optional-to-required change breaking.  ``active`` holds the schema pairs
    being compared, so recursive schemas terminate.
    """
    old = _schema(sink.old_document, old_node, f"before {where.label}")
    new = _schema(sink.new_document, new_node, f"after {where.label}")
    pair = (id(old), id(new))
    if pair in active:
        return
    active = active | {pair}
    place = f"{where.label} {subject!r}" if subject else where.label

    old_type, new_type = _type_key(old.get("type")), _type_key(new.get("type"))
    if old_type != new_type:
        # Dropping the type relaxes the schema; adding or changing it narrows it.
        sink.emit(
            where, subject, "type_changed", new_type is not None,
            f"{place} type changed from {_type_text(old_type)} to {_type_text(new_type)}",
        )

    _compare_enum(sink, where, subject, place, old.get("enum"), new.get("enum"))

    old_props = _mapping(old.get("properties"), f"before {where.label} properties")
    new_props = _mapping(new.get("properties"), f"after {where.label} properties")
    old_required = _required_names(old, where)
    new_required = _required_names(new, where)
    for name in sorted(set(old_props) | set(new_props)):
        field = _join(subject, name)
        if name not in new_props:
            sink.emit(
                where, field, "field_removed", response,
                f"field {field!r} was removed",
            )
            continue
        if name not in old_props:
            required = not response and name in new_required
            sink.emit(
                where, field,
                "required_field_added" if required else "field_added",
                required,
                f"{'required' if required else 'optional'} field {field!r} was added",
            )
            continue
        if name not in old_required and name in new_required:
            sink.emit(
                where, field, "field_required", not response,
                f"field {field!r} became required",
            )
        elif name in old_required and name not in new_required:
            sink.emit(
                where, field, "field_optional", response,
                f"field {field!r} became optional",
            )
        _compare_schema(sink, where, response, field, old_props[name], new_props[name], active)

    if "items" in old or "items" in new:
        _compare_schema(
            sink, where, response, f"{subject}[]",
            old.get("items"), new.get("items"), active,
        )


def _type_key(value: object) -> object:
    if isinstance(value, list):
        return tuple(sorted(str(item) for item in value))
    return value


def _type_text(value: object) -> str:
    if value is None:
        return "unspecified"
    if isinstance(value, tuple):
        return "[" + ", ".join(value) + "]"
    return repr(value)


def _required_names(schema: Mapping, where: _Where) -> set[str]:
    required = schema.get("required")
    if required is None:
        return set()
    if not isinstance(required, list) or not all(isinstance(name, str) for name in required):
        raise ValueError(f"{where.label}: 'required' must be an array of strings")
    return set(required)


def _compare_enum(
    sink: _Sink,
    where: _Where,
    subject: str,
    place: str,
    old_enum: object,
    new_enum: object,
) -> None:
    for name, value in (("before", old_enum), ("after", new_enum)):
        if value is not None and not isinstance(value, list):
            raise ValueError(f"{name} {where.label}: 'enum' must be an array")
    if old_enum is None and new_enum is not None:
        sink.emit(
            where, subject, "enum_added", True,
            f"{place} gained an enum of {_describe(new_enum)}",
        )
    elif old_enum is not None and new_enum is None:
        sink.emit(where, subject, "enum_removed", False, f"{place} lost its enum")
    elif old_enum is not None and new_enum is not None:
        removed = [value for value in old_enum if value not in new_enum]
        added = [value for value in new_enum if value not in old_enum]
        if removed:
            sink.emit(
                where, subject, "enum_value_removed", True,
                f"{place} no longer accepts {_describe(removed)}",
            )
        if added:
            sink.emit(
                where, subject, "enum_value_added", False,
                f"{place} now also allows {_describe(added)}",
            )


def _compare_content(
    sink: _Sink,
    where: _Where,
    response: bool,
    old_content: object,
    new_content: object,
) -> None:
    old_media = _mapping(old_content, f"before {where.label} content")
    new_media = _mapping(new_content, f"after {where.label} content")
    for media in sorted(set(old_media) | set(new_media)):
        media_where = _Where(where.path, where.method, where.location, where.status,
                             f"{where.label} {media}")
        if media not in new_media:
            sink.emit(where, media, "media_type_removed", True,
                      f"media type {media!r} was removed")
        elif media not in old_media:
            sink.emit(where, media, "media_type_added", False,
                      f"media type {media!r} was added")
        else:
            old_entry = _mapping(old_media[media], f"before {media_where.label}")
            new_entry = _mapping(new_media[media], f"after {media_where.label}")
            _compare_schema(
                sink, media_where, response, "",
                old_entry.get("schema"), new_entry.get("schema"),
            )


def _compare_parameters(sink: _Sink, path: str, method: str, old: _Operation, new: _Operation) -> None:
    route = f"{method.upper()} {path}"
    for key in sorted(set(old.parameters) | set(new.parameters)):
        location, name = key
        where = _Where(path, method, location, None, f"{route} {location} parameter {name!r}")
        if key not in new.parameters:
            sink.emit(where, name, "parameter_removed", False,
                      f"{location} parameter {name!r} was removed")
            continue
        if key not in old.parameters:
            required = new.parameters[key].required
            sink.emit(where, name, "required_parameter_added" if required else "parameter_added",
                      required,
                      f"{'required' if required else 'optional'} {location} parameter {name!r} was added")
            continue
        was, now = old.parameters[key].required, new.parameters[key].required
        if not was and now:
            sink.emit(where, name, "parameter_required", True,
                      f"{location} parameter {name!r} became required")
        elif was and not now:
            sink.emit(where, name, "parameter_optional", False,
                      f"{location} parameter {name!r} became optional")
        _compare_schema(sink, where, False, name,
                        old.parameters[key].schema, new.parameters[key].schema)


def _optional_body(document: Mapping, node: object, label: str) -> Mapping | None:
    if node is None:
        return None
    return _resolved_mapping(document, node, label)


def _compare_request_body(sink: _Sink, path: str, method: str, old: Mapping, new: Mapping) -> None:
    route = f"{method.upper()} {path}"
    where = _Where(path, method, _REQUEST_BODY, None, f"{route} request body")
    old_body = _optional_body(sink.old_document, old.get(_REQUEST_BODY), f"before {route} requestBody")
    new_body = _optional_body(sink.new_document, new.get(_REQUEST_BODY), f"after {route} requestBody")
    if old_body is None and new_body is None:
        return
    if old_body is None:
        required = new_body.get("required") is True
        sink.emit(where, "", "request_body_added", required,
                  f"{'required' if required else 'optional'} request body was added")
        return
    if new_body is None:
        sink.emit(where, "", "request_body_removed", False, "request body was removed")
        return
    was, now = old_body.get("required") is True, new_body.get("required") is True
    if not was and now:
        sink.emit(where, "", "request_body_required", True, "request body became required")
    elif was and not now:
        sink.emit(where, "", "request_body_optional", False, "request body became optional")
    _compare_content(sink, where, False, old_body.get("content"), new_body.get("content"))


def _compare_responses(sink: _Sink, path: str, method: str, old: Mapping, new: Mapping) -> None:
    route = f"{method.upper()} {path}"
    old_responses = _mapping(old.get("responses"), f"before {route} responses")
    new_responses = _mapping(new.get("responses"), f"after {route} responses")
    for status in sorted(set(old_responses) | set(new_responses), key=str):
        code = str(status)
        where = _Where(path, method, _RESPONSE, code, f"{route} response {code}")
        if status not in new_responses:
            sink.emit(where, "", "response_removed", True, f"status {code} was removed")
            continue
        if status not in old_responses:
            sink.emit(where, "", "response_added", False, f"status {code} was added")
            continue
        old_response = _resolved_mapping(sink.old_document, old_responses[status],
                                         f"before {where.label}")
        new_response = _resolved_mapping(sink.new_document, new_responses[status],
                                         f"after {where.label}")
        _compare_content(sink, where, True, old_response.get("content"),
                         new_response.get("content"))


def _compare_operation(sink: _Sink, path: str, method: str, old: _Operation, new: _Operation) -> None:
    _compare_parameters(sink, path, method, old, new)
    _compare_request_body(sink, path, method, old.node, new.node)
    _compare_responses(sink, path, method, old.node, new.node)


def _sort_key(change: ChangeRecord) -> tuple:
    return (
        change.path,
        -1 if change.method is None else _METHOD_ORDER[change.method],
        change.status or "",
        change.location or "",
        change.subject,
        change.kind,
        change.message,
    )


def compare_openapi(base: object, candidate: object) -> OpenApiComparison:
    """Compare OpenAPI document ``base`` with ``candidate``.

    Args:
        base: The previous document, a mapping as returned by :func:`json.loads`.
        candidate: The new document, a mapping as returned by :func:`json.loads`.

    Returns:
        An :class:`OpenApiComparison` with every change, sorted, and the
        ``has_breaking_changes`` gate verdict.  Changes that are not breaking
        are included with ``breaking=False``.

    Raises:
        TypeError: When a document is not a mapping.
        ValueError: When a part of a document is malformed, or a ``$ref`` is
            not local or cannot be resolved.
    """
    old_document = _load(base, "base")
    new_document = _load(candidate, "candidate")
    old_paths = _mapping(old_document.get("paths"), "base 'paths'")
    new_paths = _mapping(new_document.get("paths"), "candidate 'paths'")
    sink = _Sink(old_document, new_document)

    for path in sorted(set(old_paths) | set(new_paths)):
        where = _Where(path, None, None, None, path)
        if path not in new_paths:
            sink.emit(where, "", "path_removed", True, f"path {path} was removed")
            continue
        if path not in old_paths:
            sink.emit(where, "", "path_added", False, f"path {path} was added")
            continue
        old_item = _mapping(old_paths[path], f"base path {path}")
        new_item = _mapping(new_paths[path], f"candidate path {path}")
        old_ops = _operations(old_document, old_item, f"base {path}")
        new_ops = _operations(new_document, new_item, f"candidate {path}")
        for method in HTTP_METHODS:
            route = f"{method.upper()} {path}"
            op_where = _Where(path, method, None, None, route)
            if method in old_ops and method not in new_ops:
                sink.emit(op_where, "", "operation_removed", True, f"operation {route} was removed")
            elif method in new_ops and method not in old_ops:
                sink.emit(op_where, "", "operation_added", False, f"operation {route} was added")
            elif method in old_ops:
                _compare_operation(sink, path, method, old_ops[method], new_ops[method])

    return OpenApiComparison(tuple(sorted(sink.changes, key=_sort_key)))
