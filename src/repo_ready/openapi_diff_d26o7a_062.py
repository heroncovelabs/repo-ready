"""Compare two OpenAPI 3.x documents and classify breaking API changes.

Pure standard library.  :func:`compare_openapi` takes a base and a candidate
document (mappings, as returned by :func:`json.loads`) and compares, per path
and HTTP method, the parameters, the request body and its schema fields, and
the response status codes with their media types and schema properties.  It
returns a :class:`ComparisonResult` with one :class:`ChangeRecord` per
difference, sorted deterministically, and the gate verdict
:attr:`ComparisonResult.has_breaking_changes`.

Breaking (a client or consumer can fail):

``path_removed``, ``operation_removed``, ``response_removed``,
``media_type_removed``
    A path, method, status code or media type the base declares and the
    candidate does not.
``required_parameter_added``
    A new parameter that is required.
``parameter_became_required``
    An existing parameter that is now required.
``request_body_added_required``, ``request_body_became_required``
    A new required request body, or an existing one that is now required.
``required_field_added``, ``field_became_required``
    A new required request schema field, or an existing request field that is
    now required.
``response_property_removed``, ``response_property_became_optional``
    A response schema property that is gone, or that is no longer guaranteed.
``type_changed``
    A declared schema ``type`` that changed to another type.
``enum_narrowed``
    An enum that lost values, or that was added where the schema had none.

Non-breaking (additive or loosening):

``path_added``, ``operation_added``, ``response_added``, ``media_type_added``
    A new path, method, status code or media type.
``parameter_added``, ``parameter_removed``, ``parameter_became_optional``
    A new optional parameter, a parameter that is gone, or a required
    parameter that is now optional.
``request_body_added``, ``request_body_became_optional``,
``request_body_removed``
    A new optional request body, or a required one that is now optional, or a
    request body that is gone.
``field_added``, ``field_removed``, ``field_became_optional``
    A new optional schema field, or a request field that is gone or no longer
    required.
``response_property_became_required``
    A response property that is now always present.
``type_removed``
    A declared schema ``type`` that was dropped, so any type is accepted.
``enum_widened``
    An enum that gained values, or whose enum was removed altogether.

Each record names the path and method (``method`` is ``None`` for path-level
records) and a dotted ``location``, for example ``parameter.query.limit``,
``requestBody.application/json.address.zip`` or
``responses.200.application/json.items[].id``.

Local ``$ref`` pointers (``#/components/...``) are resolved, including
recursive schemas.  Schema composition keywords (``allOf``, ``oneOf``,
``anyOf``, ``not``) are not compared.  Parameters are matched by ``in`` and
``name``; an operation's parameters override the path-level ones.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

__all__ = [
    "BREAKING_KINDS",
    "HTTP_METHODS",
    "ChangeRecord",
    "ComparisonResult",
    "compare_openapi",
]

#: Keys of an OpenAPI path item that declare operations, in report order.
HTTP_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")

#: Change kinds that are breaking.  Every other kind is non-breaking.
BREAKING_KINDS = frozenset(
    {
        "path_removed",
        "operation_removed",
        "response_removed",
        "media_type_removed",
        "required_parameter_added",
        "parameter_became_required",
        "request_body_added_required",
        "request_body_became_required",
        "required_field_added",
        "field_became_required",
        "response_property_removed",
        "response_property_became_optional",
        "type_changed",
        "enum_narrowed",
    }
)

_MAX_REF_HOPS = 32


@dataclass(frozen=True)
class ChangeRecord:
    """One difference between the base and the candidate document.

    ``breaking`` is derived from ``kind``.  ``method`` is the lower-case HTTP
    method, or ``None`` for path-level records.  ``location`` is the dotted
    position of the change inside the path.
    """

    kind: str
    breaking: bool
    path: str
    method: str | None
    location: str
    message: str


@dataclass(frozen=True)
class ComparisonResult:
    """The sorted change records and the gate verdict."""

    changes: tuple[ChangeRecord, ...]

    @property
    def has_breaking_changes(self) -> bool:
        return any(change.breaking for change in self.changes)

    @property
    def breaking_changes(self) -> tuple[ChangeRecord, ...]:
        return tuple(change for change in self.changes if change.breaking)


class _Context:
    """Holds the two documents and collects change records while comparing."""

    def __init__(self, base: Mapping, candidate: Mapping) -> None:
        self.roots = (base, candidate)
        self.changes: list[ChangeRecord] = []
        self.path = ""
        self.method: str | None = None

    def emit(self, kind: str, location: str, message: str) -> None:
        self.changes.append(
            ChangeRecord(
                kind=kind,
                breaking=kind in BREAKING_KINDS,
                path=self.path,
                method=self.method,
                location=location,
                message=message,
            )
        )


def compare_openapi(base: object, candidate: object) -> ComparisonResult:
    """Compare ``base`` with ``candidate`` and return the classified changes.

    Both arguments must be mappings holding an OpenAPI document.  Raises
    :class:`TypeError` for other types and :class:`ValueError` for a document
    that is malformed or has a local ``$ref`` that does not resolve.
    """
    for label, document in (("base", base), ("candidate", candidate)):
        if not isinstance(document, Mapping):
            raise TypeError(f"{label} document must be a mapping, not {type(document).__name__}")
    ctx = _Context(base, candidate)  # type: ignore[arg-type]
    base_paths = _paths(ctx, 0)
    cand_paths = _paths(ctx, 1)

    for path in sorted(set(base_paths) | set(cand_paths)):
        ctx.path = path
        ctx.method = None
        if path not in cand_paths:
            ctx.emit("path_removed", "path", f"path {path} was removed")
        elif path not in base_paths:
            ctx.emit("path_added", "path", f"path {path} was added")
        else:
            _compare_path_item(ctx, base_paths[path], cand_paths[path])

    ctx.path = ""
    ctx.method = None
    ctx.changes.sort(key=_sort_key)
    return ComparisonResult(changes=tuple(ctx.changes))


def _sort_key(change: ChangeRecord) -> tuple[str, str, str, str, str]:
    return (change.path, change.method or "", change.location, change.kind, change.message)


def _paths(ctx: _Context, side: int) -> Mapping:
    paths = ctx.roots[side].get("paths")
    if paths is None:
        return {}
    if not isinstance(paths, Mapping):
        raise ValueError("'paths' must be a mapping")
    return paths


def _resolve(ctx: _Context, side: int, node: object) -> object:
    """Follow local ``$ref`` pointers on ``side`` until a non-reference node."""
    hops = 0
    while isinstance(node, Mapping) and "$ref" in node:
        hops += 1
        if hops > _MAX_REF_HOPS:
            raise ValueError(f"$ref chain too long at {node['$ref']!r}")
        node = _pointer(ctx.roots[side], node["$ref"])
    return node


def _pointer(document: Mapping, ref: object) -> object:
    if not isinstance(ref, str) or not ref.startswith("#"):
        raise ValueError(f"only local $ref pointers are supported, not {ref!r}")
    if ref == "#":
        return document
    if not ref.startswith("#/"):
        raise ValueError(f"unsupported $ref pointer {ref!r}")
    node: object = document
    for token in ref[2:].split("/"):
        token = token.replace("~1", "/").replace("~0", "~")
        if not isinstance(node, Mapping) or token not in node:
            raise ValueError(f"$ref {ref!r} does not resolve")
        node = node[token]
    return node


def _mapping(value: object, what: str) -> Mapping:
    if not isinstance(value, Mapping):
        raise ValueError(f"{what} must be a mapping")
    return value


def _compare_path_item(ctx: _Context, base_raw: object, cand_raw: object) -> None:
    base_item = _mapping(_resolve(ctx, 0, base_raw), "a path item")
    cand_item = _mapping(_resolve(ctx, 1, cand_raw), "a path item")
    for method in HTTP_METHODS:
        ctx.method = method
        base_op = base_item.get(method)
        cand_op = cand_item.get(method)
        if base_op is not None and cand_op is None:
            ctx.emit("operation_removed", "operation", f"{method.upper()} was removed")
        elif base_op is None and cand_op is not None:
            ctx.emit("operation_added", "operation", f"{method.upper()} was added")
        elif base_op is not None:
            _compare_operation(
                ctx,
                _mapping(base_op, "an operation"),
                base_item,
                _mapping(cand_op, "an operation"),
                cand_item,
            )
    ctx.method = None


def _compare_operation(
    ctx: _Context, base_op: Mapping, base_item: Mapping, cand_op: Mapping, cand_item: Mapping
) -> None:
    _compare_parameters(
        ctx,
        _parameters(ctx, 0, base_item, base_op),
        _parameters(ctx, 1, cand_item, cand_op),
    )
    _compare_request_body(ctx, base_op.get("requestBody"), cand_op.get("requestBody"))
    _compare_responses(ctx, base_op.get("responses"), cand_op.get("responses"))


def _parameters(ctx: _Context, side: int, item: Mapping, op: Mapping) -> dict[tuple[str, str], Mapping]:
    merged: dict[tuple[str, str], Mapping] = {}
    for source in (item.get("parameters") or [], op.get("parameters") or []):
        if not isinstance(source, list):
            raise ValueError("'parameters' must be a list")
        for raw in source:
            param = _mapping(_resolve(ctx, side, raw), "a parameter")
            merged[(str(param.get("in")), str(param.get("name")))] = param
    return merged


def _is_required_param(param: Mapping) -> bool:
    return param.get("required") is True or param.get("in") == "path"


def _compare_parameters(ctx: _Context, base: dict, cand: dict) -> None:
    for key in sorted(set(base) | set(cand)):
        location_in, name = key
        location = f"parameter.{location_in}.{name}"
        if key not in cand:
            ctx.emit("parameter_removed", location, f"{location_in} parameter {name} was removed")
            continue
        cand_required = _is_required_param(cand[key])
        if key not in base:
            if cand_required:
                ctx.emit("required_parameter_added", location, f"required {location_in} parameter {name} was added")
            else:
                ctx.emit("parameter_added", location, f"optional {location_in} parameter {name} was added")
            continue
        base_required = _is_required_param(base[key])
        if cand_required and not base_required:
            ctx.emit("parameter_became_required", location, f"{location_in} parameter {name} became required")
        elif base_required and not cand_required:
            ctx.emit("parameter_became_optional", location, f"{location_in} parameter {name} became optional")
        base_schema = _schema_of(ctx, 0, base[key])
        cand_schema = _schema_of(ctx, 1, cand[key])
        if base_schema is not None or cand_schema is not None:
            _compare_schema(ctx, "request", location, base_schema or {}, cand_schema or {}, [])


def _schema_of(ctx: _Context, side: int, node: Mapping) -> Mapping | None:
    schema = node.get("schema")
    if schema is None:
        return None
    return _mapping(_resolve(ctx, side, schema), "a schema")


def _compare_request_body(ctx: _Context, base_raw: object, cand_raw: object) -> None:
    location = "requestBody"
    base = None if base_raw is None else _mapping(_resolve(ctx, 0, base_raw), "a request body")
    cand = None if cand_raw is None else _mapping(_resolve(ctx, 1, cand_raw), "a request body")
    if base is None and cand is None:
        return
    if base is None:
        if cand.get("required") is True:
            ctx.emit("request_body_added_required", location, "a required request body was added")
        else:
            ctx.emit("request_body_added", location, "an optional request body was added")
        _compare_media_types(ctx, "request", location, {}, cand.get("content") or {})
        return
    if cand is None:
        ctx.emit("request_body_removed", location, "the request body was removed")
        return
    base_required = base.get("required") is True
    cand_required = cand.get("required") is True
    if cand_required and not base_required:
        ctx.emit("request_body_became_required", location, "the request body became required")
    elif base_required and not cand_required:
        ctx.emit("request_body_became_optional", location, "the request body became optional")
    _compare_media_types(ctx, "request", location, base.get("content") or {}, cand.get("content") or {})


def _compare_responses(ctx: _Context, base_raw: object, cand_raw: object) -> None:
    base = base_raw if isinstance(base_raw, Mapping) else {}
    cand = cand_raw if isinstance(cand_raw, Mapping) else {}
    for code in sorted(set(base) | set(cand), key=str):
        location = f"responses.{code}"
        if code not in cand:
            ctx.emit("response_removed", location, f"response {code} was removed")
            continue
        if code not in base:
            ctx.emit("response_added", location, f"response {code} was added")
            continue
        base_resp = _mapping(_resolve(ctx, 0, base[code]), "a response")
        cand_resp = _mapping(_resolve(ctx, 1, cand[code]), "a response")
        _compare_media_types(
            ctx, "response", location, base_resp.get("content") or {}, cand_resp.get("content") or {}
        )


def _compare_media_types(ctx: _Context, role: str, location: str, base: object, cand: object) -> None:
    base_content = _content(ctx, 0, base)
    cand_content = _content(ctx, 1, cand)
    for media in sorted(set(base_content) | set(cand_content)):
        media_location = f"{location}.{media}"
        if media not in cand_content:
            ctx.emit("media_type_removed", media_location, f"media type {media} was removed")
            continue
        if media not in base_content:
            ctx.emit("media_type_added", media_location, f"media type {media} was added")
            continue
        base_schema = _schema_of(ctx, 0, base_content[media])
        cand_schema = _schema_of(ctx, 1, cand_content[media])
        if base_schema is not None or cand_schema is not None:
            _compare_schema(ctx, role, media_location, base_schema or {}, cand_schema or {}, [])


def _content(ctx: _Context, side: int, content: object) -> dict[str, Mapping]:
    result: dict[str, Mapping] = {}
    for media, value in _mapping(content, "content").items():
        result[str(media)] = _mapping(_resolve(ctx, side, value), "a media type")
    return result


def _compare_schema(
    ctx: _Context,
    role: str,
    location: str,
    base_raw: object,
    cand_raw: object,
    stack: list,
) -> None:
    """Compare two schemas.  ``role`` is ``request`` or ``response``.

    ``stack`` holds the (base, candidate) schema pairs being compared on the
    current path, so a recursive schema stops at its first repetition.  Pairs
    that are only shared between sibling fields are compared at each location.
    """
    base = _mapping(_resolve(ctx, 0, base_raw), "a schema")
    cand = _mapping(_resolve(ctx, 1, cand_raw), "a schema")
    pair = (id(base), id(cand))
    if pair in stack:
        return
    stack.append(pair)
    try:
        _compare_schema_body(ctx, role, location, base, cand, stack)
    finally:
        stack.pop()


def _compare_schema_body(
    ctx: _Context, role: str, location: str, base: Mapping, cand: Mapping, stack: list
) -> None:
    base_type = base.get("type")
    cand_type = cand.get("type")
    if base_type != cand_type:
        if cand_type is None:
            ctx.emit("type_removed", location, f"type {base_type!r} was removed from {location}")
        else:
            ctx.emit(
                "type_changed",
                location,
                f"type of {location} changed from {base_type!r} to {cand_type!r}",
            )
    _compare_enum(ctx, location, base, cand)

    base_props = _properties(base)
    cand_props = _properties(cand)
    base_required = _required_set(base)
    cand_required = _required_set(cand)
    for name in sorted(set(base_props) | set(cand_props)):
        field_location = f"{location}.{name}"
        if name not in cand_props:
            if role == "response":
                ctx.emit("response_property_removed", field_location, f"response property {name} was removed")
            else:
                ctx.emit("field_removed", field_location, f"request field {name} was removed")
            continue
        if name not in base_props:
            if role == "request" and name in cand_required:
                ctx.emit("required_field_added", field_location, f"required request field {name} was added")
            else:
                ctx.emit("field_added", field_location, f"field {name} was added")
            continue
        base_field_required = name in base_required
        cand_field_required = name in cand_required
        if cand_field_required and not base_field_required:
            if role == "request":
                ctx.emit("field_became_required", field_location, f"request field {name} became required")
            else:
                ctx.emit(
                    "response_property_became_required",
                    field_location,
                    f"response property {name} became required",
                )
        elif base_field_required and not cand_field_required:
            if role == "request":
                ctx.emit("field_became_optional", field_location, f"request field {name} became optional")
            else:
                ctx.emit(
                    "response_property_became_optional",
                    field_location,
                    f"response property {name} became optional",
                )
        _compare_schema(ctx, role, field_location, base_props[name], cand_props[name], stack)

    if "items" in base and "items" in cand:
        _compare_schema(ctx, role, f"{location}[]", base["items"], cand["items"], stack)


def _properties(schema: Mapping) -> Mapping:
    props = schema.get("properties")
    return props if isinstance(props, Mapping) else {}


def _required_set(schema: Mapping) -> frozenset:
    required = schema.get("required")
    if isinstance(required, list):
        return frozenset(str(name) for name in required)
    return frozenset()


def _compare_enum(ctx: _Context, location: str, base: Mapping, cand: Mapping) -> None:
    base_enum = base.get("enum")
    cand_enum = cand.get("enum")
    if base_enum is None and cand_enum is None:
        return
    if cand_enum is None:
        ctx.emit("enum_widened", location, f"enum was removed from {location}")
        return
    if not isinstance(cand_enum, list):
        raise ValueError("'enum' must be a list")
    if base_enum is None:
        ctx.emit("enum_narrowed", location, f"enum was added to {location}")
        return
    if not isinstance(base_enum, list):
        raise ValueError("'enum' must be a list")
    removed = [value for value in base_enum if value not in cand_enum]
    added = [value for value in cand_enum if value not in base_enum]
    if removed:
        ctx.emit("enum_narrowed", location, f"enum of {location} lost values {removed!r}")
    elif added:
        ctx.emit("enum_widened", location, f"enum of {location} gained values {added!r}")
