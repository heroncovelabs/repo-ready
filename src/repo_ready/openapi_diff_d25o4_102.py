"""Compare two OpenAPI 3.x spec subsets and classify changes as breaking or not.

Pure standard library.  :func:`compare_openapi` takes a base and a candidate
document (mappings, or JSON text) and returns an :class:`OpenApiDiffReport`
with deterministically sorted :class:`ChangeRecord` entries and a
``has_breaking_changes`` gate verdict.

Covered areas:

* paths and HTTP methods (removed endpoints are breaking; added ones are not),
* parameters (a parameter newly required is breaking; a new optional one is not;
  a removed parameter is breaking),
* request body JSON schema fields (a newly required field is breaking; an
  additive optional field is not; a removed field is breaking),
* enum values (removed values are breaking, added values are not),
* response status codes (a removed status code is breaking; added ones are not),
* response schema properties (a removed property is breaking; added ones are not),
* nested object properties and array ``items`` (recursed into).

Local ``$ref`` pointers (``#/...``) are resolved for parameters, request
bodies, responses and schemas.  Other ``$ref`` forms raise ``ValueError``.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field

__all__ = [
    "BREAKING",
    "NON_BREAKING",
    "ChangeRecord",
    "OpenApiDiffReport",
    "compare_openapi",
]

BREAKING = "breaking"
NON_BREAKING = "non_breaking"

_HTTP_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")
_METHOD_ORDER = {method: index for index, method in enumerate(_HTTP_METHODS)}
_MAX_REF_DEPTH = 32


@dataclass(frozen=True)
class ChangeRecord:
    """One change between the base and candidate documents.

    ``location`` is the JSON-pointer-like location of the change, such as
    ``paths./pets.get.parameters.limit`` or
    ``paths./pets.post.requestBody.properties.name``.  ``severity`` is
    :data:`BREAKING` or :data:`NON_BREAKING`.
    """

    severity: str
    kind: str
    path: str
    method: str | None
    location: str
    detail: str

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class OpenApiDiffReport:
    """Sorted change records plus the gate verdict."""

    changes: tuple[ChangeRecord, ...] = field(default_factory=tuple)

    @property
    def breaking(self) -> tuple[ChangeRecord, ...]:
        return tuple(c for c in self.changes if c.severity == BREAKING)

    @property
    def has_breaking_changes(self) -> bool:
        return any(c.severity == BREAKING for c in self.changes)

    def to_dict(self) -> dict[str, object]:
        return {
            "has_breaking_changes": self.has_breaking_changes,
            "changes": [c.to_dict() for c in self.changes],
        }


def _load(document: object, label: str) -> Mapping:
    if isinstance(document, (str, bytes, bytearray)):
        try:
            document = json.loads(document)
        except ValueError as error:
            raise ValueError(f"{label} is not valid JSON: {error}") from None
    if not isinstance(document, Mapping):
        raise TypeError(f"{label} must be a JSON object, got {type(document).__name__}")
    return document


def _resolve(root: Mapping, node: object, label: str) -> object:
    """Follow local ``$ref`` pointers from ``node``; reject anything else."""
    for _ in range(_MAX_REF_DEPTH):
        if not (isinstance(node, Mapping) and "$ref" in node):
            return node
        ref = node["$ref"]
        if not isinstance(ref, str) or not ref.startswith("#/"):
            raise ValueError(f"{label}: only local $ref pointers are supported, got {ref!r}")
        target: object = root
        for token in ref[2:].split("/"):
            token = token.replace("~1", "/").replace("~0", "~")
            if not isinstance(target, Mapping) or token not in target:
                raise ValueError(f"{label}: unresolved $ref {ref!r}")
            target = target[token]
        node = target
    raise ValueError(f"{label}: $ref chain too deep or circular")


def _mapping(value: object, label: str) -> Mapping:
    if not isinstance(value, Mapping):
        raise ValueError(f"{label} must be an object")
    return value


def _paths(document: Mapping, label: str) -> Mapping:
    paths = document.get("paths")
    if paths is None:
        return {}
    paths = _mapping(paths, f"{label}: 'paths'")
    for key, item in paths.items():
        _mapping(item, f"{label}: path item {key!r}")
    return paths


def _parameters(root: Mapping, declared: object, label: str) -> dict[tuple[str, str], dict]:
    """Map ``(location, name)`` to the resolved parameter object."""
    if declared is None:
        return {}
    if not isinstance(declared, list):
        raise ValueError(f"{label}: 'parameters' must be an array")
    result: dict[tuple[str, str], dict] = {}
    for entry in declared:
        parameter = _mapping(_resolve(root, entry, label), f"{label}: parameter")
        name, location = parameter.get("name"), parameter.get("in")
        if not isinstance(name, str) or not isinstance(location, str):
            raise ValueError(f"{label}: parameter needs string 'name' and 'in'")
        required = location == "path" or parameter.get("required") is True
        result[(location, name)] = {"required": required, "schema": parameter.get("schema")}
    return result


def _operation_parameters(
    root: Mapping, item: Mapping, operation: Mapping, label: str
) -> dict[tuple[str, str], dict]:
    """Path-level parameters overridden by operation-level ones."""
    shared = _parameters(root, item.get("parameters"), label)
    own = _parameters(root, operation.get("parameters"), label)
    return {**shared, **own}


def _schema_of(root: Mapping, container: object, label: str) -> Mapping | None:
    """Return the JSON schema under a media-type object, or None when absent."""
    container = _mapping(_resolve(root, container, label), label)
    content = container.get("content")
    if content is None:
        return None
    content = _mapping(content, f"{label} content")
    media = content.get("application/json")
    if media is None:
        return None
    media = _mapping(media, f"{label} application/json")
    schema = media.get("schema")
    if schema is None:
        return None
    return _mapping(_resolve(root, schema, f"{label} schema"), f"{label} schema")


def _request_schema(root: Mapping, operation: Mapping, label: str) -> Mapping | None:
    body = operation.get("requestBody")
    if body is None:
        return None
    return _schema_of(root, body, f"{label} requestBody")


def _responses(root: Mapping, operation: Mapping, label: str) -> dict[str, object]:
    responses = operation.get("responses")
    if responses is None:
        return {}
    responses = _mapping(responses, f"{label} responses")
    return {str(code): response for code, response in responses.items()}

_MAX_SCHEMA_DEPTH = 64


def _record(
    sink: list[ChangeRecord],
    severity: str,
    kind: str,
    path: str,
    method: str | None,
    location: str,
    detail: str,
) -> None:
    sink.append(ChangeRecord(severity, kind, path, method, location, detail))


def _enum_values(schema: Mapping) -> list | None:
    values = schema.get("enum")
    if values is None:
        return None
    if not isinstance(values, list):
        raise ValueError("'enum' must be an array")
    return values


def _diff_schema(
    root_old: Mapping,
    root_new: Mapping,
    old: Mapping,
    new: Mapping,
    where: str,
    ctx: tuple[str, str | None, str],
    is_request: bool,
    depth: int,
    sink: list[ChangeRecord],
) -> None:
    """Compare two resolved schemas.  ``ctx`` is ``(path, method, label)``.

    In request bodies a new required field and a removed field are breaking
    for the caller only when required; a removed optional request field is
    accepted by the server, so it is non-breaking.  In responses a removed
    property is breaking because clients may read it.
    """
    if depth > _MAX_SCHEMA_DEPTH:
        raise ValueError(f"schema nesting exceeds {_MAX_SCHEMA_DEPTH} levels")
    path, method, _ = ctx

    old_props = _mapping(old.get("properties") or {}, f"{where} properties")
    new_props = _mapping(new.get("properties") or {}, f"{where} properties")
    old_required = set(old.get("required") or [])
    new_required = set(new.get("required") or [])

    for name in sorted(old_props):
        loc = f"{where}.{name}"
        if name not in new_props:
            if is_request:
                _record(sink, NON_BREAKING, "request_field_removed", path, method, loc,
                        f"request field {name!r} was removed")
            else:
                _record(sink, BREAKING, "response_property_removed", path, method, loc,
                        f"response property {name!r} was removed")
            continue
        old_sub = _mapping(_resolve(root_old, old_props[name], loc), loc)
        new_sub = _mapping(_resolve(root_new, new_props[name], loc), loc)
        _diff_leaf(root_old, root_new, old_sub, new_sub, loc, ctx, is_request, depth, sink)

    for name in sorted(new_props):
        if name in old_props:
            continue
        loc = f"{where}.{name}"
        if name in new_required and is_request:
            _record(sink, BREAKING, "request_field_required_added", path, method, loc,
                    f"new required request field {name!r} was added")
        else:
            _record(sink, NON_BREAKING, "field_added", path, method, loc,
                    f"optional field {name!r} was added")

    for name in sorted(old_required & set(new_props) & set(old_props)):
        if name not in new_required and not is_request:
            _record(sink, NON_BREAKING, "response_field_no_longer_required", path, method,
                    f"{where}.{name}", f"response field {name!r} is no longer required")
    for name in sorted((new_required - old_required) & set(old_props)):
        if is_request:
            _record(sink, BREAKING, "request_field_required_added", path, method,
                    f"{where}.{name}", f"request field {name!r} became required")
        else:
            _record(sink, NON_BREAKING, "response_field_required_added", path, method,
                    f"{where}.{name}", f"response field {name!r} is now always present")


def _diff_leaf(
    root_old: Mapping,
    root_new: Mapping,
    old: Mapping,
    new: Mapping,
    loc: str,
    ctx: tuple[str, str | None, str],
    is_request: bool,
    depth: int,
    sink: list[ChangeRecord],
) -> None:
    """Compare one property's schema: enum values, then nested objects and arrays."""
    path, method, _ = ctx
    old_enum, new_enum = _enum_values(old), _enum_values(new)
    if old_enum is not None and new_enum is not None:
        removed = [v for v in old_enum if v not in new_enum]
        added = [v for v in new_enum if v not in old_enum]
        if removed:
            # Removing an enum value breaks a caller on either side: a request
            # may send it and a response may return it.
            _record(sink, BREAKING, "enum_value_removed", path, method, loc,
                    f"enum values removed from {loc}: {removed!r}")
        if added:
            _record(sink, NON_BREAKING, "enum_value_added", path, method, loc,
                    f"enum values added to {loc}: {added!r}")
    elif old_enum is not None and new_enum is None:
        _record(sink, NON_BREAKING, "enum_constraint_dropped", path, method, loc,
                f"enum constraint dropped from {loc}")
    elif old_enum is None and new_enum is not None:
        _record(sink, BREAKING, "enum_constraint_added", path, method, loc,
                f"enum constraint added to {loc}")

    if "properties" in old or "properties" in new:
        _diff_schema(root_old, root_new, old, new, loc, ctx, is_request, depth + 1, sink)

    if isinstance(old.get("items"), Mapping) and isinstance(new.get("items"), Mapping):
        old_items = _mapping(_resolve(root_old, old["items"], loc), f"{loc}.items")
        new_items = _mapping(_resolve(root_new, new["items"], loc), f"{loc}.items")
        _diff_leaf(root_old, root_new, old_items, new_items, f"{loc}[]", ctx,
                   is_request, depth + 1, sink)


def _diff_parameters(
    root_old: Mapping,
    root_new: Mapping,
    old_params: dict,
    new_params: dict,
    ctx: tuple[str, str | None, str],
    sink: list[ChangeRecord],
) -> None:
    path, method, _ = ctx
    for key in sorted(old_params):
        location, name = key
        loc = f"{ctx[2]}.parameters.{name}"
        if key not in new_params:
            _record(sink, NON_BREAKING, "parameter_removed", path, method, loc,
                    f"{location} parameter {name!r} was removed")
            continue
        was_required = old_params[key]["required"]
        now_required = new_params[key]["required"]
        if now_required and not was_required:
            _record(sink, BREAKING, "parameter_required_added", path, method, loc,
                    f"{location} parameter {name!r} is now required")
    for key in sorted(new_params):
        location, name = key
        if key in old_params:
            continue
        loc = f"{ctx[2]}.parameters.{name}"
        if new_params[key]["required"]:
            _record(sink, BREAKING, "parameter_required_added", path, method, loc,
                    f"new required {location} parameter {name!r} was added")
        else:
            _record(sink, NON_BREAKING, "parameter_added", path, method, loc,
                    f"new optional {location} parameter {name!r} was added")



_SEVERITY_ORDER = {BREAKING: 0, NON_BREAKING: 1}


def _change_sort_key(change: ChangeRecord) -> tuple:
    return (
        _SEVERITY_ORDER[change.severity],
        change.path,
        -1 if change.method is None else _METHOD_ORDER.get(change.method, len(_HTTP_METHODS)),
        change.location,
        change.kind,
        change.detail,
    )


def _diff_operation(
    root_old: Mapping,
    root_new: Mapping,
    old_item: Mapping,
    new_item: Mapping,
    old_op: Mapping,
    new_op: Mapping,
    path: str,
    method: str,
    sink: list[ChangeRecord],
) -> None:
    label = f"paths.{path}.{method}"
    ctx = (path, method, label)
    _diff_parameters(
        root_old,
        root_new,
        _operation_parameters(root_old, old_item, old_op, label),
        _operation_parameters(root_new, new_item, new_op, label),
        ctx,
        sink,
    )

    old_body = _request_schema(root_old, old_op, label)
    new_body = _request_schema(root_new, new_op, label)
    if old_body is None and new_body is not None:
        _record(sink, BREAKING, "request_body_added", path, method, f"{label}.requestBody",
                "a JSON request body was added")
    elif old_body is not None and new_body is None:
        _record(sink, NON_BREAKING, "request_body_removed", path, method, f"{label}.requestBody",
                "the JSON request body was removed")
    elif old_body is not None and new_body is not None:
        _diff_schema(root_old, root_new, old_body, new_body, f"{label}.requestBody",
                     ctx, True, 0, sink)

    old_responses = _responses(root_old, old_op, label)
    new_responses = _responses(root_new, new_op, label)
    for code in sorted(old_responses):
        loc = f"{label}.responses.{code}"
        if code not in new_responses:
            _record(sink, BREAKING, "response_status_removed", path, method, loc,
                    f"response status {code} was removed")
            continue
        old_schema = _schema_of(root_old, old_responses[code], loc)
        new_schema = _schema_of(root_new, new_responses[code], loc)
        if old_schema is not None and new_schema is not None:
            _diff_schema(root_old, root_new, old_schema, new_schema, loc, ctx, False, 0, sink)
    for code in sorted(set(new_responses) - set(old_responses)):
        _record(sink, NON_BREAKING, "response_status_added", path, method,
                f"{label}.responses.{code}", f"response status {code} was added")


def compare_openapi(base: object, candidate: object) -> OpenApiDiffReport:
    """Compare ``base`` with ``candidate`` and classify each change.

    Args:
        base: The previous OpenAPI document, as a mapping or JSON text.
        candidate: The proposed OpenAPI document, as a mapping or JSON text.

    Returns:
        An :class:`OpenApiDiffReport` whose changes are sorted with breaking
        changes first, then by path, method, location, kind and detail.
        ``has_breaking_changes`` is true when any change is breaking.

    Raises:
        TypeError: When a document is not a JSON object.
        ValueError: When a document is not valid JSON, is malformed in the
            parts this module reads, or holds a ``$ref`` that is not local
            or cannot be resolved.
    """
    old_root = _load(base, "base")
    new_root = _load(candidate, "candidate")
    old_paths = _paths(old_root, "base")
    new_paths = _paths(new_root, "candidate")
    sink: list[ChangeRecord] = []

    for path in sorted(old_paths):
        if path not in new_paths:
            _record(sink, BREAKING, "path_removed", path, None, f"paths.{path}",
                    f"path {path} was removed")
            continue
        old_item, new_item = old_paths[path], new_paths[path]
        old_methods = {m: old_item[m] for m in _HTTP_METHODS if m in old_item}
        new_methods = {m: new_item[m] for m in _HTTP_METHODS if m in new_item}
        for method in sorted(old_methods, key=_METHOD_ORDER.__getitem__):
            if method not in new_methods:
                _record(sink, BREAKING, "operation_removed", path, method,
                        f"paths.{path}.{method}",
                        f"operation {method.upper()} {path} was removed")
                continue
            _diff_operation(
                old_root, new_root, old_item, new_item,
                _mapping(old_methods[method], f"base {path} {method}"),
                _mapping(new_methods[method], f"candidate {path} {method}"),
                path, method, sink,
            )
        for method in sorted(set(new_methods) - set(old_methods), key=_METHOD_ORDER.__getitem__):
            _record(sink, NON_BREAKING, "operation_added", path, method,
                    f"paths.{path}.{method}", f"operation {method.upper()} {path} was added")

    for path in sorted(set(new_paths) - set(old_paths)):
        _record(sink, NON_BREAKING, "path_added", path, None, f"paths.{path}",
                f"path {path} was added")

    changes = tuple(sorted(sink, key=_change_sort_key))
    return OpenApiDiffReport(changes=changes)
