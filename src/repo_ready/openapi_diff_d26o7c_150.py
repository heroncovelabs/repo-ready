"""Compare two OpenAPI 3.x spec subsets and classify changes as breaking or not.

Pure standard library.  :func:`compare_openapi` takes a base and a candidate
document (mappings or JSON text) and returns an :class:`OpenApiDiffReport`
holding deterministic, sorted :class:`OpenApiChange` records plus the boolean
gate verdict ``has_breaking_changes``.

Compared surfaces:

``paths`` / HTTP methods
    A removed path is breaking (``path_removed``); a removed method on a kept
    path is breaking (``operation_removed``); an added path or method is
    non-breaking (``path_added`` / ``operation_added``).
``parameters``
    A parameter that becomes required, or is newly added as required, is
    breaking (``parameter_required_added``).  Removing a parameter is breaking
    (``parameter_removed``).  Optional additions are non-breaking
    (``parameter_added``).  Path parameters are always required.
``request body``
    Each schema under ``requestBody.content.<media>.schema`` is walked.  A
    new required property is breaking (``request_field_required_added``); a
    new optional property is non-breaking (``request_field_added``); a
    removed property is breaking (``request_field_removed``).  A narrowed
    ``enum`` is breaking (``enum_narrowed``), a widened one non-breaking
    (``enum_widened``).  Nested ``properties`` and ``items`` are recursed.
``responses``
    A removed status code is breaking (``response_removed``); an added one is
    non-breaking (``response_added``).  Within a kept status code, removed
    response properties are breaking (``response_field_removed``), added ones
    non-breaking (``response_field_added``).  Nested properties are recursed.

Local ``$ref`` pointers (``#/...``) are resolved for parameters, schemas and
responses.  Malformed structures raise :class:`ValueError` or
:class:`TypeError`.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import asdict, dataclass

__all__ = [
    "BREAKING_KINDS",
    "CHANGE_KINDS",
    "HTTP_METHODS",
    "OpenApiChange",
    "OpenApiDiffReport",
    "compare_openapi",
]

HTTP_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")
_METHOD_ORDER = {method: index for index, method in enumerate(HTTP_METHODS)}

#: Kinds of change, in the order they are reported for one location.
CHANGE_KINDS = (
    "path_removed",
    "path_added",
    "operation_removed",
    "operation_added",
    "parameter_removed",
    "parameter_required_added",
    "parameter_added",
    "request_field_removed",
    "request_field_required_added",
    "request_field_added",
    "response_removed",
    "response_added",
    "response_field_removed",
    "response_field_added",
    "enum_narrowed",
    "enum_widened",
)
_KIND_ORDER = {kind: index for index, kind in enumerate(CHANGE_KINDS)}

#: Kinds that break existing clients.
BREAKING_KINDS = frozenset(
    {
        "path_removed",
        "operation_removed",
        "parameter_removed",
        "parameter_required_added",
        "request_field_removed",
        "request_field_required_added",
        "response_removed",
        "response_field_removed",
        "enum_narrowed",
    }
)

_PARAM_LOCATIONS = ("path", "query", "header", "cookie")
_MAX_DEPTH = 32


@dataclass(frozen=True)
class OpenApiChange:
    """One change between two OpenAPI documents.

    ``method`` is the lower-case HTTP method or ``None`` for path-level
    changes.  ``subject`` names the parameter, property, status code or enum
    value involved (``None`` when not applicable).  ``breaking`` is derived
    from ``kind`` by :data:`BREAKING_KINDS`.
    """

    kind: str
    path: str
    method: str | None
    subject: str | None
    breaking: bool
    message: str

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class OpenApiDiffReport:
    """Sorted change records and the compatibility gate verdict."""

    changes: tuple[OpenApiChange, ...]
    has_breaking_changes: bool

    @property
    def breaking(self) -> tuple[OpenApiChange, ...]:
        return tuple(change for change in self.changes if change.breaking)

    @property
    def non_breaking(self) -> tuple[OpenApiChange, ...]:
        return tuple(change for change in self.changes if not change.breaking)

    def to_dict(self) -> dict[str, object]:
        return {
            "has_breaking_changes": self.has_breaking_changes,
            "changes": [change.to_dict() for change in self.changes],
        }


# ---------------------------------------------------------------------------
# Loading and reference resolution
# ---------------------------------------------------------------------------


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
    """Follow local ``$ref`` pointers from ``node``; reject cycles and others."""
    seen: set[str] = set()
    depth = 0
    while isinstance(node, Mapping) and "$ref" in node:
        depth += 1
        if depth > _MAX_DEPTH:
            raise ValueError(f"{label}: $ref chain too deep")
        ref = node["$ref"]
        if not isinstance(ref, str) or not ref.startswith("#/"):
            raise ValueError(f"{label}: only local $ref pointers are supported, got {ref!r}")
        if ref in seen:
            raise ValueError(f"{label}: circular $ref {ref!r}")
        seen.add(ref)
        target: object = root
        for token in ref[2:].split("/"):
            token = token.replace("~1", "/").replace("~0", "~")
            if not isinstance(target, Mapping) or token not in target:
                raise ValueError(f"{label}: unresolved $ref {ref!r}")
            target = target[token]
        node = target
    return node


def _mapping(value: object, label: str) -> Mapping:
    if not isinstance(value, Mapping):
        raise ValueError(f"{label} must be an object")
    return value


# ---------------------------------------------------------------------------
# Parameters
# ---------------------------------------------------------------------------


def _parameters(root: Mapping, declared: object, label: str) -> dict[tuple[str, str], bool]:
    """Map each parameter's ``(location, name)`` to whether it is required."""
    if declared is None:
        return {}
    if not isinstance(declared, list):
        raise ValueError(f"{label}: 'parameters' must be an array")
    result: dict[tuple[str, str], bool] = {}
    for entry in declared:
        parameter = _resolve(root, entry, label)
        if not isinstance(parameter, Mapping):
            raise ValueError(f"{label}: parameter must be an object")
        name, location = parameter.get("name"), parameter.get("in")
        if not isinstance(name, str) or not name:
            raise ValueError(f"{label}: parameter needs a non-empty string 'name'")
        if not isinstance(location, str) or location not in _PARAM_LOCATIONS:
            raise ValueError(f"{label}: parameter {name!r} has invalid 'in' {location!r}")
        required = location == "path" or parameter.get("required") is True
        result[(location, name)] = required
    return result


def _operation_parameters(
    root: Mapping, item: Mapping, operation: Mapping, label: str
) -> dict[tuple[str, str], bool]:
    shared = _parameters(root, item.get("parameters"), label)
    own = _parameters(root, operation.get("parameters"), label)
    return {**shared, **own}


# ---------------------------------------------------------------------------
# Schemas (request bodies and responses)
# ---------------------------------------------------------------------------


def _schema_of(root: Mapping, content: object, label: str) -> Mapping | None:
    """Return the schema of the first media type in a ``content`` map, if any."""
    if content is None:
        return None
    content = _mapping(content, f"{label} content")
    for media_name in sorted(content):
        media = _mapping(_resolve(root, content[media_name], label), f"{label} {media_name}")
        schema = media.get("schema")
        if schema is None:
            continue
        resolved = _resolve(root, schema, label)
        if not isinstance(resolved, Mapping):
            raise ValueError(f"{label}: schema must be an object")
        return resolved
    return None


def _required_set(schema: Mapping, label: str) -> set[str]:
    required = schema.get("required", [])
    if required is None:
        return set()
    if not isinstance(required, list) or not all(isinstance(item, str) for item in required):
        raise ValueError(f"{label}: 'required' must be an array of strings")
    return set(required)


def _properties(root: Mapping, schema: Mapping, label: str) -> dict[str, Mapping]:
    props = schema.get("properties", {})
    if props is None:
        return {}
    props = _mapping(props, f"{label} properties")
    result: dict[str, Mapping] = {}
    for name, sub in props.items():
        resolved = _resolve(root, sub, f"{label}.{name}")
        if not isinstance(resolved, Mapping):
            raise ValueError(f"{label}.{name}: property schema must be an object")
        result[name] = resolved
    return result


def _enum_values(schema: Mapping, label: str) -> list | None:
    values = schema.get("enum")
    if values is None:
        return None
    if not isinstance(values, list):
        raise ValueError(f"{label}: 'enum' must be an array")
    return values


def _subschema(root: Mapping, schema: Mapping, label: str) -> Mapping | None:
    """Return the nested schema under ``items`` if present (resolved)."""
    items = schema.get("items")
    if items is None:
        return None
    resolved = _resolve(root, items, label)
    if not isinstance(resolved, Mapping):
        raise ValueError(f"{label}: 'items' must be an object")
    return resolved


def _change(
    kind: str, path: str, method: str | None, subject: str | None, message: str
) -> OpenApiChange:
    return OpenApiChange(kind, path, method, subject, kind in BREAKING_KINDS, message)


def _body_schema(root: Mapping, operation: Mapping, label: str) -> Mapping | None:
    body = operation.get("requestBody")
    if body is None:
        return None
    body = _mapping(_resolve(root, body, label), f"{label} requestBody")
    return _schema_of(root, body.get("content"), f"{label} requestBody")


def _response_schemas(root: Mapping, operation: Mapping, label: str) -> dict[str, Mapping | None]:
    responses = operation.get("responses")
    if responses is None:
        return {}
    responses = _mapping(responses, f"{label} responses")
    result: dict[str, Mapping | None] = {}
    for status, response in responses.items():
        where = f"{label} response {status}"
        resolved = _mapping(_resolve(root, response, where), where)
        result[str(status)] = _schema_of(root, resolved.get("content"), where)
    return result


def _diff_schema(
    old_root: Mapping,
    new_root: Mapping,
    old: Mapping,
    new: Mapping,
    scope: str,
    path: str,
    method: str,
    prefix: str,
    depth: int,
    out: list[OpenApiChange],
) -> None:
    """Append changes between two schemas.

    ``scope`` is ``"request"`` or ``"response"`` and decides which kinds are
    used for field changes.  ``prefix`` names the position inside the body
    (``"address."`` for a nested property, ``"tags[]."`` for array items).
    """
    if depth > _MAX_DEPTH:
        raise ValueError(f"{path} {method}: schema nesting exceeds {_MAX_DEPTH}")
    label = f"{path} {method}"
    route = f"{method.upper()} {path}"
    here = prefix.rstrip(".") or None

    old_enum = _enum_values(old, label)
    new_enum = _enum_values(new, label)
    if old_enum is not None or new_enum is not None:
        if old_enum is None:
            out.append(_change("enum_narrowed", path, method, here,
                               f"{route} {here or 'body'} gained an enum constraint"))
        elif new_enum is None:
            out.append(_change("enum_widened", path, method, here,
                               f"{route} {here or 'body'} dropped its enum constraint"))
        else:
            removed = [value for value in old_enum if value not in new_enum]
            added = [value for value in new_enum if value not in old_enum]
            if removed:
                out.append(_change("enum_narrowed", path, method, here,
                                   f"{route} {here or 'body'} no longer accepts {removed!r}"))
            if added:
                out.append(_change("enum_widened", path, method, here,
                                   f"{route} {here or 'body'} now accepts {added!r}"))

    old_props = _properties(old_root, old, label)
    new_props = _properties(new_root, new, label)
    old_required = _required_set(old, label)
    new_required = _required_set(new, label)
    is_request = scope == "request"

    for name in sorted(old_props):
        if name in new_props:
            continue
        kind = "request_field_removed" if is_request else "response_field_removed"
        out.append(_change(kind, path, method, prefix + name,
                           f"{route} {scope} field {prefix + name!r} was removed"))

    for name in sorted(new_props):
        subject = prefix + name
        if name not in old_props:
            if is_request and name in new_required:
                out.append(_change("request_field_required_added", path, method, subject,
                                   f"{route} request field {subject!r} is now required"))
            else:
                kind = "request_field_added" if is_request else "response_field_added"
                out.append(_change(kind, path, method, subject,
                                   f"{route} {scope} field {subject!r} was added"))
            continue
        if is_request and name in new_required and name not in old_required:
            out.append(_change("request_field_required_added", path, method, subject,
                               f"{route} request field {subject!r} is now required"))
        _diff_schema(old_root, new_root, old_props[name], new_props[name], scope,
                     path, method, subject + ".", depth + 1, out)

    old_items = _subschema(old_root, old, label)
    new_items = _subschema(new_root, new, label)
    if old_items is not None and new_items is not None:
        _diff_schema(old_root, new_root, old_items, new_items, scope,
                     path, method, prefix + "[].", depth + 1, out)


def _diff_operation(
    old_root: Mapping,
    new_root: Mapping,
    old_item: Mapping,
    new_item: Mapping,
    old_op: Mapping,
    new_op: Mapping,
    path: str,
    method: str,
    out: list[OpenApiChange],
) -> None:
    label = f"{path} {method}"
    route = f"{method.upper()} {path}"

    old_params = _operation_parameters(old_root, old_item, old_op, f"before {label}")
    new_params = _operation_parameters(new_root, new_item, new_op, f"after {label}")
    for key in sorted(old_params):
        if key not in new_params:
            location, name = key
            out.append(_change("parameter_removed", path, method, name,
                               f"{route} {location} parameter {name!r} was removed"))
    for key in sorted(new_params):
        location, name = key
        required = new_params[key]
        if key in old_params:
            if required and not old_params[key]:
                out.append(_change("parameter_required_added", path, method, name,
                                   f"{route} now requires {location} parameter {name!r}"))
        elif required:
            out.append(_change("parameter_required_added", path, method, name,
                               f"{route} now requires {location} parameter {name!r}"))
        else:
            out.append(_change("parameter_added", path, method, name,
                               f"{route} gained optional {location} parameter {name!r}"))

    old_body = _body_schema(old_root, old_op, f"before {label}")
    new_body = _body_schema(new_root, new_op, f"after {label}")
    if old_body is not None and new_body is not None:
        _diff_schema(old_root, new_root, old_body, new_body, "request",
                     path, method, "", 0, out)

    old_resp = _response_schemas(old_root, old_op, f"before {label}")
    new_resp = _response_schemas(new_root, new_op, f"after {label}")
    for status in sorted(old_resp):
        if status not in new_resp:
            out.append(_change("response_removed", path, method, status,
                               f"{route} response {status} was removed"))
    for status in sorted(new_resp):
        if status not in old_resp:
            out.append(_change("response_added", path, method, status,
                               f"{route} response {status} was added"))
            continue
        old_schema, new_schema = old_resp[status], new_resp[status]
        if old_schema is not None and new_schema is not None:
            _diff_schema(old_root, new_root, old_schema, new_schema, "response",
                         path, method, "", 0, out)


def _sort_key(change: OpenApiChange) -> tuple:
    return (
        change.path,
        -1 if change.method is None else _METHOD_ORDER[change.method],
        _KIND_ORDER[change.kind],
        change.subject or "",
        change.message,
    )


def compare_openapi(base: object, candidate: object) -> OpenApiDiffReport:
    """Compare OpenAPI document ``base`` with ``candidate``.

    Args:
        base: The previous document, as a mapping or JSON text.
        candidate: The new document, as a mapping or JSON text.

    Returns:
        An :class:`OpenApiDiffReport` whose ``changes`` are sorted by path,
        method, kind and subject, and whose ``has_breaking_changes`` is true
        when any change is breaking.  No changes means the candidate is
        compatible with the base.

    Raises:
        TypeError: When a document is not a JSON object.
        ValueError: When a document is not valid JSON or is malformed, or a
            ``$ref`` is not local, cannot be resolved, or is circular.
    """
    old_root = _load(base, "base")
    new_root = _load(candidate, "candidate")
    old_paths = _mapping(old_root.get("paths", {}), "base paths")
    new_paths = _mapping(new_root.get("paths", {}), "candidate paths")
    changes: list[OpenApiChange] = []

    for path in sorted(old_paths):
        if path not in new_paths:
            changes.append(_change("path_removed", path, None, None,
                                   f"path {path} was removed"))
    for path in sorted(new_paths):
        if path not in old_paths:
            changes.append(_change("path_added", path, None, None,
                                   f"path {path} was added"))

    for path in sorted(old_paths):
        if path not in new_paths:
            continue
        old_item = _mapping(_resolve(old_root, old_paths[path], f"base {path}"), f"base {path}")
        new_item = _mapping(_resolve(new_root, new_paths[path], f"candidate {path}"),
                            f"candidate {path}")
        for method in HTTP_METHODS:
            old_op = old_item.get(method)
            new_op = new_item.get(method)
            if old_op is None and new_op is None:
                continue
            if old_op is None:
                changes.append(_change("operation_added", path, method, None,
                                       f"operation {method.upper()} {path} was added"))
                continue
            if new_op is None:
                changes.append(_change("operation_removed", path, method, None,
                                       f"operation {method.upper()} {path} was removed"))
                continue
            old_op = _mapping(old_op, f"base {path} {method}")
            new_op = _mapping(new_op, f"candidate {path} {method}")
            _diff_operation(old_root, new_root, old_item, new_item, old_op, new_op,
                            path, method, changes)

    ordered = tuple(sorted(changes, key=_sort_key))
    return OpenApiDiffReport(
        changes=ordered,
        has_breaking_changes=any(change.breaking for change in ordered),
    )
