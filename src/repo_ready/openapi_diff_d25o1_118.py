"""OpenAPI 3.x subset comparator: breaking vs non-breaking changes.

:func:`compare_openapi` walks two OpenAPI dicts (or JSON text) and reports:

* removed paths and removed HTTP methods (breaking);
* newly required parameters, including optional ones that became required
  (breaking);
* request body schema fields that became required, or that were removed
  (breaking); additive optional request fields are non-breaking;
* response status codes that were removed (breaking);
* response schema properties that were removed (breaking);
* enum values that were removed from a schema (narrowed enum, breaking);
* added paths, methods, parameters, status codes and optional fields are
  reported as non-breaking.

Schemas are compared recursively through ``properties`` and ``items``, so a
nested schema diff is reported with a dotted field path such as
``address.zip``.  Local ``$ref`` pointers (``#/...``) are resolved.

Pure standard library.  Results are sorted deterministically.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import asdict, dataclass

__all__ = ["BREAKING", "NON_BREAKING", "SpecChange", "CompareResult", "compare_openapi"]

BREAKING = "breaking"
NON_BREAKING = "non_breaking"

_HTTP_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")
_METHOD_ORDER = {m: i for i, m in enumerate(_HTTP_METHODS)}
_MAX_DEPTH = 50


@dataclass(frozen=True)
class SpecChange:
    """One change between two OpenAPI documents.

    ``severity`` is :data:`BREAKING` or :data:`NON_BREAKING`.
    ``method`` is lower-case, or ``None`` for path-level changes.
    ``subject`` names the parameter, status code, or dotted schema field
    the change concerns, or is ``None``.
    """

    severity: str
    kind: str
    path: str
    method: str | None
    subject: str | None
    message: str

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class CompareResult:
    """Sorted change records plus the gate verdict."""

    changes: tuple[SpecChange, ...]

    @property
    def breaking(self) -> tuple[SpecChange, ...]:
        return tuple(c for c in self.changes if c.severity == BREAKING)

    @property
    def has_breaking_changes(self) -> bool:
        return any(c.severity == BREAKING for c in self.changes)


def _load(document: object, label: str) -> Mapping:
    if isinstance(document, (str, bytes, bytearray)):
        try:
            document = json.loads(document)
        except ValueError as error:
            raise ValueError(f"{label} is not valid JSON: {error}") from None
    if not isinstance(document, Mapping):
        raise TypeError(f"{label} must be a JSON object, got {type(document).__name__}")
    return document


def _mapping_field(node: Mapping, key: str, label: str) -> Mapping:
    value = node.get(key)
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise ValueError(f"{label}: '{key}' must be an object")
    return value


def _resolve(document: Mapping, node: object, label: str) -> object:
    """Follow local ``$ref`` pointers from ``node``."""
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


def _parameters(document: Mapping, declared: object, label: str) -> dict[tuple[str, str], bool]:
    """Map each parameter's ``(location, name)`` to whether it is required."""
    if declared is None:
        return {}
    if not isinstance(declared, list):
        raise ValueError(f"{label}: 'parameters' must be an array")
    result: dict[tuple[str, str], bool] = {}
    for entry in declared:
        parameter = _resolve(document, entry, label)
        if not isinstance(parameter, Mapping):
            raise ValueError(f"{label}: parameter must be an object")
        name, location = parameter.get("name"), parameter.get("in")
        if not isinstance(name, str) or not isinstance(location, str):
            raise ValueError(f"{label}: parameter needs string 'name' and 'in'")
        # Path parameters are always required, per the OpenAPI specification.
        result[(location, name)] = location == "path" or parameter.get("required") is True
    return result


def _operations(document: Mapping, item: Mapping, label: str) -> dict[str, Mapping]:
    """Map each method of a path item to its operation object (raw)."""
    operations: dict[str, Mapping] = {}
    for method in _HTTP_METHODS:
        operation = item.get(method)
        if operation is None:
            continue
        if not isinstance(operation, Mapping):
            raise ValueError(f"{label}: operation {method} must be an object")
        operations[method] = operation
    return operations


def _effective_parameters(
    document: Mapping, item: Mapping, operation: Mapping, label: str
) -> dict[tuple[str, str], bool]:
    shared = _parameters(document, item.get("parameters"), label)
    own = _parameters(document, operation.get("parameters"), label)
    return {**shared, **own}


def _schema(document: Mapping, node: object, label: str) -> Mapping | None:
    resolved = _resolve(document, node, label)
    if resolved is None:
        return None
    if not isinstance(resolved, Mapping):
        raise ValueError(f"{label}: schema must be an object")
    return resolved


def _request_schema(document: Mapping, operation: Mapping, label: str) -> Mapping | None:
    body = _resolve(document, operation.get("requestBody"), label)
    if not isinstance(body, Mapping):
        return None
    content = _mapping_field(body, "content", label)
    media = content.get("application/json")
    if not isinstance(media, Mapping):
        return None
    return _schema(document, media.get("schema"), label)


def _response_schema(document: Mapping, response: object, label: str) -> Mapping | None:
    resolved = _resolve(document, response, label)
    if not isinstance(resolved, Mapping):
        return None
    content = _mapping_field(resolved, "content", label)
    media = content.get("application/json")
    if not isinstance(media, Mapping):
        return None
    return _schema(document, media.get("schema"), label)


def _responses(document: Mapping, operation: Mapping, label: str) -> dict[str, object]:
    raw = _mapping_field(operation, "responses", label)
    return {str(code): value for code, value in raw.items()}


def _required_set(schema: Mapping, label: str) -> set[str]:
    required = schema.get("required", [])
    if required is None:
        return set()
    if not isinstance(required, list):
        raise ValueError(f"{label}: 'required' must be an array")
    return {name for name in required if isinstance(name, str)}


def _enum_values(schema: Mapping) -> list | None:
    values = schema.get("enum")
    if isinstance(values, list):
        return values
    return None


def _compare_schema(
    document_old: Mapping,
    document_new: Mapping,
    old_node: object,
    new_node: object,
    context: tuple[str, str, str],
    field_prefix: str,
    label: str,
    depth: int,
    out: list[SpecChange],
    is_request: bool,
) -> None:
    """Recursively compare two schemas, appending changes to ``out``.

    ``context`` is ``(path, method, kind-of-body)`` used to fill change records.
    ``is_request`` decides whether a newly required field is breaking (it is
    for request bodies; for responses a newly required field is non-breaking
    since clients still receive it).
    """
    if depth > _MAX_DEPTH:
        raise ValueError(f"{label}: schema nesting exceeds {_MAX_DEPTH} levels")
    old_schema = _schema(document_old, old_node, label)
    new_schema = _schema(document_new, new_node, label)
    if old_schema is None or new_schema is None:
        return
    path, method, body = context

    old_props = _mapping_field(old_schema, "properties", label)
    new_props = _mapping_field(new_schema, "properties", label)
    old_required = _required_set(old_schema, label)
    new_required = _required_set(new_schema, label)

    for name in sorted(old_props):
        dotted = f"{field_prefix}{name}"
        if name not in new_props:
            # Removing a field breaks readers of a response and writers of a request
            # alike only in the response direction; a removed request field is ignored
            # by the server, so it is breaking only for responses.
            if not is_request:
                out.append(SpecChange(
                    BREAKING, "response_property_removed", path, method, dotted,
                    f"{body} property {dotted} was removed",
                ))
            continue
        _compare_schema(
            document_old, document_new, old_props[name], new_props[name],
            context, f"{dotted}.", label, depth + 1, out, is_request,
        )

    for name in sorted(new_props):
        dotted = f"{field_prefix}{name}"
        if name in old_props:
            continue
        if name in new_required and is_request:
            out.append(SpecChange(
                BREAKING, "request_field_required", path, method, dotted,
                f"{body} new field {dotted} is required",
            ))
        else:
            out.append(SpecChange(
                NON_BREAKING, "optional_field_added", path, method, dotted,
                f"{body} optional field {dotted} was added",
            ))

    # Existing fields that become required (new_required minus old_required).
    became_required = (new_required - old_required) & set(old_props)
    for name in sorted(became_required):
        if is_request:
            dotted = f"{field_prefix}{name}"
            out.append(SpecChange(
                BREAKING, "request_field_required", path, method, dotted,
                f"{body} field {dotted} became required",
            ))

    old_enum = _enum_values(old_schema)
    new_enum = _enum_values(new_schema)
    if old_enum is not None and new_enum is not None:
        removed = [v for v in old_enum if v not in new_enum]
        if removed:
            subject = field_prefix.rstrip(".") or None
            out.append(SpecChange(
                BREAKING, "enum_narrowed", path, method, subject,
                f"{body} enum {subject or ''} lost values {json.dumps(removed, sort_keys=True)}",
            ))

    old_items = old_schema.get("items")
    new_items = new_schema.get("items")
    if isinstance(old_items, Mapping) and isinstance(new_items, Mapping):
        _compare_schema(
            document_old, document_new, old_items, new_items,
            context, field_prefix, label, depth + 1, out, is_request,
        )


def _paths(document: Mapping, label: str) -> Mapping:
    paths = _mapping_field(document, "paths", label)
    for path, item in paths.items():
        if not isinstance(item, Mapping):
            raise ValueError(f"{label}: path item {path!r} must be an object")
    return paths


def _sort_key(change: SpecChange) -> tuple:
    return (
        change.path,
        -1 if change.method is None else _METHOD_ORDER[change.method],
        change.kind,
        change.subject or "",
        change.severity,
    )


def compare_openapi(before: object, after: object) -> CompareResult:
    """Compare two OpenAPI documents and classify every change.

    Args:
        before: The previous document, as a mapping or JSON text.
        after: The new document, as a mapping or JSON text.

    Returns:
        A :class:`CompareResult` whose ``changes`` are sorted by path, method,
        kind, subject and severity, and whose ``has_breaking_changes`` is true
        when any change is breaking.

    Raises:
        TypeError: When a document is not a JSON object.
        ValueError: When a document is not valid JSON or is malformed, or a
            ``$ref`` is not local or cannot be resolved.
    """
    old_doc = _load(before, "before")
    new_doc = _load(after, "after")
    old_paths = _paths(old_doc, "before")
    new_paths = _paths(new_doc, "after")
    changes: list[SpecChange] = []

    for path in sorted(old_paths):
        if path not in new_paths:
            changes.append(SpecChange(
                BREAKING, "path_removed", path, None, None, f"path {path} was removed",
            ))
    for path in sorted(new_paths):
        if path not in old_paths:
            changes.append(SpecChange(
                NON_BREAKING, "path_added", path, None, None, f"path {path} was added",
            ))

    for path in sorted(set(old_paths) & set(new_paths)):
        old_item, new_item = old_paths[path], new_paths[path]
        old_ops = _operations(old_doc, old_item, f"before {path}")
        new_ops = _operations(new_doc, new_item, f"after {path}")

        for method in sorted(old_ops, key=_METHOD_ORDER.__getitem__):
            route = f"{method.upper()} {path}"
            if method not in new_ops:
                changes.append(SpecChange(
                    BREAKING, "operation_removed", path, method, None,
                    f"operation {route} was removed",
                ))
        for method in sorted(new_ops, key=_METHOD_ORDER.__getitem__):
            if method not in old_ops:
                changes.append(SpecChange(
                    NON_BREAKING, "operation_added", path, method, None,
                    f"operation {method.upper()} {path} was added",
                ))

        for method in sorted(set(old_ops) & set(new_ops), key=_METHOD_ORDER.__getitem__):
            _compare_operation(
                old_doc, new_doc, old_item, new_item,
                old_ops[method], new_ops[method], path, method, changes,
            )

    return CompareResult(tuple(sorted(changes, key=_sort_key)))


def _compare_operation(
    old_doc: Mapping,
    new_doc: Mapping,
    old_item: Mapping,
    new_item: Mapping,
    old_op: Mapping,
    new_op: Mapping,
    path: str,
    method: str,
    out: list[SpecChange],
) -> None:
    label = f"{method.upper()} {path}"

    old_params = _effective_parameters(old_doc, old_item, old_op, f"before {label}")
    new_params = _effective_parameters(new_doc, new_item, new_op, f"after {label}")
    for key in sorted(new_params):
        location, name = key
        required = new_params[key]
        if key not in old_params:
            if required:
                out.append(SpecChange(
                    BREAKING, "parameter_required_added", path, method, name,
                    f"operation {label} now requires {location} parameter {name!r}",
                ))
            else:
                out.append(SpecChange(
                    NON_BREAKING, "parameter_added", path, method, name,
                    f"operation {label} adds optional {location} parameter {name!r}",
                ))
        elif required and not old_params[key]:
            out.append(SpecChange(
                BREAKING, "parameter_required_added", path, method, name,
                f"operation {label} now requires {location} parameter {name!r}",
            ))
    for key in sorted(old_params):
        if key not in new_params:
            location, name = key
            out.append(SpecChange(
                NON_BREAKING, "parameter_removed", path, method, name,
                f"operation {label} no longer declares {location} parameter {name!r}",
            ))

    old_body = _request_schema(old_doc, old_op, f"before {label}")
    new_body = _request_schema(new_doc, new_op, f"after {label}")
    if old_body is not None and new_body is not None:
        _compare_schema(
            old_doc, new_doc, old_body, new_body,
            (path, method, f"{label} request"), "", f"{label} request",
            0, out, is_request=True,
        )

    old_responses = _responses(old_op, old_op, f"before {label}")
    new_responses = _responses(new_op, new_op, f"after {label}")
    for code in sorted(old_responses):
        if code not in new_responses:
            out.append(SpecChange(
                BREAKING, "response_removed", path, method, code,
                f"operation {label} no longer returns status {code}",
            ))
    for code in sorted(new_responses):
        if code not in old_responses:
            out.append(SpecChange(
                NON_BREAKING, "response_added", path, method, code,
                f"operation {label} now returns status {code}",
            ))
    for code in sorted(set(old_responses) & set(new_responses)):
        old_schema = _response_schema(old_doc, old_responses[code], f"before {label} {code}")
        new_schema = _response_schema(new_doc, new_responses[code], f"after {label} {code}")
        if old_schema is not None and new_schema is not None:
            _compare_schema(
                old_doc, new_doc, old_schema, new_schema,
                (path, method, f"{label} response {code}"), "",
                f"{label} response {code}", 0, out, is_request=False,
            )
