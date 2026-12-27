"""Compare two OpenAPI 3.x spec subsets and classify breaking changes.

Pure standard library.  :func:`compare_openapi` takes a ``base`` and a
``candidate`` document (mappings, or JSON text) and returns a
:class:`CompareResult` holding deterministic, sorted :class:`ChangeRecord`
entries plus the boolean gate ``has_breaking_changes``.

Compared areas:

``paths``
    Removing a path is breaking.  Adding a path is non-breaking.
``methods``
    Removing an HTTP method from a kept path is breaking.
``parameters``
    A parameter (matched by ``(in, name)``) that becomes required, or a new
    required parameter, is breaking.  Removing a parameter is breaking only
    when it was required.  Adding an optional parameter is non-breaking.
``request_schema``
    For each operation's ``requestBody`` JSON schema (``application/json``):
    a field that becomes required, a removed field, a changed type, or a
    narrowed ``enum`` is breaking.  An added optional field is non-breaking.
    Nested ``properties`` and ``items`` are compared recursively.
``responses``
    Removing a response status code from an operation is breaking.
    Removing a property from a response schema is breaking; adding one is
    non-breaking.  Nested properties and ``items`` are compared recursively.

Only local ``$ref`` pointers (``#/...``) are resolved.  Malformed input
raises :class:`ValueError` or :class:`TypeError`.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field

__all__ = [
    "BREAKING",
    "NON_BREAKING",
    "ChangeRecord",
    "CompareResult",
    "compare_openapi",
]

BREAKING = "breaking"
NON_BREAKING = "non-breaking"

HTTP_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")
_METHOD_ORDER = {method: index for index, method in enumerate(HTTP_METHODS)}
_SEVERITY_ORDER = {BREAKING: 0, NON_BREAKING: 1}
_MEDIA_TYPE = "application/json"
_MAX_REF_DEPTH = 64


@dataclass(frozen=True)
class ChangeRecord:
    """One detected change.

    ``severity`` is :data:`BREAKING` or :data:`NON_BREAKING`.  ``path`` is the
    OpenAPI path template; ``method`` is the lower-case HTTP method or ``None``.
    ``location`` is the JSON-pointer-like position inside the operation
    (``""`` for path-level changes).  ``kind`` names the change category.
    """

    severity: str
    kind: str
    path: str
    method: str | None
    location: str
    message: str

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class CompareResult:
    """Sorted change records plus the breaking-change gate verdict."""

    changes: tuple[ChangeRecord, ...] = field(default_factory=tuple)

    @property
    def breaking(self) -> tuple[ChangeRecord, ...]:
        return tuple(c for c in self.changes if c.severity == BREAKING)

    @property
    def non_breaking(self) -> tuple[ChangeRecord, ...]:
        return tuple(c for c in self.changes if c.severity == NON_BREAKING)

    @property
    def has_breaking_changes(self) -> bool:
        return any(c.severity == BREAKING for c in self.changes)

    def to_dict(self) -> dict[str, object]:
        return {
            "has_breaking_changes": self.has_breaking_changes,
            "changes": [change.to_dict() for change in self.changes],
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


def _resolve(document: Mapping, node: object, label: str) -> object:
    """Follow local ``$ref`` pointers from ``node``; bounded to avoid cycles."""
    depth = 0
    while isinstance(node, Mapping) and "$ref" in node:
        ref = node["$ref"]
        if not isinstance(ref, str) or not ref.startswith("#/"):
            raise ValueError(f"{label}: only local $ref pointers are supported, got {ref!r}")
        depth += 1
        if depth > _MAX_REF_DEPTH:
            raise ValueError(f"{label}: $ref chain too deep or circular at {ref!r}")
        target: object = document
        for token in ref[2:].split("/"):
            token = token.replace("~1", "/").replace("~0", "~")
            if not isinstance(target, Mapping) or token not in target:
                raise ValueError(f"{label}: unresolved $ref {ref!r}")
            target = target[token]
        node = target
    return node


def _paths(document: Mapping, label: str) -> Mapping:
    paths = document.get("paths")
    if paths is None:
        return {}
    if not isinstance(paths, Mapping):
        raise ValueError(f"{label}: 'paths' must be an object")
    for path, item in paths.items():
        if not isinstance(item, Mapping):
            raise ValueError(f"{label}: path item {path!r} must be an object")
    return paths



def _record(
    severity: str,
    kind: str,
    path: str,
    method: str | None,
    location: str,
    message: str,
) -> ChangeRecord:
    return ChangeRecord(severity, kind, path, method, location, message)


def _parameters(
    document: Mapping, declared: object, label: str
) -> dict[tuple[str, str], dict]:
    """Map ``(in, name)`` to the resolved parameter object."""
    if declared is None:
        return {}
    if not isinstance(declared, list):
        raise ValueError(f"{label}: 'parameters' must be an array")
    result: dict[tuple[str, str], dict] = {}
    for entry in declared:
        parameter = _resolve(document, entry, label)
        if not isinstance(parameter, Mapping):
            raise ValueError(f"{label}: parameter must be an object, got {parameter!r}")
        name, location = parameter.get("name"), parameter.get("in")
        if not isinstance(name, str) or not isinstance(location, str):
            raise ValueError(f"{label}: parameter needs string 'name' and 'in'")
        result[(location, name)] = {
            "required": location == "path" or parameter.get("required") is True,
        }
    return result


def _effective_parameters(
    document: Mapping, item: Mapping, operation: Mapping, label: str
) -> dict[tuple[str, str], dict]:
    """Path-level parameters overridden by the operation's own."""
    shared = _parameters(document, item.get("parameters"), label)
    own = _parameters(document, operation.get("parameters"), f"{label} parameters")
    return {**shared, **own}


def _compare_parameters(
    path: str,
    method: str,
    old_params: Mapping,
    new_params: Mapping,
    out: list[ChangeRecord],
) -> None:
    for key in sorted(set(old_params) | set(new_params)):
        location, name = key
        where = f"parameters.{location}.{name}"
        old = old_params.get(key)
        new = new_params.get(key)
        if old is None:
            severity = BREAKING if new["required"] else NON_BREAKING
            kind = "parameter_added_required" if new["required"] else "parameter_added"
            out.append(_record(
                severity, kind, path, method, where,
                f"{method.upper()} {path}: parameter {location} {name!r} added"
                + (" as required" if new["required"] else " as optional"),
            ))
        elif new is None:
            severity = BREAKING if old["required"] else NON_BREAKING
            out.append(_record(
                severity, "parameter_removed", path, method, where,
                f"{method.upper()} {path}: parameter {location} {name!r} removed",
            ))
        elif new["required"] and not old["required"]:
            out.append(_record(
                BREAKING, "parameter_became_required", path, method, where,
                f"{method.upper()} {path}: parameter {location} {name!r} became required",
            ))
        elif old["required"] and not new["required"]:
            out.append(_record(
                NON_BREAKING, "parameter_became_optional", path, method, where,
                f"{method.upper()} {path}: parameter {location} {name!r} became optional",
            ))


def _json_schema(document: Mapping, container: object, label: str) -> object:
    """Return the resolved ``application/json`` schema of a body/response."""
    node = _resolve(document, container, label)
    if not isinstance(node, Mapping):
        return None
    content = node.get("content")
    if not isinstance(content, Mapping):
        return None
    media = content.get(_MEDIA_TYPE)
    if not isinstance(media, Mapping):
        return None
    schema = _resolve(document, media.get("schema"), f"{label} schema")
    return schema if isinstance(schema, Mapping) else None


def _compare_schema(
    old_doc: Mapping,
    new_doc: Mapping,
    old_schema: object,
    new_schema: object,
    direction: str,
    path: str,
    method: str,
    location: str,
    out: list[ChangeRecord],
    depth: int = 0,
) -> None:
    """Recursively diff two schemas.

    ``direction`` is ``"request"`` or ``"response"``.  For requests a field
    that becomes required breaks clients; for responses a removed property
    breaks clients.  Type changes and narrowed enums break in both directions.
    """
    if depth > _MAX_REF_DEPTH:
        raise ValueError(f"schema nesting too deep at {location}")
    old = _resolve(old_doc, old_schema, f"before {path} {method}")
    new = _resolve(new_doc, new_schema, f"after {path} {method}")
    if not isinstance(old, Mapping) or not isinstance(new, Mapping):
        return
    where = f"{method.upper()} {path}"

    old_type, new_type = old.get("type"), new.get("type")
    if old_type is not None and new_type is not None and old_type != new_type:
        out.append(_record(
            BREAKING, "type_changed", path, method, location,
            f"{where}: {location} type changed from {old_type!r} to {new_type!r}",
        ))

    old_enum, new_enum = old.get("enum"), new.get("enum")
    if isinstance(old_enum, list) and isinstance(new_enum, list):
        dropped = [value for value in old_enum if value not in new_enum]
        if dropped:
            out.append(_record(
                BREAKING, "enum_narrowed", path, method, location,
                f"{where}: {location} enum narrowed, dropped {dropped!r}",
            ))

    old_props = old.get("properties") if isinstance(old.get("properties"), Mapping) else {}
    new_props = new.get("properties") if isinstance(new.get("properties"), Mapping) else {}
    old_required = set(old.get("required") or []) if isinstance(old.get("required"), list) else set()
    new_required = set(new.get("required") or []) if isinstance(new.get("required"), list) else set()

    for name in sorted(set(old_props) | set(new_props)):
        child = f"{location}.{name}"
        if name not in new_props:
            if direction == "response":
                out.append(_record(
                    BREAKING, "response_property_removed", path, method, child,
                    f"{where}: response property {child} was removed",
                ))
            else:
                out.append(_record(
                    NON_BREAKING, "request_field_removed", path, method, child,
                    f"{where}: request field {child} was removed",
                ))
            continue
        if name not in old_props:
            if direction == "request" and name in new_required:
                out.append(_record(
                    BREAKING, "request_field_added_required", path, method, child,
                    f"{where}: new required request field {child} was added",
                ))
            else:
                out.append(_record(
                    NON_BREAKING, "field_added", path, method, child,
                    f"{where}: optional field {child} was added",
                ))
            continue
        if direction == "request" and name in new_required and name not in old_required:
            out.append(_record(
                BREAKING, "request_field_became_required", path, method, child,
                f"{where}: request field {child} became required",
            ))
        _compare_schema(
            old_doc, new_doc, old_props[name], new_props[name], direction,
            path, method, child, out, depth + 1,
        )

    old_items, new_items = old.get("items"), new.get("items")
    if old_items is not None and new_items is not None:
        _compare_schema(
            old_doc, new_doc, old_items, new_items, direction,
            path, method, f"{location}[]", out, depth + 1,
        )



def _operations(document: Mapping, item: Mapping, label: str) -> dict[str, Mapping]:
    result: dict[str, Mapping] = {}
    for method in HTTP_METHODS:
        operation = item.get(method)
        if operation is None:
            continue
        if not isinstance(operation, Mapping):
            raise ValueError(f"{label}: operation {method} must be an object")
        result[method] = operation
    return result


def _responses(document: Mapping, operation: Mapping, label: str) -> Mapping:
    responses = operation.get("responses")
    if responses is None:
        return {}
    if not isinstance(responses, Mapping):
        raise ValueError(f"{label}: 'responses' must be an object")
    return responses


def _compare_operation(
    old_doc: Mapping,
    new_doc: Mapping,
    path: str,
    method: str,
    old_item: Mapping,
    new_item: Mapping,
    old_op: Mapping,
    new_op: Mapping,
    out: list[ChangeRecord],
) -> None:
    where = f"{method.upper()} {path}"
    label = f"{path} {method}"

    old_params = _effective_parameters(old_doc, old_item, old_op, f"before {label}")
    new_params = _effective_parameters(new_doc, new_item, new_op, f"after {label}")
    _compare_parameters(path, method, old_params, new_params, out)

    old_body = _json_schema(old_doc, old_op.get("requestBody"), f"before {label} requestBody")
    new_body = _json_schema(new_doc, new_op.get("requestBody"), f"after {label} requestBody")
    if old_body is not None and new_body is not None:
        _compare_schema(
            old_doc, new_doc, old_body, new_body, "request",
            path, method, "requestBody", out,
        )

    old_responses = _responses(old_doc, old_op, f"before {label}")
    new_responses = _responses(new_doc, new_op, f"after {label}")
    for status in sorted(set(old_responses) | set(new_responses), key=str):
        location = f"responses.{status}"
        if status not in new_responses:
            out.append(_record(
                BREAKING, "response_removed", path, method, location,
                f"{where}: response {status} was removed",
            ))
            continue
        if status not in old_responses:
            out.append(_record(
                NON_BREAKING, "response_added", path, method, location,
                f"{where}: response {status} was added",
            ))
            continue
        old_schema = _json_schema(old_doc, old_responses[status], f"before {label} {status}")
        new_schema = _json_schema(new_doc, new_responses[status], f"after {label} {status}")
        if old_schema is not None and new_schema is not None:
            _compare_schema(
                old_doc, new_doc, old_schema, new_schema, "response",
                path, method, location, out,
            )


def _sort_key(change: ChangeRecord) -> tuple:
    return (
        change.path,
        -1 if change.method is None else _METHOD_ORDER[change.method],
        _SEVERITY_ORDER[change.severity],
        change.kind,
        change.location,
        change.message,
    )


def compare_openapi(base: object, candidate: object) -> CompareResult:
    """Compare ``base`` to ``candidate`` and classify every change.

    Args:
        base: The previous OpenAPI document, as a mapping or JSON text.
        candidate: The proposed OpenAPI document, as a mapping or JSON text.

    Returns:
        A :class:`CompareResult` whose ``changes`` are sorted by path, method,
        severity, kind, location and message.  ``has_breaking_changes`` is
        true when any change is breaking.

    Raises:
        TypeError: When a document is not a JSON object.
        ValueError: When a document is invalid JSON, or its paths, operations,
            parameters, schemas or ``$ref`` pointers are malformed.
    """
    old_doc = _load(base, "base")
    new_doc = _load(candidate, "candidate")
    old_paths = _paths(old_doc, "base")
    new_paths = _paths(new_doc, "candidate")
    changes: list[ChangeRecord] = []

    for path in sorted(old_paths):
        old_item = old_paths[path]
        if path not in new_paths:
            changes.append(_record(
                BREAKING, "path_removed", path, None, "",
                f"path {path} was removed",
            ))
            continue
        new_item = new_paths[path]
        old_ops = _operations(old_doc, old_item, f"base {path}")
        new_ops = _operations(new_doc, new_item, f"candidate {path}")
        for method in sorted(old_ops, key=_METHOD_ORDER.__getitem__):
            if method not in new_ops:
                changes.append(_record(
                    BREAKING, "operation_removed", path, method, "",
                    f"operation {method.upper()} {path} was removed",
                ))
                continue
            _compare_operation(
                old_doc, new_doc, path, method, old_item, new_item,
                old_ops[method], new_ops[method], changes,
            )
        for method in sorted(set(new_ops) - set(old_ops), key=_METHOD_ORDER.__getitem__):
            changes.append(_record(
                NON_BREAKING, "operation_added", path, method, "",
                f"operation {method.upper()} {path} was added",
            ))

    for path in sorted(set(new_paths) - set(old_paths)):
        changes.append(_record(
            NON_BREAKING, "path_added", path, None, "",
            f"path {path} was added",
        ))

    return CompareResult(changes=tuple(sorted(changes, key=_sort_key)))
