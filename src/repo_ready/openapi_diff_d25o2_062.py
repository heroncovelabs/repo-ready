"""Compare two OpenAPI 3.x spec subsets and classify breaking changes.

Pure standard library.  :func:`compare_openapi` takes a ``base`` and a
``candidate`` document (mappings, or JSON text) and returns a
:class:`DiffReport` with deterministically sorted :class:`ChangeRecord`
entries and a ``has_breaking_changes`` gate verdict.

Compared surface:

* ``paths`` -- removed path keys are breaking.
* HTTP methods under each kept path -- removed methods are breaking.
* Parameters of each operation (path-level parameters overridden by
  operation-level ones, keyed by ``(in, name)``) -- a newly added required
  parameter, or an optional one that became required, is breaking.
* Request body schema (``requestBody.content.<media>.schema``) -- a newly
  required property, or a property that became required, is breaking;
  additive optional properties are not.  Nested object schemas are compared
  recursively under ``properties`` and ``items``.
* Enums -- a narrowed enum (values removed) is breaking.
* Responses -- removed status codes are breaking; removed response schema
  properties are breaking.

Local ``$ref`` pointers (``#/...``) are resolved.  Malformed input raises
``TypeError`` or ``ValueError`` with a message naming the location.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass, field

__all__ = [
    "BREAKING",
    "NON_BREAKING",
    "ChangeRecord",
    "DiffReport",
    "compare_openapi",
]

BREAKING = "breaking"
NON_BREAKING = "non_breaking"

HTTP_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")
_METHOD_ORDER = {method: index for index, method in enumerate(HTTP_METHODS)}
_MAX_REF_DEPTH = 50


@dataclass(frozen=True)
class ChangeRecord:
    """One difference between the base and candidate documents.

    ``severity`` is :data:`BREAKING` or :data:`NON_BREAKING`.  ``method`` is
    the lower-case HTTP method or ``None`` for path-level changes.
    ``location`` is the dotted schema location (``""`` when not schema-level)
    and ``detail`` is a short machine-readable qualifier such as a parameter
    name, property name, status code or enum value.
    """

    severity: str
    kind: str
    path: str
    method: str | None
    location: str
    detail: str
    message: str

    def sort_key(self) -> tuple:
        return (
            self.path,
            -1 if self.method is None else _METHOD_ORDER[self.method],
            self.kind,
            self.location,
            self.detail,
            self.severity,
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "severity": self.severity,
            "kind": self.kind,
            "path": self.path,
            "method": self.method,
            "location": self.location,
            "detail": self.detail,
            "message": self.message,
        }


@dataclass(frozen=True)
class DiffReport:
    """Sorted change records plus the gate verdict."""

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
            "changes": [c.to_dict() for c in self.changes],
        }


# ---------------------------------------------------------------------------
# Loading and validation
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


def _as_mapping(value: object, label: str) -> Mapping:
    if not isinstance(value, Mapping):
        raise ValueError(f"{label} must be an object")
    return value


def _resolve(root: Mapping, node: object, label: str) -> object:
    """Follow local ``$ref`` pointers from ``node`` to the object they name."""
    depth = 0
    while isinstance(node, Mapping) and "$ref" in node:
        ref = node["$ref"]
        if not isinstance(ref, str) or not ref.startswith("#/"):
            raise ValueError(f"{label}: only local $ref pointers are supported, got {ref!r}")
        depth += 1
        if depth > _MAX_REF_DEPTH:
            raise ValueError(f"{label}: $ref chain too deep or circular at {ref!r}")
        target: object = root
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
    _as_mapping(paths, f"{label}: 'paths'")
    for path, item in paths.items():
        _as_mapping(item, f"{label}: path item {path!r}")
    return paths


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
        _as_mapping(parameter, f"{label}: parameter")
        name, location = parameter.get("name"), parameter.get("in")
        if not isinstance(name, str) or not isinstance(location, str):
            raise ValueError(f"{label}: parameter needs string 'name' and 'in'")
        result[(location, name)] = location == "path" or parameter.get("required") is True
    return result


def _effective_operations(
    root: Mapping, item: Mapping, label: str
) -> dict[str, dict[str, object]]:
    """Map each method of a path item to ``{"params": ..., "operation": ...}``."""
    shared = _parameters(root, item.get("parameters"), label)
    operations: dict[str, dict[str, object]] = {}
    for method in HTTP_METHODS:
        operation = item.get(method)
        if operation is None:
            continue
        operation = _as_mapping(operation, f"{label} {method}")
        own = _parameters(root, operation.get("parameters"), f"{label} {method}")
        operations[method] = {"params": {**shared, **own}, "operation": operation}
    return operations


# ---------------------------------------------------------------------------
# Schemas
# ---------------------------------------------------------------------------


def _join(location: str, name: str) -> str:
    return f"{location}.{name}" if location else name


def _schema_properties(root: Mapping, schema: Mapping, label: str) -> dict[str, Mapping]:
    props = schema.get("properties")
    if props is None:
        return {}
    _as_mapping(props, f"{label}: 'properties'")
    result: dict[str, Mapping] = {}
    for name, sub in props.items():
        resolved = _resolve(root, sub, f"{label}.{name}")
        result[name] = _as_mapping(resolved, f"{label}.{name}")
    return result


def _required_set(schema: Mapping, label: str) -> set[str]:
    required = schema.get("required")
    if required is None:
        return set()
    if not isinstance(required, list) or not all(isinstance(r, str) for r in required):
        raise ValueError(f"{label}: 'required' must be an array of strings")
    return set(required)


def _enum_values(schema: Mapping, label: str) -> list | None:
    values = schema.get("enum")
    if values is None:
        return None
    if not isinstance(values, list):
        raise ValueError(f"{label}: 'enum' must be an array")
    return values


def _enum_key(value: object) -> str:
    return json.dumps(value, sort_keys=True)


def _schema_items(root: Mapping, schema: Mapping, label: str) -> Mapping | None:
    items = schema.get("items")
    if items is None:
        return None
    return _as_mapping(_resolve(root, items, f"{label}.items"), f"{label}.items")


def _compare_schema(
    root_old: Mapping,
    root_new: Mapping,
    old: Mapping,
    new: Mapping,
    *,
    ctx: tuple[str, str | None, str],
    location: str,
    request: bool,
    out: list[ChangeRecord],
    label: str,
) -> None:
    """Compare two schemas, appending change records to ``out``.

    ``request`` selects the direction rules: for a request body a newly
    required property breaks clients; for a response a removed property
    breaks clients.  Enum narrowing is breaking in both directions.
    """
    path, method, _ = ctx
    old_props = _schema_properties(root_old, old, f"{label} before")
    new_props = _schema_properties(root_new, new, f"{label} after")
    old_req = _required_set(old, f"{label} before")
    new_req = _required_set(new, f"{label} after")

    for name in sorted(old_props):
        child_loc = _join(location, name)
        if name not in new_props:
            if not request:
                out.append(_record(BREAKING, "property_removed", path, method, child_loc, name,
                                   f"response property {child_loc} was removed"))
            continue
        _compare_child(root_old, root_new, old_props[name], new_props[name],
                       ctx=ctx, location=child_loc, request=request, out=out, label=f"{label}.{name}")

    for name in sorted(new_props):
        if name in old_props:
            continue
        child_loc = _join(location, name)
        if request and name in new_req:
            out.append(_record(BREAKING, "property_required_added", path, method, child_loc, name,
                               f"request property {child_loc} is now required"))
        else:
            out.append(_record(NON_BREAKING, "property_added", path, method, child_loc, name,
                               f"property {child_loc} was added"))

    for name in sorted(new_req - old_req):
        if name in old_props and request:
            child_loc = _join(location, name)
            out.append(_record(BREAKING, "property_required_added", path, method, child_loc, name,
                               f"request property {child_loc} became required"))


def _compare_child(
    root_old: Mapping,
    root_new: Mapping,
    old: Mapping,
    new: Mapping,
    *,
    ctx: tuple[str, str | None, str],
    location: str,
    request: bool,
    out: list[ChangeRecord],
    label: str,
) -> None:
    path, method, _ = ctx
    old_enum = _enum_values(old, f"{label} before")
    new_enum = _enum_values(new, f"{label} after")
    if old_enum is not None and new_enum is not None:
        new_keys = {_enum_key(v) for v in new_enum}
        for value in old_enum:
            if _enum_key(value) not in new_keys:
                out.append(_record(BREAKING, "enum_narrowed", path, method, location,
                                   _enum_key(value),
                                   f"enum value {_enum_key(value)} removed at {location}"))
    old_items = _schema_items(root_old, old, label)
    new_items = _schema_items(root_new, new, label)
    if old_items is not None and new_items is not None:
        _compare_child(root_old, root_new, old_items, new_items, ctx=ctx,
                       location=f"{location}[]", request=request, out=out, label=f"{label}[]")
    # Object properties are compared recursively; only object-shaped schemas
    # contribute property records.
    _compare_schema(root_old, root_new, old, new, ctx=ctx, location=location,
                    request=request, out=out, label=label)


def _record(severity: str, kind: str, path: str, method: str | None, location: str,
            detail: str, message: str) -> ChangeRecord:
    return ChangeRecord(severity, kind, path, method, location, detail, message)


# ---------------------------------------------------------------------------
# Operations: parameters, request bodies, responses
# ---------------------------------------------------------------------------


def _compare_parameters(
    path: str, method: str, old: dict, new: dict, out: list[ChangeRecord]
) -> None:
    for (location, name) in sorted(new):
        required = new[(location, name)]
        detail = f"{location}:{name}"
        if (location, name) not in old:
            if required:
                out.append(_record(BREAKING, "parameter_required_added", path, method, "",
                                   detail,
                                   f"operation {method.upper()} {path} requires new {location} parameter {name!r}"))
            else:
                out.append(_record(NON_BREAKING, "parameter_added", path, method, "", detail,
                                   f"operation {method.upper()} {path} adds optional {location} parameter {name!r}"))
        elif required and not old[(location, name)]:
            out.append(_record(BREAKING, "parameter_required_added", path, method, "", detail,
                               f"operation {method.upper()} {path} now requires {location} parameter {name!r}"))


def _request_schemas(root: Mapping, operation: Mapping, label: str) -> dict[str, Mapping] | None:
    body = operation.get("requestBody")
    if body is None:
        return None
    body = _as_mapping(_resolve(root, body, f"{label} requestBody"), f"{label} requestBody")
    content = body.get("content")
    if content is None:
        return {}
    _as_mapping(content, f"{label} requestBody.content")
    result: dict[str, Mapping] = {}
    for media, entry in content.items():
        entry = _as_mapping(entry, f"{label} requestBody.content[{media!r}]")
        if "schema" in entry:
            result[media] = _as_mapping(
                _resolve(root, entry["schema"], f"{label} request schema"),
                f"{label} request schema",
            )
    return result


def _response_schemas(root: Mapping, response: Mapping, label: str) -> dict[str, Mapping]:
    content = response.get("content")
    if content is None:
        return {}
    _as_mapping(content, f"{label} content")
    result: dict[str, Mapping] = {}
    for media, entry in content.items():
        entry = _as_mapping(entry, f"{label} content[{media!r}]")
        if "schema" in entry:
            result[media] = _as_mapping(
                _resolve(root, entry["schema"], f"{label} response schema"),
                f"{label} response schema",
            )
    return result


def _compare_request_body(
    root_old: Mapping, root_new: Mapping, path: str, method: str,
    old_op: Mapping, new_op: Mapping, out: list[ChangeRecord],
) -> None:
    label = f"{method.upper()} {path}"
    old_body = old_op.get("requestBody")
    new_body = new_op.get("requestBody")
    if new_body is not None and old_body is None:
        new_resolved = _as_mapping(_resolve(root_new, new_body, label), label)
        if new_resolved.get("required") is True:
            out.append(_record(BREAKING, "request_body_required_added", path, method, "", "requestBody",
                               f"operation {label} now requires a request body"))
        else:
            out.append(_record(NON_BREAKING, "request_body_added", path, method, "", "requestBody",
                               f"operation {label} adds an optional request body"))
        return
    old_schemas = _request_schemas(root_old, old_op, label)
    new_schemas = _request_schemas(root_new, new_op, label)
    if old_schemas is None or new_schemas is None:
        return
    for media in sorted(set(old_schemas) & set(new_schemas)):
        _compare_child(root_old, root_new, old_schemas[media], new_schemas[media],
                       ctx=(path, method, media), location="", request=True, out=out,
                       label=f"{label} {media}")


def _compare_responses(
    root_old: Mapping, root_new: Mapping, path: str, method: str,
    old_op: Mapping, new_op: Mapping, out: list[ChangeRecord],
) -> None:
    label = f"{method.upper()} {path}"
    old_responses = _as_mapping(old_op.get("responses", {}), f"{label} responses")
    new_responses = _as_mapping(new_op.get("responses", {}), f"{label} responses")
    for code in sorted(old_responses):
        if code not in new_responses:
            out.append(_record(BREAKING, "response_removed", path, method, "", str(code),
                               f"operation {label} removed response {code}"))
            continue
        old_resp = _as_mapping(_resolve(root_old, old_responses[code], label), label)
        new_resp = _as_mapping(_resolve(root_new, new_responses[code], label), label)
        old_schemas = _response_schemas(root_old, old_resp, f"{label} {code}")
        new_schemas = _response_schemas(root_new, new_resp, f"{label} {code}")
        for media in sorted(set(old_schemas) & set(new_schemas)):
            _compare_child(root_old, root_new, old_schemas[media], new_schemas[media],
                           ctx=(path, method, f"{code} {media}"), location="", request=False,
                           out=out, label=f"{label} {code} {media}")
    for code in sorted(set(new_responses) - set(old_responses)):
        out.append(_record(NON_BREAKING, "response_added", path, method, "", str(code),
                           f"operation {label} adds response {code}"))


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------


def compare_openapi(base: object, candidate: object) -> DiffReport:
    """Compare ``base`` with ``candidate`` and classify every difference.

    Args:
        base: The previous OpenAPI document (mapping or JSON text).
        candidate: The new OpenAPI document (mapping or JSON text).

    Returns:
        A :class:`DiffReport` whose ``changes`` are sorted deterministically
        and whose ``has_breaking_changes`` is true when any change is breaking.

    Raises:
        TypeError: When a document is not a JSON object.
        ValueError: When a document is invalid JSON or structurally malformed,
            or a ``$ref`` is non-local, unresolved or circular.
    """
    old_doc = _load(base, "base")
    new_doc = _load(candidate, "candidate")
    old_paths = _paths(old_doc, "base")
    new_paths = _paths(new_doc, "candidate")
    changes: list[ChangeRecord] = []

    for path in sorted(old_paths):
        if path not in new_paths:
            changes.append(_record(BREAKING, "path_removed", path, None, "", path,
                                   f"path {path} was removed"))
            continue
        old_ops = _effective_operations(old_doc, old_paths[path], f"base {path}")
        new_ops = _effective_operations(new_doc, new_paths[path], f"candidate {path}")
        for method in sorted(old_ops, key=_METHOD_ORDER.__getitem__):
            if method not in new_ops:
                changes.append(_record(BREAKING, "operation_removed", path, method, "", method,
                                       f"operation {method.upper()} {path} was removed"))
                continue
            _compare_parameters(path, method, old_ops[method]["params"],
                                new_ops[method]["params"], changes)
            old_op = old_ops[method]["operation"]
            new_op = new_ops[method]["operation"]
            _compare_request_body(old_doc, new_doc, path, method, old_op, new_op, changes)
            _compare_responses(old_doc, new_doc, path, method, old_op, new_op, changes)
        for method in sorted(set(new_ops) - set(old_ops), key=_METHOD_ORDER.__getitem__):
            changes.append(_record(NON_BREAKING, "operation_added", path, method, "", method,
                                   f"operation {method.upper()} {path} was added"))

    for path in sorted(set(new_paths) - set(old_paths)):
        changes.append(_record(NON_BREAKING, "path_added", path, None, "", path,
                               f"path {path} was added"))

    return DiffReport(changes=tuple(sorted(changes, key=ChangeRecord.sort_key)))
