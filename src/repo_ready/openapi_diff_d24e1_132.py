"""Compare two OpenAPI 3.x spec subsets and classify breaking changes.

Pure standard library.  :func:`compare_openapi` takes a base and a candidate
document (mappings, or JSON text) and returns a :class:`DiffResult` holding
sorted :class:`ChangeRecord` entries and the boolean ``has_breaking_changes``
gate verdict.

Compared surfaces:

``paths``
    Removed paths and removed HTTP methods are breaking.
``parameters``
    A parameter (matched by ``(in, name)``) that becomes required, or a new
    required parameter, is breaking.  Path parameters are always required.
    Newly added optional parameters are non-breaking.
``request schema``
    For each operation's ``requestBody`` JSON schema: a new required field is
    breaking, a removed field is breaking, a narrowed ``enum`` is breaking,
    and additive optional fields are non-breaking.  Nested object schemas
    (``properties``) and array ``items`` are compared recursively.
``responses``
    Removed status codes are breaking.  Removed response-schema properties are
    breaking (consumers may rely on them).  Added status codes and added
    response properties are non-breaking.

Local ``$ref`` pointers (``#/...``) are resolved against the document in which
they appear.  Anything else raises ``ValueError``.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass, field

__all__ = [
    "ChangeRecord",
    "DiffResult",
    "HTTP_METHODS",
    "compare_openapi",
]

#: HTTP methods recognised as operations on a path item.
HTTP_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")
_METHOD_ORDER = {method: index for index, method in enumerate(HTTP_METHODS)}

_SEVERITY_ORDER = {"breaking": 0, "non-breaking": 1}


@dataclass(frozen=True)
class ChangeRecord:
    """One detected change.

    ``severity`` is ``"breaking"`` or ``"non-breaking"``.  ``method`` is the
    lower-case HTTP method or ``None`` for path-level changes.  ``location`` is
    the JSON-pointer-like dotted location of a schema change, or ``None``.
    """

    severity: str
    kind: str
    path: str
    method: str | None
    location: str | None
    message: str

    def to_dict(self) -> dict[str, object]:
        return {
            "severity": self.severity,
            "kind": self.kind,
            "path": self.path,
            "method": self.method,
            "location": self.location,
            "message": self.message,
        }


@dataclass(frozen=True)
class DiffResult:
    """Sorted change records plus the gate verdict."""

    changes: tuple[ChangeRecord, ...] = field(default_factory=tuple)

    @property
    def breaking(self) -> tuple[ChangeRecord, ...]:
        return tuple(c for c in self.changes if c.severity == "breaking")

    @property
    def non_breaking(self) -> tuple[ChangeRecord, ...]:
        return tuple(c for c in self.changes if c.severity == "non-breaking")

    @property
    def has_breaking_changes(self) -> bool:
        return any(c.severity == "breaking" for c in self.changes)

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


def _object(value: object, label: str) -> Mapping:
    if not isinstance(value, Mapping):
        raise ValueError(f"{label} must be an object")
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


# ---------------------------------------------------------------------------
# Parameters
# ---------------------------------------------------------------------------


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
        required = location == "path" or parameter.get("required") is True
        result[(location, name)] = required
    return result


def _effective_parameters(
    document: Mapping, item: Mapping, operation: Mapping, label: str
) -> dict[tuple[str, str], bool]:
    """Path-level parameters overridden by the operation's own, by (in, name)."""
    shared = _parameters(document, item.get("parameters"), label)
    own = _parameters(document, operation.get("parameters"), label)
    return {**shared, **own}


# ---------------------------------------------------------------------------
# Schemas
# ---------------------------------------------------------------------------

_BREAKING = "breaking"
_NON_BREAKING = "non-breaking"


@dataclass
class _Context:
    """Both documents plus the list of changes being collected."""

    before: Mapping
    after: Mapping
    path: str
    method: str | None
    changes: list[ChangeRecord]

    def add(self, severity: str, kind: str, location: str | None, message: str) -> None:
        self.changes.append(
            ChangeRecord(severity, kind, self.path, self.method, location, message)
        )


def _schema_node(document: Mapping, node: object, label: str) -> Mapping | None:
    """Resolve a schema node; ``None`` when it is absent or not an object."""
    resolved = _resolve(document, node, label)
    if isinstance(resolved, Mapping):
        return resolved
    return None


def _properties(schema: Mapping, label: str) -> Mapping:
    properties = schema.get("properties")
    if properties is None:
        return {}
    if not isinstance(properties, Mapping):
        raise ValueError(f"{label}: 'properties' must be an object")
    return properties


def _required_names(schema: Mapping, label: str) -> set[str]:
    required = schema.get("required")
    if required is None:
        return set()
    if not isinstance(required, list) or not all(isinstance(n, str) for n in required):
        raise ValueError(f"{label}: 'required' must be an array of strings")
    return set(required)


def _schema_changes(
    ctx: _Context, before: object, after: object, location: str, request: bool
) -> None:
    """Compare two schema nodes, recursing into object properties and items.

    For a request body, new required fields and existing fields that become
    required are breaking, and so is a narrowed ``enum``.  For a response,
    removed properties and narrowed ``enum`` values are breaking.  Additive
    optional fields are non-breaking in both directions.
    """
    old = _schema_node(ctx.before, before, f"before {ctx.path}")
    new = _schema_node(ctx.after, after, f"after {ctx.path}")
    if old is None or new is None:
        return

    old_enum, new_enum = old.get("enum"), new.get("enum")
    if isinstance(old_enum, list) and isinstance(new_enum, list):
        removed = [value for value in old_enum if value not in new_enum]
        if removed:
            ctx.add(
                _BREAKING, "enum_narrowed", location,
                f"{location} enum narrowed, removed values {removed!r}",
            )

    old_props = _properties(old, f"before {ctx.path}")
    new_props = _properties(new, f"after {ctx.path}")
    old_required = _required_names(old, f"before {ctx.path}")
    new_required = _required_names(new, f"after {ctx.path}")

    for name in sorted(old_props):
        child = f"{location}.{name}"
        if name not in new_props:
            if not request:
                ctx.add(
                    _BREAKING, "response_property_removed", child,
                    f"{child} was removed from the response",
                )
            continue
        _schema_changes(ctx, old_props[name], new_props[name], child, request)

    if request:
        for name in sorted(new_required - old_required):
            child = f"{location}.{name}"
            ctx.add(
                _BREAKING, "request_field_required", child,
                f"{child} is now required",
            )

    for name in sorted(set(new_props) - set(old_props)):
        if request and name in new_required:
            continue  # already reported as request_field_required
        child = f"{location}.{name}"
        ctx.add(_NON_BREAKING, "field_added", child, f"{child} was added")

    old_items, new_items = old.get("items"), new.get("items")
    if old_items is not None and new_items is not None:
        _schema_changes(ctx, old_items, new_items, f"{location}[]", request)


# ---------------------------------------------------------------------------
# Operations
# ---------------------------------------------------------------------------


def _json_schema(document: Mapping, container: object, label: str) -> object:
    """Return the ``application/json`` schema of a body/response, or ``None``."""
    node = _resolve(document, container, label)
    if not isinstance(node, Mapping):
        return None
    content = node.get("content")
    if content is None:
        return None
    if not isinstance(content, Mapping):
        raise ValueError(f"{label}: 'content' must be an object")
    media = content.get("application/json")
    if not isinstance(media, Mapping):
        return None
    return media.get("schema")


def _request_body_changes(ctx: _Context, old_op: Mapping, new_op: Mapping) -> None:
    label = f"{ctx.path} {ctx.method}"
    old_body = _resolve(ctx.before, old_op.get("requestBody"), f"before {label}")
    new_body = _resolve(ctx.after, new_op.get("requestBody"), f"after {label}")
    if isinstance(new_body, Mapping) and new_body.get("required") is True:
        if not (isinstance(old_body, Mapping) and old_body.get("required") is True):
            ctx.add(
                _BREAKING, "request_body_required", None,
                "request body is now required",
            )
    if not isinstance(old_body, Mapping) or not isinstance(new_body, Mapping):
        return
    _schema_changes(
        ctx,
        _json_schema(ctx.before, old_body, f"before {label}"),
        _json_schema(ctx.after, new_body, f"after {label}"),
        "body",
        request=True,
    )


def _response_changes(ctx: _Context, old_op: Mapping, new_op: Mapping) -> None:
    label = f"{ctx.path} {ctx.method}"
    old_responses = _object(old_op.get("responses", {}), f"before {label} responses")
    new_responses = _object(new_op.get("responses", {}), f"after {label} responses")
    for status in sorted(old_responses, key=str):
        if status not in new_responses:
            ctx.add(
                _BREAKING, "status_removed", f"status {status}",
                f"response status {status} was removed",
            )
            continue
        _schema_changes(
            ctx,
            _json_schema(ctx.before, old_responses[status], f"before {label}"),
            _json_schema(ctx.after, new_responses[status], f"after {label}"),
            f"response {status}",
            request=False,
        )
    for status in sorted(set(new_responses) - set(old_responses), key=str):
        ctx.add(
            _NON_BREAKING, "status_added", f"status {status}",
            f"response status {status} was added",
        )


def _operation_changes(ctx: _Context, old_op: Mapping, new_op: Mapping,
                       old_item: Mapping, new_item: Mapping) -> None:
    label = f"{ctx.path} {ctx.method}"
    old_params = _effective_parameters(ctx.before, old_item, old_op, f"before {label}")
    new_params = _effective_parameters(ctx.after, new_item, new_op, f"after {label}")
    for key in sorted(new_params):
        location, name = key
        if new_params[key] and not old_params.get(key, False):
            ctx.add(
                _BREAKING, "parameter_required", f"{location}:{name}",
                f"operation {ctx.method.upper()} {ctx.path} now requires "
                f"{location} parameter {name!r}",
            )
    _request_body_changes(ctx, old_op, new_op)
    _response_changes(ctx, old_op, new_op)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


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


def _sort_key(change: ChangeRecord) -> tuple:
    return (
        change.path,
        -1 if change.method is None else _METHOD_ORDER[change.method],
        _SEVERITY_ORDER[change.severity],
        change.kind,
        change.location or "",
        change.message,
    )


def compare_openapi(base: object, candidate: object) -> DiffResult:
    """Compare ``base`` with ``candidate`` and classify every change.

    Args:
        base: The previous document, as a mapping or JSON text.
        candidate: The new document, as a mapping or JSON text.

    Returns:
        A :class:`DiffResult` whose changes are sorted by path, method,
        severity, kind and location.  ``has_breaking_changes`` is true when
        any change is breaking.

    Raises:
        TypeError: When a document is not a JSON object.
        ValueError: When a document is not valid JSON, or its ``paths``, path
            item, operation, parameter, schema or response is malformed, or a
            ``$ref`` is not local or cannot be resolved.
    """
    old_document = _load(base, "base")
    new_document = _load(candidate, "candidate")
    old_paths = _paths(old_document, "base")
    new_paths = _paths(new_document, "candidate")
    changes: list[ChangeRecord] = []

    for path, old_item in old_paths.items():
        if path not in new_paths:
            changes.append(
                ChangeRecord(_BREAKING, "path_removed", path, None, None,
                             f"path {path} was removed")
            )
            continue
        new_item = new_paths[path]
        for method in HTTP_METHODS:
            old_op = old_item.get(method)
            if old_op is None:
                continue
            _object(old_op, f"base {path} {method}")
            ctx = _Context(old_document, new_document, path, method, changes)
            new_op = new_item.get(method)
            if new_op is None:
                ctx.add(_BREAKING, "operation_removed", None,
                        f"operation {method.upper()} {path} was removed")
                continue
            _object(new_op, f"candidate {path} {method}")
            _operation_changes(ctx, old_op, new_op, old_item, new_item)

    for path in sorted(set(new_paths) - set(old_paths)):
        changes.append(
            ChangeRecord(_NON_BREAKING, "path_added", path, None, None,
                         f"path {path} was added")
        )

    return DiffResult(changes=tuple(sorted(changes, key=_sort_key)))
