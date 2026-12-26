"""OpenAPI 3.x subset comparator: breaking vs non-breaking changes.

:func:`compare_openapi` takes a base and a candidate OpenAPI document (mappings
or JSON text) and returns a :class:`DiffReport` with:

* ``changes``: deterministic, sorted :class:`ChangeRecord` entries.
* ``has_breaking_changes``: ``True`` when any change is breaking.

Compared surfaces (subset):

* paths and HTTP methods (removed path / removed method is breaking; added is not),
* parameters (a newly required parameter is breaking; a new optional one is not;
  a removed parameter is reported as non-breaking),
* request body JSON schema fields (a newly required field is breaking; an added
  optional field is not; a removed field is breaking; narrowed enums are breaking),
* response status codes (removed code is breaking; added code is not),
* response schema properties (removed property is breaking; added is not).

Schema comparison recurses into ``properties`` and ``items``, so nested
schema changes are reported with a dotted field path such as
``address.zip``.  Local ``$ref`` pointers (``#/...``) are resolved.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import asdict, dataclass

__all__ = [
    "CHANGE_KINDS",
    "ChangeRecord",
    "DiffReport",
    "compare_openapi",
]

#: Change kinds, in the order used for sorting ties.
CHANGE_KINDS = (
    "endpoint_removed",
    "method_removed",
    "parameter_removed",
    "parameter_required",
    "parameter_added",
    "request_field_required",
    "request_field_removed",
    "request_field_added",
    "enum_narrowed",
    "response_removed",
    "response_property_removed",
    "response_property_added",
)
_KIND_ORDER = {kind: index for index, kind in enumerate(CHANGE_KINDS)}

HTTP_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")
_METHOD_ORDER = {method: index for index, method in enumerate(HTTP_METHODS)}

# Each record's ``breaking`` flag is set where the record is built: a new
# parameter is breaking only when required, and additive optional fields and
# properties are reported with ``breaking=False`` so reviewers can see them.


@dataclass(frozen=True)
class ChangeRecord:
    """One difference between the base and candidate documents.

    ``breaking`` is ``True`` for changes that break existing clients.
    ``location`` is the dotted field path (for schema changes) or the
    parameter's ``in`` value (for parameter changes), otherwise ``None``.
    ``subject`` is the parameter name, field path, status code or enum value
    the change refers to, otherwise ``None``.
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
class DiffReport:
    """Result of comparing two documents."""

    changes: tuple[ChangeRecord, ...]
    has_breaking_changes: bool

    def breaking(self) -> tuple[ChangeRecord, ...]:
        return tuple(change for change in self.changes if change.breaking)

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


def _schema(document: Mapping, node: object, label: str) -> Mapping:
    """Resolve a schema node; it must be an object (or absent, meaning empty)."""
    if node is None:
        return {}
    resolved = _resolve(document, node, label)
    if not isinstance(resolved, Mapping):
        raise ValueError(f"{label}: schema must be an object")
    return resolved


def _required_names(schema: Mapping, label: str) -> frozenset[str]:
    required = schema.get("required", [])
    if required is None:
        return frozenset()
    if not isinstance(required, list) or not all(isinstance(item, str) for item in required):
        raise ValueError(f"{label}: 'required' must be an array of strings")
    return frozenset(required)


def _enum_values(schema: Mapping, label: str) -> frozenset | None:
    values = schema.get("enum")
    if values is None:
        return None
    if not isinstance(values, list):
        raise ValueError(f"{label}: 'enum' must be an array")
    try:
        return frozenset(json.dumps(value, sort_keys=True) for value in values)
    except (TypeError, ValueError):
        raise ValueError(f"{label}: 'enum' values must be JSON values") from None


def _properties(schema: Mapping, label: str) -> dict[str, Mapping]:
    props = schema.get("properties", {})
    if props is None:
        return {}
    if not isinstance(props, Mapping):
        raise ValueError(f"{label}: 'properties' must be an object")
    return dict(props)


def _join(prefix: str, name: str) -> str:
    return f"{prefix}.{name}" if prefix else name


def _compare_schema(
    document_old: Mapping,
    document_new: Mapping,
    old_node: object,
    new_node: object,
    field_prefix: str,
    context: tuple[str, str, str | None],
    label: str,
    out: list[ChangeRecord],
    kind_request: bool,
) -> None:
    """Compare two schemas, recursing into properties and array items.

    ``context`` is ``(kind-family path, path, method)`` used to build records.
    ``kind_request`` selects request-field kinds (True) or response-property
    kinds (False).  Removed fields in responses are breaking; added request
    fields are not required, so they are non-breaking.
    """
    old = _schema(document_old, old_node, f"{label} (base)")
    new = _schema(document_new, new_node, f"{label} (candidate)")
    path, method = context[1], context[2]

    old_enum = _enum_values(old, f"{label} (base)")
    new_enum = _enum_values(new, f"{label} (candidate)")
    if old_enum is not None and new_enum is not None:
        removed_values = sorted(old_enum - new_enum)
        if removed_values and field_prefix:
            for value in removed_values:
                out.append(ChangeRecord(
                    "enum_narrowed", path, method, field_prefix, True,
                    f"{field_prefix} enum value {value} was removed",
                ))

    old_props = _properties(old, f"{label} (base)")
    new_props = _properties(new, f"{label} (candidate)")
    old_required = _required_names(old, f"{label} (base)")
    new_required = _required_names(new, f"{label} (candidate)")

    for name in sorted(old_props):
        dotted = _join(field_prefix, name)
        if name not in new_props:
            if kind_request:
                out.append(ChangeRecord(
                    "request_field_removed", path, method, dotted, True,
                    f"request field {dotted} was removed",
                ))
            else:
                out.append(ChangeRecord(
                    "response_property_removed", path, method, dotted, True,
                    f"response property {dotted} was removed",
                ))
            continue
        if kind_request and name in new_required and name not in old_required:
            out.append(ChangeRecord(
                "request_field_required", path, method, dotted, True,
                f"request field {dotted} is now required",
            ))
        _compare_nested(
            document_old, document_new, old_props[name], new_props[name],
            dotted, context, f"{label}.{name}", out, kind_request,
        )

    for name in sorted(new_props):
        if name in old_props:
            continue
        dotted = _join(field_prefix, name)
        if kind_request:
            breaking = name in new_required
            if breaking:
                out.append(ChangeRecord(
                    "request_field_required", path, method, dotted, True,
                    f"new request field {dotted} is required",
                ))
            else:
                out.append(ChangeRecord(
                    "request_field_added", path, method, dotted, False,
                    f"optional request field {dotted} was added",
                ))
        else:
            out.append(ChangeRecord(
                "response_property_added", path, method, dotted, False,
                f"response property {dotted} was added",
            ))


def _compare_nested(
    document_old: Mapping,
    document_new: Mapping,
    old_node: object,
    new_node: object,
    dotted: str,
    context: tuple[str, str, str | None],
    label: str,
    out: list[ChangeRecord],
    kind_request: bool,
) -> None:
    """Recurse into a property's object schema or its array ``items``."""
    old = _schema(document_old, old_node, f"{label} (base)")
    new = _schema(document_new, new_node, f"{label} (candidate)")
    if old.get("type") == "array" or new.get("type") == "array":
        _compare_schema(
            document_old, document_new,
            old.get("items"), new.get("items"),
            f"{dotted}[]", context, f"{label}[]", out, kind_request,
        )
        return
    _compare_schema(
        document_old, document_new, old, new,
        dotted, context, label, out, kind_request,
    )


def _parameters(document: Mapping, declared: object, label: str) -> dict[tuple[str, str], bool]:
    """Map ``(in, name)`` of each parameter to whether it is required."""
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
        # Path parameters are always required (OpenAPI 3 rule).
        result[(location, name)] = location == "path" or parameter.get("required") is True
    return result


def _effective_parameters(
    document: Mapping, item: Mapping, operation: Mapping, label: str
) -> dict[tuple[str, str], bool]:
    shared = _parameters(document, item.get("parameters"), label)
    own = _parameters(document, operation.get("parameters"), label)
    return {**shared, **own}


def _media_schema(operation: Mapping, label: str) -> object:
    """Return the JSON request body schema node of ``operation``, or None."""
    body = operation.get("requestBody")
    if body is None:
        return None
    if not isinstance(body, Mapping):
        raise ValueError(f"{label}: requestBody must be an object")
    content = body.get("content")
    if content is None:
        return None
    if not isinstance(content, Mapping):
        raise ValueError(f"{label}: requestBody.content must be an object")
    media = content.get("application/json")
    if media is None:
        return None
    if not isinstance(media, Mapping):
        raise ValueError(f"{label}: media type must be an object")
    return media.get("schema")


def _responses(operation: Mapping, label: str) -> dict[str, object]:
    """Map each status code to its ``application/json`` schema node (or None)."""
    responses = operation.get("responses")
    if responses is None:
        return {}
    if not isinstance(responses, Mapping):
        raise ValueError(f"{label}: 'responses' must be an object")
    result: dict[str, object] = {}
    for code, response in responses.items():
        if not isinstance(response, Mapping):
            raise ValueError(f"{label}: response {code!r} must be an object")
        schema = None
        content = response.get("content")
        if content is not None:
            if not isinstance(content, Mapping):
                raise ValueError(f"{label}: response {code!r} content must be an object")
            media = content.get("application/json")
            if media is not None:
                if not isinstance(media, Mapping):
                    raise ValueError(f"{label}: media type must be an object")
                schema = media.get("schema")
        result[str(code)] = schema
    return result


def _compare_parameters(
    path: str,
    method: str,
    old: dict[tuple[str, str], bool],
    new: dict[tuple[str, str], bool],
    out: list[ChangeRecord],
) -> None:
    for (location, name), required in sorted(new.items()):
        if (location, name) not in old:
            if required:
                out.append(ChangeRecord(
                    "parameter_added", path, method, name, True,
                    f"new required {location} parameter {name!r} was added",
                ))
            else:
                out.append(ChangeRecord(
                    "parameter_added", path, method, name, False,
                    f"optional {location} parameter {name!r} was added",
                ))
        elif required and not old[(location, name)]:
            out.append(ChangeRecord(
                "parameter_required", path, method, name, True,
                f"{location} parameter {name!r} is now required",
            ))
    for (location, name), required in sorted(old.items()):
        if (location, name) not in new:
            # Removing a parameter cannot break callers that already omit it;
            # removing a required one is reported as non-breaking.
            out.append(ChangeRecord(
                "parameter_removed", path, method, name, False,
                f"{location} parameter {name!r} was removed",
            ))


def _compare_operation(
    document_old: Mapping,
    document_new: Mapping,
    path: str,
    method: str,
    old_item: Mapping,
    new_item: Mapping,
    old_op: Mapping,
    new_op: Mapping,
    out: list[ChangeRecord],
) -> None:
    label = f"{method.upper()} {path}"
    old_params = _effective_parameters(document_old, old_item, old_op, f"base {label}")
    new_params = _effective_parameters(document_new, new_item, new_op, f"candidate {label}")
    _compare_parameters(path, method, old_params, new_params, out)

    old_body = _media_schema(old_op, f"base {label}")
    new_body = _media_schema(new_op, f"candidate {label}")
    if old_body is not None and new_body is not None:
        _compare_schema(
            document_old, document_new, old_body, new_body, "",
            (method, path, method), f"{label} request", out, True,
        )

    old_responses = _responses(old_op, f"base {label}")
    new_responses = _responses(new_op, f"candidate {label}")
    for code in sorted(old_responses):
        if code not in new_responses:
            out.append(ChangeRecord(
                "response_removed", path, method, code, True,
                f"{label} response {code} was removed",
            ))
            continue
        old_schema, new_schema = old_responses[code], new_responses[code]
        if old_schema is not None and new_schema is not None:
            _compare_schema(
                document_old, document_new, old_schema, new_schema, "",
                (method, path, method), f"{label} response {code}", out, False,
            )


def compare_openapi(base: object, candidate: object) -> DiffReport:
    """Compare ``base`` and ``candidate`` OpenAPI documents.

    Args:
        base: The previous document, as a mapping or JSON text.
        candidate: The new document, as a mapping or JSON text.

    Returns:
        A :class:`DiffReport`.  ``changes`` is sorted by path, method, kind,
        subject and message; ``has_breaking_changes`` is True when any change
        is breaking.  Identical documents give no changes and False.

    Raises:
        TypeError: When a document is not a JSON object.
        ValueError: When a document is not valid JSON or its structure is
            malformed, or a ``$ref`` is not local or cannot be resolved.
    """
    old_doc = _load(base, "base")
    new_doc = _load(candidate, "candidate")
    old_paths = _paths(old_doc, "base")
    new_paths = _paths(new_doc, "candidate")
    changes: list[ChangeRecord] = []

    for path in sorted(old_paths):
        old_item = old_paths[path]
        if path not in new_paths:
            changes.append(ChangeRecord(
                "endpoint_removed", path, None, None, True, f"path {path} was removed",
            ))
            continue
        new_item = new_paths[path]
        old_ops = _operations(old_item, f"base {path}")
        new_ops = _operations(new_item, f"candidate {path}")
        for method in sorted(old_ops, key=_METHOD_ORDER.__getitem__):
            if method not in new_ops:
                changes.append(ChangeRecord(
                    "method_removed", path, method, None, True,
                    f"operation {method.upper()} {path} was removed",
                ))
                continue
            _compare_operation(
                old_doc, new_doc, path, method,
                old_item, new_item, old_ops[method], new_ops[method], changes,
            )

    changes.sort(key=_sort_key)
    return DiffReport(
        changes=tuple(changes),
        has_breaking_changes=any(change.breaking for change in changes),
    )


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


def _operations(item: Mapping, label: str) -> dict[str, Mapping]:
    result: dict[str, Mapping] = {}
    for method in HTTP_METHODS:
        operation = item.get(method)
        if operation is None:
            continue
        if not isinstance(operation, Mapping):
            raise ValueError(f"{label}: operation {method} must be an object")
        result[method] = operation
    return result


def _sort_key(change: ChangeRecord) -> tuple:
    return (
        change.path,
        -1 if change.method is None else _METHOD_ORDER[change.method],
        _KIND_ORDER[change.kind],
        change.subject or "",
        change.message,
    )
