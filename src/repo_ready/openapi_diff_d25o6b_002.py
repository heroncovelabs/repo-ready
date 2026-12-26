"""Compare two OpenAPI 3.x documents (supported subset) for breaking changes.

:func:`compare_openapi_specs` takes a ``base`` and a ``candidate`` document,
each a mapping (as returned by :func:`json.loads`) or JSON text, and returns a
:class:`ComparisonResult` holding one :class:`ChangeRecord` per difference.
Each record is classified as ``breaking`` or ``non-breaking``.

Breaking changes:

* a path, or an HTTP method of a kept path, that the base declares and the
  candidate does not (``path_removed``, ``operation_removed``);
* a parameter that is required in the candidate and was not required in the
  base, including a brand-new required parameter (``parameter_required``);
* a request-body field that is newly required, including a brand-new required
  field (``request_field_required``);
* a response status code that was removed (``response_status_removed``) or a
  response-body property that was removed, at any nesting depth
  (``response_property_removed``);
* an enum that was narrowed: values were removed, or an unrestricted schema
  became an enum (``enum_narrowed``).

Non-breaking changes:

* additions: ``path_added``, ``operation_added``, ``parameter_added`` (optional),
  ``request_field_added`` (optional), ``response_status_added`` and
  ``response_property_added``;
* ``parameter_removed`` and ``request_field_removed``, since a client sending
  fewer values does not break;
* a parameter or request field that became optional.

Schema comparison walks ``properties`` and ``items`` recursively, so nested
objects and arrays are diffed too.  Local ``$ref`` pointers
(``#/components/...``) are resolved.  ``allOf``/``oneOf``/``anyOf`` are not
interpreted.  Only the ``application/json``-style media types present in both
documents are compared.

The result is sorted by path, method, status, location, name and kind, so it
depends only on the documents' contents.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import asdict, dataclass

__all__ = [
    "BREAKING",
    "CHANGE_KINDS",
    "HTTP_METHODS",
    "NON_BREAKING",
    "ChangeRecord",
    "ComparisonResult",
    "compare_openapi_specs",
]

BREAKING = "breaking"
NON_BREAKING = "non-breaking"

#: Every change kind this module can report.
CHANGE_KINDS = (
    "path_added",
    "path_removed",
    "operation_added",
    "operation_removed",
    "parameter_added",
    "parameter_removed",
    "parameter_required",
    "request_field_added",
    "request_field_removed",
    "request_field_required",
    "response_status_added",
    "response_status_removed",
    "response_property_added",
    "response_property_removed",
    "enum_narrowed",
)
_KIND_ORDER = {kind: index for index, kind in enumerate(CHANGE_KINDS)}

#: Keys of an OpenAPI path item that declare operations.
HTTP_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")
_METHOD_ORDER = {method: index for index, method in enumerate(HTTP_METHODS)}

_PARAMETER_LOCATIONS = ("cookie", "header", "path", "query")
_SCHEMA_LOCATIONS = ("parameter", "request_body", "response_body")


@dataclass(frozen=True)
class ChangeRecord:
    """One difference between the base and the candidate document.

    ``method`` is the lower-case HTTP method for operation-scoped changes.
    ``status`` is the response status code for response-scoped changes.
    ``location`` is the parameter ``in`` value for parameter changes, or
    ``request_body`` / ``response_body`` for schema changes.
    ``name`` is the parameter name or dotted schema field path (``address.zip``,
    ``tags[]`` for array items).  Unused fields are ``None``.
    """

    kind: str
    breaking: bool
    path: str
    method: str | None
    status: str | None
    location: str | None
    name: str | None
    message: str

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class ComparisonResult:
    """Sorted change records plus the gate verdict ``has_breaking_changes``."""

    changes: tuple[ChangeRecord, ...]
    has_breaking_changes: bool

    @property
    def breaking_changes(self) -> tuple[ChangeRecord, ...]:
        return tuple(change for change in self.changes if change.breaking)

    @property
    def non_breaking_changes(self) -> tuple[ChangeRecord, ...]:
        return tuple(change for change in self.changes if not change.breaking)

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
    version = document.get("openapi")
    if not isinstance(version, str) or not version.startswith("3."):
        raise ValueError(f"{label}: 'openapi' must be a 3.x version string, got {version!r}")
    return document


def _mapping(value: object, label: str) -> Mapping:
    if not isinstance(value, Mapping):
        raise ValueError(f"{label} must be an object, got {type(value).__name__}")
    return value


def _optional_mapping(value: object, label: str) -> Mapping:
    if value is None:
        return {}
    return _mapping(value, label)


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
    return _mapping(_resolve(document, node, label), label)


def _paths(document: Mapping, label: str) -> Mapping:
    paths = _optional_mapping(document.get("paths"), f"{label}: 'paths'")
    for path, item in paths.items():
        _mapping(item, f"{label}: path item {path!r}")
    return paths


def _parameters(document: Mapping, declared: object, label: str) -> dict[tuple[str, str], tuple[bool, Mapping]]:
    """Map each parameter's ``(location, name)`` to ``(required, schema)``."""
    if declared is None:
        return {}
    if not isinstance(declared, list):
        raise ValueError(f"{label}: 'parameters' must be an array")
    result: dict[tuple[str, str], tuple[bool, Mapping]] = {}
    for entry in declared:
        parameter = _resolved_mapping(document, entry, label)
        name, location = parameter.get("name"), parameter.get("in")
        if not isinstance(name, str) or not isinstance(location, str):
            raise ValueError(f"{label}: parameter needs string 'name' and 'in': {parameter!r}")
        if location not in _PARAMETER_LOCATIONS:
            raise ValueError(f"{label}: unsupported parameter location {location!r}")
        required = location == "path" or parameter.get("required") is True
        schema = parameter.get("schema")
        schema_map = (
            _resolved_mapping(document, schema, f"{label} parameter {name} schema")
            if schema is not None
            else {}
        )
        result[(location, name)] = (required, schema_map)
    return result


def _effective_parameters(
    document: Mapping, item: Mapping, operation: Mapping, label: str
) -> dict[tuple[str, str], tuple[bool, Mapping]]:
    """Path-level parameters overridden by the operation's own, by (in, name)."""
    shared = _parameters(document, item.get("parameters"), label)
    own = _parameters(document, operation.get("parameters"), label)
    return {**shared, **own}


def _operations(document: Mapping, item: Mapping, label: str) -> dict[str, Mapping]:
    """Map each HTTP method declared by path ``item`` to its operation object."""
    operations: dict[str, Mapping] = {}
    for method in HTTP_METHODS:
        if item.get(method) is not None:
            operations[method] = _mapping(item[method], f"{label} {method}")
    return operations


def _required_names(schema: Mapping, label: str) -> set[str]:
    required = schema.get("required")
    if required is None:
        return set()
    if not isinstance(required, list) or not all(isinstance(name, str) for name in required):
        raise ValueError(f"{label}: 'required' must be an array of strings")
    return set(required)


def _content_schemas(document: Mapping, node: object, label: str) -> dict[str, Mapping]:
    """Map each media type of a request body or response to its schema."""
    if node is None:
        return {}
    holder = _resolved_mapping(document, node, label)
    content = _optional_mapping(holder.get("content"), f"{label}: 'content'")
    schemas: dict[str, Mapping] = {}
    for media, entry in content.items():
        entry_label = f"{label} {media}"
        schema = _resolved_mapping(document, entry, entry_label).get("schema")
        if schema is not None:
            schemas[media] = _resolved_mapping(document, schema, f"{entry_label} schema")
    return schemas


def _responses(document: Mapping, operation: Mapping, label: str) -> dict[str, dict[str, Mapping]]:
    """Map each response status code to its media-type schemas."""
    responses = _optional_mapping(operation.get("responses"), f"{label}: 'responses'")
    return {
        str(status): _content_schemas(document, response, f"{label} response {status}")
        for status, response in responses.items()
    }


def _schema_properties(document: Mapping, schema: Mapping, label: str) -> dict[str, Mapping]:
    properties = _optional_mapping(schema.get("properties"), f"{label}: 'properties'")
    return {
        name: _resolved_mapping(document, value, f"{label}.{name}")
        for name, value in properties.items()
    }


def _enum_values(schema: Mapping, label: str) -> list | None:
    values = schema.get("enum")
    if values is None:
        return None
    if not isinstance(values, list):
        raise ValueError(f"{label}: 'enum' must be an array")
    return values


def _is_array(schema: Mapping) -> bool:
    return schema.get("type") == "array"


@dataclass
class _Scope:
    """Where a schema comparison is happening, and where its records go."""

    path: str
    method: str | None
    status: str | None
    location: str | None
    records: list[ChangeRecord]
    active: set[tuple[int, int]]

    def add(self, kind: str, breaking: bool, name: str | None, message: str) -> None:
        self.records.append(
            ChangeRecord(
                kind=kind,
                breaking=breaking,
                path=self.path,
                method=self.method,
                status=self.status,
                location=self.location,
                name=name or None,
                message=message,
            )
        )

    def route(self) -> str:
        return self.path if self.method is None else f"{self.method.upper()} {self.path}"


def _join(prefix: str, field: str) -> str:
    return f"{prefix}.{field}" if prefix else field


def _diff_enum(scope: _Scope, old: Mapping, new: Mapping, name: str, label: str) -> None:
    new_values = _enum_values(new, label)
    if new_values is None:
        return
    old_values = _enum_values(old, label)
    if old_values is None:
        scope.add(
            "enum_narrowed", True, name,
            f"{scope.route()} {_where(scope, name)} became restricted to an enum",
        )
        return
    removed = [value for value in old_values if value not in new_values]
    if removed:
        scope.add(
            "enum_narrowed", True, name,
            f"{scope.route()} {_where(scope, name)} enum lost values {removed!r}",
        )


def _where(scope: _Scope, name: str) -> str:
    return f"{scope.location} {name!r}" if name else f"{scope.location} body"


def _diff_schema(
    scope: _Scope, old_doc: Mapping, new_doc: Mapping,
    old: Mapping, new: Mapping, name: str, label: str,
) -> None:
    """Diff two schemas, recording enum, property and array-item changes."""
    key = (id(old), id(new))
    if key in scope.active:
        return  # Recursive $ref: this pair is already being compared.
    scope.active.add(key)
    try:
        _diff_enum(scope, old, new, name, label)
        response = scope.location == "response_body"

        old_props = _schema_properties(old_doc, old, label)
        new_props = _schema_properties(new_doc, new, label)
        old_required = _required_names(old, label)
        new_required = _required_names(new, label)

        for field in sorted(old_props):
            field_name = _join(name, field)
            if field not in new_props:
                if response:
                    scope.add(
                        "response_property_removed", True, field_name,
                        f"{scope.route()} response {scope.location} property {field_name!r} was removed",
                    )
                else:
                    scope.add(
                        "request_field_removed", False, field_name,
                        f"{scope.route()} request field {field_name!r} was removed",
                    )
                continue
            if not response and field in new_required and field not in old_required:
                scope.add(
                    "request_field_required", True, field_name,
                    f"{scope.route()} request field {field_name!r} is now required",
                )
            _diff_schema(
                scope, old_doc, new_doc, old_props[field], new_props[field],
                field_name, label,
            )

        for field in sorted(new_props):
            if field in old_props:
                continue
            field_name = _join(name, field)
            if response:
                scope.add(
                    "response_property_added", False, field_name,
                    f"{scope.route()} response {scope.location} property {field_name!r} was added",
                )
            elif field in new_required:
                scope.add(
                    "request_field_required", True, field_name,
                    f"{scope.route()} request field {field_name!r} was added as required",
                )
            else:
                scope.add(
                    "request_field_added", False, field_name,
                    f"{scope.route()} request field {field_name!r} was added",
                )

        old_items, new_items = old.get("items"), new.get("items")
        if _is_array(old) and _is_array(new) and isinstance(old_items, Mapping) and isinstance(new_items, Mapping):
            _diff_schema(
                scope, old_doc, new_doc,
                _resolved_mapping(old_doc, old_items, label),
                _resolved_mapping(new_doc, new_items, label),
                f"{name}[]", label,
            )
    finally:
        scope.active.discard(key)


def _compare_parameters(
    path: str, method: str, records: list[ChangeRecord],
    old: dict[tuple[str, str], tuple[bool, Mapping]],
    new: dict[tuple[str, str], tuple[bool, Mapping]],
) -> None:
    route = f"{method.upper()} {path}"
    for (location, name) in sorted(new):
        scope = _Scope(path, method, None, location, records, set())
        required, schema = new[(location, name)]
        if (location, name) not in old:
            if required:
                scope.add(
                    "parameter_required", True, name,
                    f"{route} now requires {location} parameter {name!r}",
                )
            else:
                scope.add(
                    "parameter_added", False, name,
                    f"{route} added optional {location} parameter {name!r}",
                )
            continue
        old_required, old_schema = old[(location, name)]
        if required and not old_required:
            scope.add(
                "parameter_required", True, name,
                f"{route} now requires {location} parameter {name!r}",
            )
        elif old_required and not required:
            scope.add(
                "parameter_removed", False, name,
                f"{route} made {location} parameter {name!r} optional",
            )
        if old_schema and schema:
            _diff_enum(scope, old_schema, schema, name, f"{location} parameter {name!r}")
    for (location, name) in sorted(old):
        if (location, name) not in new:
            scope = _Scope(path, method, None, location, records, set())
            scope.add(
                "parameter_removed", False, name,
                f"{route} removed {location} parameter {name!r}",
            )


def _compare_operation(
    old_doc: Mapping, new_doc: Mapping, path: str, method: str,
    old_item: Mapping, new_item: Mapping, old_op: Mapping, new_op: Mapping,
    records: list[ChangeRecord],
) -> None:
    label = f"{path} {method}"
    scope = _Scope(path, method, None, None, records, set())
    _compare_parameters(
        path, method, records,
        _effective_parameters(old_doc, old_item, old_op, f"base {label}"),
        _effective_parameters(new_doc, new_item, new_op, f"candidate {label}"),
    )

    old_body = _content_schemas(old_doc, old_op.get("requestBody"), f"base {label} requestBody")
    new_body = _content_schemas(new_doc, new_op.get("requestBody"), f"candidate {label} requestBody")
    for media in sorted(set(old_body) & set(new_body)):
        body_scope = _Scope(path, method, None, "request_body", records, set())
        _diff_schema(
            body_scope, old_doc, new_doc, old_body[media], new_body[media],
            "", f"{label} {media}",
        )

    old_responses = _responses(old_doc, old_op, f"base {label}")
    new_responses = _responses(new_doc, new_op, f"candidate {label}")
    for status in sorted(set(old_responses) - set(new_responses)):
        scope.records.append(
            ChangeRecord(
                "response_status_removed", True, path, method, status, None, None,
                f"{method.upper()} {path} no longer returns status {status}",
            )
        )
    for status in sorted(set(new_responses) - set(old_responses)):
        scope.records.append(
            ChangeRecord(
                "response_status_added", False, path, method, status, None, None,
                f"{method.upper()} {path} now returns status {status}",
            )
        )
    for status in sorted(set(old_responses) & set(new_responses)):
        old_media, new_media = old_responses[status], new_responses[status]
        for media in sorted(set(old_media) & set(new_media)):
            response_scope = _Scope(
                path, method, status, "response_body", records, set()
            )
            _diff_schema(
                response_scope, old_doc, new_doc, old_media[media], new_media[media],
                "", f"{label} {status} {media}",
            )


def _sort_key(change: ChangeRecord) -> tuple:
    return (
        change.path,
        -1 if change.method is None else _METHOD_ORDER[change.method],
        change.status or "",
        change.location or "",
        change.name or "",
        _KIND_ORDER[change.kind],
        change.message,
    )


def compare_openapi_specs(base: object, candidate: object) -> ComparisonResult:
    """Compare ``base`` with ``candidate`` and classify every difference.

    Args:
        base: The previous OpenAPI 3.x document, as a mapping or JSON text.
        candidate: The new OpenAPI 3.x document, as a mapping or JSON text.

    Returns:
        A :class:`ComparisonResult` whose ``changes`` are sorted and whose
        ``has_breaking_changes`` is true when any change is breaking.  Two
        identical documents give no changes and a false verdict.

    Raises:
        TypeError: When a document is not a JSON object.
        ValueError: When a document is not valid JSON, lacks a 3.x
            ``openapi`` version, or has a malformed ``paths``, path item,
            operation, parameter, schema or ``$ref``.
    """
    old_doc = _load(base, "base")
    new_doc = _load(candidate, "candidate")
    old_paths = _paths(old_doc, "base")
    new_paths = _paths(new_doc, "candidate")
    records: list[ChangeRecord] = []

    for path in sorted(set(old_paths) - set(new_paths)):
        records.append(
            ChangeRecord("path_removed", True, path, None, None, None, None,
                         f"path {path} was removed")
        )
    for path in sorted(set(new_paths) - set(old_paths)):
        records.append(
            ChangeRecord("path_added", False, path, None, None, None, None,
                         f"path {path} was added")
        )

    for path in sorted(set(old_paths) & set(new_paths)):
        old_item, new_item = old_paths[path], new_paths[path]
        old_ops = _operations(old_doc, old_item, f"base {path}")
        new_ops = _operations(new_doc, new_item, f"candidate {path}")
        for method in sorted(set(old_ops) - set(new_ops), key=_METHOD_ORDER.get):
            records.append(
                ChangeRecord("operation_removed", True, path, method, None, None, None,
                             f"operation {method.upper()} {path} was removed")
            )
        for method in sorted(set(new_ops) - set(old_ops), key=_METHOD_ORDER.get):
            records.append(
                ChangeRecord("operation_added", False, path, method, None, None, None,
                             f"operation {method.upper()} {path} was added")
            )
        for method in sorted(set(old_ops) & set(new_ops), key=_METHOD_ORDER.get):
            _compare_operation(
                old_doc, new_doc, path, method, old_item, new_item,
                old_ops[method], new_ops[method], records,
            )

    changes = tuple(sorted(records, key=_sort_key))
    return ComparisonResult(
        changes=changes,
        has_breaking_changes=any(change.breaking for change in changes),
    )
