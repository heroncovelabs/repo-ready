"""OpenAPI 3.x spec subset comparator: breaking vs non-breaking changes.

Pure standard library.  :func:`compare_specs` takes a base and a candidate
OpenAPI document (mappings, as returned by :func:`json.loads`) and returns a
:class:`DiffResult` holding deterministic, sorted :class:`ChangeRecord` items
and a boolean ``has_breaking_changes`` gate verdict.

Compared surfaces:

``paths`` / HTTP methods
    A removed path is breaking, and so is a removed operation (method) on a
    kept path.  Added paths and operations are non-breaking.

Parameters
    A parameter is required when its ``required`` field is ``true`` (path
    parameters are always required).  Newly required parameters, including
    optional ones that became required, are breaking.  A new optional
    parameter, or a parameter that stopped being required, is non-breaking.

Request body schema fields
    Under ``requestBody.content.<media>.schema`` (and nested object
    ``properties``/``items``), a newly required field is breaking, a removed
    field is non-breaking for requests, and an added optional field is
    non-breaking.  An enum that loses values is a narrowed enum: breaking.

Responses
    A removed response status code is breaking.  Added status codes are
    non-breaking.  A response schema property that disappears is breaking
    (clients may read it).  Added response properties are non-breaking.

Local ``$ref`` pointers (``#/...``) are resolved.  Malformed input raises
:class:`SpecError` (a ``ValueError``) with a clear message.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass

__all__ = [
    "BREAKING",
    "NON_BREAKING",
    "ChangeRecord",
    "DiffResult",
    "SpecError",
    "compare_specs",
]

BREAKING = "breaking"
NON_BREAKING = "non_breaking"

HTTP_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")
_METHOD_ORDER = {method: index for index, method in enumerate(HTTP_METHODS)}
_MAX_REF_DEPTH = 64


class SpecError(ValueError):
    """Raised when an OpenAPI document is malformed or unsupported."""


@dataclass(frozen=True)
class ChangeRecord:
    """One detected change.

    ``severity`` is :data:`BREAKING` or :data:`NON_BREAKING`.  ``method`` is
    the lower-case HTTP method or ``None`` for path-level changes.  ``subject``
    names what changed (a parameter, field, status code or enum value), and
    ``location`` is the parameter ``in`` value when relevant, else ``None``.
    """

    severity: str
    kind: str
    path: str
    method: str | None
    location: str | None
    subject: str
    message: str

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class DiffResult:
    """Sorted change records plus the gate verdict."""

    changes: tuple[ChangeRecord, ...]

    @property
    def breaking(self) -> tuple[ChangeRecord, ...]:
        return tuple(c for c in self.changes if c.severity == BREAKING)

    @property
    def non_breaking(self) -> tuple[ChangeRecord, ...]:
        return tuple(c for c in self.changes if c.severity == NON_BREAKING)

    @property
    def has_breaking_changes(self) -> bool:
        return any(c.severity == BREAKING for c in self.changes)


def _require_mapping(value: object, label: str) -> Mapping:
    if not isinstance(value, Mapping):
        raise SpecError(f"{label} must be an object, got {type(value).__name__}")
    return value


def _resolve(document: Mapping, node: object, label: str) -> object:
    """Follow local ``$ref`` pointers from ``node``; reject external/cyclic ones."""
    depth = 0
    while isinstance(node, Mapping) and "$ref" in node:
        ref = node["$ref"]
        if not isinstance(ref, str) or not ref.startswith("#/"):
            raise SpecError(f"{label}: only local $ref pointers are supported, got {ref!r}")
        depth += 1
        if depth > _MAX_REF_DEPTH:
            raise SpecError(f"{label}: $ref chain too deep or circular at {ref!r}")
        target: object = document
        for token in ref[2:].split("/"):
            token = token.replace("~1", "/").replace("~0", "~")
            if not isinstance(target, Mapping) or token not in target:
                raise SpecError(f"{label}: unresolved $ref {ref!r}")
            target = target[token]
        node = target
    return node


def _parameters(document: Mapping, declared: object, label: str) -> dict[tuple[str, str], dict]:
    """Map ``(location, name)`` to the resolved parameter object."""
    if declared is None:
        return {}
    if not isinstance(declared, list):
        raise SpecError(f"{label}: 'parameters' must be an array")
    result: dict[tuple[str, str], dict] = {}
    for entry in declared:
        parameter = _resolve(document, entry, label)
        _require_mapping(parameter, f"{label}: parameter")
        name, location = parameter.get("name"), parameter.get("in")
        if not isinstance(name, str) or not isinstance(location, str):
            raise SpecError(f"{label}: parameter needs string 'name' and 'in'")
        required = location == "path" or parameter.get("required") is True
        result[(location, name)] = {"required": required}
    return result


def _operation_parameters(
    document: Mapping, item: Mapping, operation: Mapping, label: str
) -> dict[tuple[str, str], dict]:
    """Path-level parameters overridden by the operation's own (name + in)."""
    shared = _parameters(document, item.get("parameters"), label)
    own = _parameters(document, operation.get("parameters"), label)
    return {**shared, **own}


def _schema(document: Mapping, node: object, label: str) -> Mapping | None:
    """Resolve a schema node to a mapping; ``None`` when absent."""
    if node is None:
        return None
    schema = _resolve(document, node, label)
    return _require_mapping(schema, f"{label}: schema")


def _schema_fields(
    document: Mapping, schema: Mapping | None, label: str, depth: int = 0
) -> dict[str, dict]:
    """Flatten an object schema into ``{dotted.path: {"required", "enum"}}``.

    Nested object properties and array ``items`` are walked recursively so a
    nested field change is reported with its full dotted name.
    """
    if schema is None or depth > _MAX_REF_DEPTH:
        return {}
    fields: dict[str, dict] = {}
    required = schema.get("required") or []
    if not isinstance(required, list):
        raise SpecError(f"{label}: 'required' must be an array")
    properties = schema.get("properties") or {}
    _require_mapping(properties, f"{label}: properties")
    for name, prop_node in properties.items():
        prop = _schema(document, prop_node, f"{label}.{name}")
        if prop is None:
            continue
        fields[name] = {
            "required": name in required,
            "enum": _enum_values(prop),
        }
        for child, info in _schema_fields(document, prop, f"{label}.{name}", depth + 1).items():
            fields[f"{name}.{child}"] = info
        items = prop.get("items")
        if items is not None:
            item_schema = _schema(document, items, f"{label}.{name}[]")
            for child, info in _schema_fields(
                document, item_schema, f"{label}.{name}[]", depth + 1
            ).items():
                fields[f"{name}[].{child}"] = info
    return fields


def _enum_values(schema: Mapping) -> frozenset | None:
    values = schema.get("enum")
    if values is None:
        return None
    if not isinstance(values, list):
        raise SpecError("'enum' must be an array")
    return frozenset(repr(v) for v in values)


def _media_schema(document: Mapping, container: object, label: str) -> Mapping | None:
    """Return the schema of the first media type in a content map."""
    if container is None:
        return None
    content = _require_mapping(container, f"{label}: content")
    for media in sorted(content):
        media_obj = _require_mapping(content[media], f"{label}: media {media}")
        return _schema(document, media_obj.get("schema"), f"{label}[{media}]")
    return None


def _request_schema(document: Mapping, operation: Mapping, label: str) -> Mapping | None:
    body = operation.get("requestBody")
    if body is None:
        return None
    body = _resolve(document, body, f"{label} requestBody")
    _require_mapping(body, f"{label}: requestBody")
    return _media_schema(document, body.get("content"), f"{label} requestBody")


def _response_schemas(
    document: Mapping, operation: Mapping, label: str
) -> dict[str, Mapping | None]:
    responses = operation.get("responses")
    if responses is None:
        return {}
    _require_mapping(responses, f"{label}: responses")
    result: dict[str, Mapping | None] = {}
    for status, node in responses.items():
        response = _resolve(document, node, f"{label} response {status}")
        _require_mapping(response, f"{label}: response {status}")
        result[str(status)] = _media_schema(
            document, response.get("content"), f"{label} response {status}"
        )
    return result


def _operations(document: Mapping, item: Mapping, label: str) -> dict[str, Mapping]:
    """Map each HTTP method of a path item to its operation object."""
    ops: dict[str, Mapping] = {}
    for method in HTTP_METHODS:
        if method in item:
            ops[method] = _require_mapping(item[method], f"{label} {method}")
    return ops


def _record(
    severity: str,
    kind: str,
    path: str,
    method: str | None,
    location: str | None,
    subject: str,
    message: str,
) -> ChangeRecord:
    return ChangeRecord(severity, kind, path, method, location, subject, message)


def _compare_parameters(
    path: str, method: str, old: dict, new: dict, out: list[ChangeRecord]
) -> None:
    route = f"{method.upper()} {path}"
    for key in sorted(new):
        location, name = key
        required_now = new[key]["required"]
        was_required = old.get(key, {}).get("required", False)
        if required_now and not was_required:
            out.append(_record(
                BREAKING, "parameter_required", path, method, location, name,
                f"{route} now requires {location} parameter {name!r}",
            ))
    for key in sorted(old):
        if key not in new and old[key]["required"]:
            location, name = key
            out.append(_record(
                NON_BREAKING, "parameter_removed", path, method, location, name,
                f"{route} no longer declares required {location} parameter {name!r}",
            ))


def _compare_fields(
    path: str,
    method: str,
    old_fields: dict[str, dict],
    new_fields: dict[str, dict],
    out: list[ChangeRecord],
) -> None:
    route = f"{method.upper()} {path}"
    for name in sorted(new_fields):
        new_info = new_fields[name]
        old_info = old_fields.get(name)
        if old_info is None:
            if new_info["required"]:
                out.append(_record(
                    BREAKING, "request_field_required", path, method, "body", name,
                    f"{route} request adds required field {name!r}",
                ))
            else:
                out.append(_record(
                    NON_BREAKING, "request_field_added", path, method, "body", name,
                    f"{route} request adds optional field {name!r}",
                ))
            continue
        if new_info["required"] and not old_info["required"]:
            out.append(_record(
                BREAKING, "request_field_required", path, method, "body", name,
                f"{route} request field {name!r} became required",
            ))
        old_enum, new_enum = old_info["enum"], new_info["enum"]
        if old_enum is not None and new_enum is not None:
            for value in sorted(old_enum - new_enum):
                out.append(_record(
                    BREAKING, "enum_narrowed", path, method, "body", name,
                    f"{route} field {name!r} enum lost value {value}",
                ))
    for name in sorted(set(old_fields) - set(new_fields)):
        out.append(_record(
            NON_BREAKING, "request_field_removed", path, method, "body", name,
            f"{route} request no longer declares field {name!r}",
        ))


def _compare_responses(
    path: str,
    method: str,
    old: dict[str, Mapping | None],
    new: dict[str, Mapping | None],
    old_doc: Mapping,
    new_doc: Mapping,
    label: str,
    out: list[ChangeRecord],
) -> None:
    route = f"{method.upper()} {path}"
    for status in sorted(set(old) - set(new)):
        out.append(_record(
            BREAKING, "response_status_removed", path, method, None, status,
            f"{route} no longer declares response status {status}",
        ))
    for status in sorted(set(new) - set(old)):
        out.append(_record(
            NON_BREAKING, "response_status_added", path, method, None, status,
            f"{route} adds response status {status}",
        ))
    for status in sorted(set(old) & set(new)):
        old_fields = _schema_fields(old_doc, old[status], f"before {label} {status}")
        new_fields = _schema_fields(new_doc, new[status], f"after {label} {status}")
        for name in sorted(set(old_fields) - set(new_fields)):
            out.append(_record(
                BREAKING, "response_property_removed", path, method, None,
                f"{status}.{name}",
                f"{route} response {status} no longer returns property {name!r}",
            ))
        for name in sorted(set(new_fields) - set(old_fields)):
            out.append(_record(
                NON_BREAKING, "response_property_added", path, method, None,
                f"{status}.{name}",
                f"{route} response {status} adds property {name!r}",
            ))


def _paths_of(document: Mapping, label: str) -> Mapping:
    """Return the ``paths`` object; a missing key means no paths."""
    if "paths" not in document or document["paths"] is None:
        return {}
    return _require_mapping(document["paths"], f"{label}: paths")


def _sort_key(change: ChangeRecord) -> tuple:
    return (
        change.path,
        -1 if change.method is None else _METHOD_ORDER[change.method],
        change.kind,
        change.location or "",
        change.subject,
        change.severity,
    )


def compare_specs(base: object, candidate: object) -> DiffResult:
    """Compare two OpenAPI 3.x documents and classify each change.

    Args:
        base: The previous document (mapping).
        candidate: The new document (mapping).

    Returns:
        A :class:`DiffResult` whose ``changes`` are sorted by path, method,
        kind, location and subject.  ``has_breaking_changes`` is true when any
        change is breaking.  Identical documents yield no changes.

    Raises:
        SpecError: When a document or any inspected node is malformed, or a
            ``$ref`` is non-local or unresolvable.
    """
    old_doc = _require_mapping(base, "base")
    new_doc = _require_mapping(candidate, "candidate")
    old_paths = _paths_of(old_doc, "base")
    new_paths = _paths_of(new_doc, "candidate")
    out: list[ChangeRecord] = []

    for path in sorted(set(old_paths) - set(new_paths)):
        out.append(_record(
            BREAKING, "path_removed", path, None, None, path,
            f"path {path} was removed",
        ))
    for path in sorted(set(new_paths) - set(old_paths)):
        out.append(_record(
            NON_BREAKING, "path_added", path, None, None, path,
            f"path {path} was added",
        ))

    for path in sorted(set(old_paths) & set(new_paths)):
        old_item = _require_mapping(old_paths[path], f"base {path}")
        new_item = _require_mapping(new_paths[path], f"candidate {path}")
        old_ops = _operations(old_doc, old_item, f"base {path}")
        new_ops = _operations(new_doc, new_item, f"candidate {path}")

        for method in sorted(set(old_ops) - set(new_ops), key=_METHOD_ORDER.get):
            out.append(_record(
                BREAKING, "operation_removed", path, method, None, method,
                f"operation {method.upper()} {path} was removed",
            ))
        for method in sorted(set(new_ops) - set(old_ops), key=_METHOD_ORDER.get):
            out.append(_record(
                NON_BREAKING, "operation_added", path, method, None, method,
                f"operation {method.upper()} {path} was added",
            ))

        for method in sorted(set(old_ops) & set(new_ops), key=_METHOD_ORDER.get):
            label = f"{path} {method}"
            old_op, new_op = old_ops[method], new_ops[method]
            old_params = _operation_parameters(old_doc, old_item, old_op, f"base {label}")
            new_params = _operation_parameters(new_doc, new_item, new_op, f"candidate {label}")
            _compare_parameters(path, method, old_params, new_params, out)
            _compare_fields(
                path, method,
                _schema_fields(old_doc, _request_schema(old_doc, old_op, f"base {label}"), f"base {label}"),
                _schema_fields(new_doc, _request_schema(new_doc, new_op, f"candidate {label}"), f"candidate {label}"),
                out,
            )
            _compare_responses(
                path, method,
                _response_schemas(old_doc, old_op, f"base {label}"),
                _response_schemas(new_doc, new_op, f"candidate {label}"),
                old_doc, new_doc, label, out,
            )

    return DiffResult(tuple(sorted(out, key=_sort_key)))
