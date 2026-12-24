"""Compare two OpenAPI 3.x spec subsets and classify breaking changes.

Pure standard library.  :func:`compare_openapi` takes a ``base`` and a
``candidate`` document (mappings, as returned by :func:`json.loads`) and
returns a :class:`DiffReport` holding deterministic, sorted
:class:`ChangeRecord` entries plus a ``has_breaking_changes`` gate verdict.

Breaking (examples):
    * removed path or removed HTTP method on a kept path;
    * removed response status code on a kept operation;
    * a request parameter that is newly required (new required parameter, or
      an optional one that became required);
    * a request body schema field that is newly required;
    * an enum that lost values (narrowed);
    * a response schema property that was removed.

Non-breaking (examples):
    * added path, method, status code, or optional parameter / schema field;
    * an enum that gained values;
    * a response property that was added.

Schemas are walked recursively through ``properties`` and ``items``, so
nested object and array diffs are reported with dotted / ``[]`` locations.
Local ``$ref`` pointers (``#/...``) are resolved against the same document.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass

__all__ = [
    "BREAKING",
    "NON_BREAKING",
    "ChangeRecord",
    "DiffReport",
    "compare_openapi",
]

BREAKING = "breaking"
NON_BREAKING = "non_breaking"

_HTTP_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")
_METHOD_ORDER = {method: index for index, method in enumerate(_HTTP_METHODS)}
_MAX_REF_DEPTH = 32


@dataclass(frozen=True)
class ChangeRecord:
    """One difference between the base and candidate documents.

    ``severity`` is :data:`BREAKING` or :data:`NON_BREAKING`.  ``method`` and
    ``location`` are ``None`` when they do not apply to the change.
    """

    severity: str
    kind: str
    path: str
    method: str | None
    subject: str
    message: str

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class DiffReport:
    """Sorted change records and the gate verdict derived from them."""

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
        raise TypeError(f"{label} must be a mapping, got {type(value).__name__}")
    return value


def _optional_mapping(value: object, label: str) -> Mapping:
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise ValueError(f"{label} must be an object")
    return value


def _resolve(root: Mapping, node: object, label: str) -> object:
    """Follow local ``$ref`` pointers in ``node``; reject external or broken ones."""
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


def _schema_fields(root: Mapping, schema: object, label: str) -> tuple[dict, set, dict]:
    """Return (properties by name, required names, enum-bearing info) for a schema.

    Properties are the resolved sub-schemas keyed by name.  ``items`` of an
    array schema are returned under the key ``"[]"`` so nested diffs can
    recurse through arrays uniformly.
    """
    schema = _resolve(root, schema, label)
    if schema is None:
        return {}, set(), {}
    if not isinstance(schema, Mapping):
        raise ValueError(f"{label}: schema must be an object")
    props_raw = _optional_mapping(schema.get("properties"), f"{label} properties")
    properties = {}
    for name, sub in props_raw.items():
        properties[name] = _resolve(root, sub, f"{label}.{name}")
    required_raw = schema.get("required", [])
    if not isinstance(required_raw, list):
        raise ValueError(f"{label}: 'required' must be an array")
    required = {name for name in required_raw if isinstance(name, str)}
    if "items" in schema:
        properties["[]"] = _resolve(root, schema["items"], f"{label}[]")
    return properties, required, schema


def _enum_values(schema: Mapping) -> list | None:
    values = schema.get("enum")
    if values is None:
        return None
    if not isinstance(values, list):
        raise ValueError("'enum' must be an array")
    return values


def _walk_request_schema(
    root_b: Mapping, root_a: Mapping, base: object, cand: object,
    path: str, method: str, prefix: str, out: list[ChangeRecord], label: str,
) -> None:
    """Compare request schemas: new required fields and narrowed enums are breaking."""
    b_props, b_req, b_schema = _schema_fields(root_b, base, label)
    a_props, a_req, a_schema = _schema_fields(root_a, cand, label)
    for name in sorted(set(a_props) | set(b_props)):
        field = f"{prefix}{name}" if name != "[]" else f"{prefix}[]"
        if name not in b_props:
            if name in a_req:
                out.append(ChangeRecord(BREAKING, "required_field_added", path, method, field,
                                        f"{method.upper()} {path} request field {field!r} is newly required"))
            else:
                out.append(ChangeRecord(NON_BREAKING, "optional_field_added", path, method, field,
                                        f"{method.upper()} {path} request field {field!r} was added"))
            continue
        if name not in a_props:
            out.append(ChangeRecord(BREAKING, "request_field_removed", path, method, field,
                                    f"{method.upper()} {path} request field {field!r} was removed"))
            continue
        if name in a_req and name not in b_req and name != "[]":
            out.append(ChangeRecord(BREAKING, "required_field_added", path, method, field,
                                    f"{method.upper()} {path} request field {field!r} became required"))
        # The recursive call compares this sub-schema's enum, so no separate
        # enum check here (that would report the same narrowing twice).
        if isinstance(b_props[name], Mapping) and isinstance(a_props[name], Mapping):
            _walk_request_schema(root_b, root_a, b_props[name], a_props[name], path, method,
                                 f"{field}.", out, f"{label}.{name}")
    _compare_enum(b_schema, a_schema, path, method, prefix.rstrip(".") or "body",
                  out, "request", label)


def _compare_enum(
    base: object, cand: object, path: str, method: str, field: str,
    out: list[ChangeRecord], side: str, label: str,
) -> None:
    if not isinstance(base, Mapping) or not isinstance(cand, Mapping):
        return
    b_enum = _enum_values(base)
    a_enum = _enum_values(cand)
    if b_enum is None or a_enum is None:
        return
    removed = [v for v in b_enum if v not in a_enum]
    added = [v for v in a_enum if v not in b_enum]
    if removed:
        out.append(ChangeRecord(BREAKING, "enum_narrowed", path, method, field,
                                f"{method.upper()} {path} {side} field {field!r} enum lost values {removed!r}"))
    if added:
        out.append(ChangeRecord(NON_BREAKING, "enum_widened", path, method, field,
                                f"{method.upper()} {path} {side} field {field!r} enum gained values {added!r}"))


def _walk_response_schema(
    root_b: Mapping, root_a: Mapping, base: object, cand: object,
    path: str, method: str, status: str, prefix: str,
    out: list[ChangeRecord], label: str,
) -> None:
    """Compare response schemas: removed properties are breaking, additions are not."""
    b_props, _, _ = _schema_fields(root_b, base, label)
    a_props, _, _ = _schema_fields(root_a, cand, label)
    for name in sorted(set(a_props) | set(b_props)):
        field = f"{prefix}{name}" if name != "[]" else f"{prefix}[]"
        where = f"{method.upper()} {path} response {status}"
        if name not in a_props:
            out.append(ChangeRecord(BREAKING, "response_property_removed", path, method, field,
                                    f"{where} property {field!r} was removed"))
            continue
        if name not in b_props:
            out.append(ChangeRecord(NON_BREAKING, "response_property_added", path, method, field,
                                    f"{where} property {field!r} was added"))
            continue
        _compare_enum(b_props[name], a_props[name], path, method, field, out, "response", label)
        if isinstance(b_props[name], Mapping) and isinstance(a_props[name], Mapping):
            _walk_response_schema(root_b, root_a, b_props[name], a_props[name], path, method,
                                  status, f"{field}.", out, f"{label}.{name}")


def _media_schema(root: Mapping, container: object, label: str) -> object:
    """Return the ``application/json`` schema of a body/response object, if any."""
    container = _resolve(root, container, label)
    if not isinstance(container, Mapping):
        return None
    content = _optional_mapping(container.get("content"), f"{label} content")
    media = content.get("application/json")
    if not isinstance(media, Mapping):
        return None
    return media.get("schema")


def _parameters(root: Mapping, operation: Mapping, label: str) -> dict[tuple[str, str], tuple[bool, object]]:
    """Map ``(location, name)`` to ``(required, resolved schema)`` for an operation."""
    declared = operation.get("parameters", [])
    if declared is None:
        declared = []
    if not isinstance(declared, list):
        raise ValueError(f"{label}: 'parameters' must be an array")
    result: dict[tuple[str, str], tuple[bool, object]] = {}
    for entry in declared:
        param = _resolve(root, entry, label)
        if not isinstance(param, Mapping):
            raise ValueError(f"{label}: parameter must be an object")
        name, location = param.get("name"), param.get("in")
        if not isinstance(name, str) or not isinstance(location, str):
            raise ValueError(f"{label}: parameter needs string 'name' and 'in'")
        required = location == "path" or param.get("required") is True
        result[(location, name)] = (required, param.get("schema"))
    return result


def _operations(root: Mapping, item: Mapping, label: str) -> dict[str, Mapping]:
    """Map each HTTP method declared by path item ``item`` to its operation."""
    ops: dict[str, Mapping] = {}
    for method in _HTTP_METHODS:
        if method not in item:
            continue
        op = item[method]
        if not isinstance(op, Mapping):
            raise ValueError(f"{label}: operation {method} must be an object")
        ops[method] = op
    return ops


def _responses(op: Mapping, label: str) -> Mapping:
    return _optional_mapping(op.get("responses"), f"{label} responses")


def _compare_operation(
    root_b: Mapping, root_a: Mapping, path: str, method: str,
    old_op: Mapping, new_op: Mapping, out: list[ChangeRecord],
) -> None:
    label = f"{method.upper()} {path}"
    # Request parameters: a parameter that is required now but was not before.
    old_params = _parameters(root_b, old_op, f"before {label}")
    new_params = _parameters(root_a, new_op, f"after {label}")
    for key in sorted(new_params, key=lambda k: (k[0], k[1])):
        location, name = key
        required, _ = new_params[key]
        was_required = old_params.get(key, (False, None))[0]
        subject = f"{location}:{name}"
        if key not in old_params:
            if required:
                out.append(ChangeRecord(BREAKING, "required_parameter_added", path, method, subject,
                                        f"{label} now requires {location} parameter {name!r}"))
            else:
                out.append(ChangeRecord(NON_BREAKING, "optional_parameter_added", path, method, subject,
                                        f"{label} added optional {location} parameter {name!r}"))
        elif required and not was_required:
            out.append(ChangeRecord(BREAKING, "required_parameter_added", path, method, subject,
                                    f"{label} now requires {location} parameter {name!r}"))
    # Request body schema.
    old_body = _resolve(root_b, old_op.get("requestBody"), f"before {label} requestBody")
    new_body = _resolve(root_a, new_op.get("requestBody"), f"after {label} requestBody")
    if old_body is not None and new_body is None:
        out.append(ChangeRecord(NON_BREAKING, "request_body_removed", path, method, "requestBody",
                                f"{label} request body was removed"))
    elif old_body is None and new_body is not None:
        required = isinstance(new_body, Mapping) and new_body.get("required") is True
        kind = "required_request_body_added" if required else "optional_request_body_added"
        severity = BREAKING if required else NON_BREAKING
        out.append(ChangeRecord(severity, kind, path, method, "requestBody",
                                f"{label} request body was added"))
    elif old_body is not None and new_body is not None:
        old_schema = _media_schema(root_b, old_body, f"before {label} requestBody")
        new_schema = _media_schema(root_a, new_body, f"after {label} requestBody")
        if old_schema is not None and new_schema is not None:
            _walk_request_schema(root_b, root_a, old_schema, new_schema, path, method,
                                 "", out, f"{label} requestBody")
    # Responses: removed status codes and removed response properties.
    old_resp = _responses(old_op, f"before {label}")
    new_resp = _responses(new_op, f"after {label}")
    for status in sorted(old_resp):
        if status not in new_resp:
            out.append(ChangeRecord(BREAKING, "response_status_removed", path, method, status,
                                    f"{label} no longer returns status {status}"))
            continue
        old_schema = _media_schema(root_b, old_resp[status], f"before {label} {status}")
        new_schema = _media_schema(root_a, new_resp[status], f"after {label} {status}")
        if old_schema is not None and new_schema is not None:
            _walk_response_schema(root_b, root_a, old_schema, new_schema, path, method,
                                  status, "", out, f"{label} {status}")
    for status in sorted(new_resp):
        if status not in old_resp:
            out.append(ChangeRecord(NON_BREAKING, "response_status_added", path, method, status,
                                    f"{label} now returns status {status}"))


def _sort_key(change: ChangeRecord) -> tuple:
    return (
        change.path,
        -1 if change.method is None else _METHOD_ORDER[change.method],
        change.kind,
        change.subject,
        change.message,
    )


def compare_openapi(base: Mapping, candidate: Mapping) -> DiffReport:
    """Compare two OpenAPI documents and classify each difference.

    Args:
        base: The previous document (mapping, e.g. from ``json.loads``).
        candidate: The new document.

    Returns:
        A :class:`DiffReport` with changes sorted by path, method, kind and
        subject.  ``has_breaking_changes`` is true when any change is breaking.

    Raises:
        TypeError: When either document is not a mapping.
        ValueError: When a section is malformed or a ``$ref`` is non-local,
            unresolved, or circular.
    """
    base = _require_mapping(base, "base")
    candidate = _require_mapping(candidate, "candidate")
    old_paths = _optional_mapping(base.get("paths"), "base paths")
    new_paths = _optional_mapping(candidate.get("paths"), "candidate paths")
    out: list[ChangeRecord] = []

    for path in sorted(set(old_paths) | set(new_paths)):
        if path not in new_paths:
            out.append(ChangeRecord(BREAKING, "path_removed", path, None, path,
                                    f"path {path} was removed"))
            continue
        if path not in old_paths:
            out.append(ChangeRecord(NON_BREAKING, "path_added", path, None, path,
                                    f"path {path} was added"))
            continue
        old_item = _require_mapping(old_paths[path], f"base path {path}")
        new_item = _require_mapping(new_paths[path], f"candidate path {path}")
        old_ops = _operations(base, old_item, f"before {path}")
        new_ops = _operations(candidate, new_item, f"after {path}")
        for method in sorted(set(old_ops) | set(new_ops), key=_METHOD_ORDER.get):
            if method not in new_ops:
                out.append(ChangeRecord(BREAKING, "operation_removed", path, method, method,
                                        f"operation {method.upper()} {path} was removed"))
            elif method not in old_ops:
                out.append(ChangeRecord(NON_BREAKING, "operation_added", path, method, method,
                                        f"operation {method.upper()} {path} was added"))
            else:
                _compare_operation(base, candidate, path, method,
                                   old_ops[method], new_ops[method], out)

    changes = sorted(out, key=_sort_key)
    return DiffReport(changes=tuple(changes))
