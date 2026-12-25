"""Compare two OpenAPI 3.x spec subsets and classify breaking vs non-breaking changes.

Pure standard library.  :func:`compare_openapi` takes a ``base`` and a
``candidate`` document (mappings, as returned by :func:`json.loads`) and
returns a :class:`DiffReport` with:

``changes``
    Deterministically sorted :class:`ChangeRecord` entries.
``has_breaking_changes``
    ``True`` when at least one record is breaking (the gate verdict).

Subset covered:

* ``paths`` and HTTP methods under each path item.  Removing a path or a
  method is breaking; adding one is non-breaking.
* Parameters (path-level overridden by operation-level, keyed by
  ``(in, name)``).  A parameter that is newly required, or added as required,
  is breaking.  Making one optional or removing it is non-breaking.
* Request body JSON schema (``requestBody.content[*].schema``) for each
  operation.  A property that becomes required is breaking; a new optional
  property is non-breaking; a removed property is breaking.  An enum that
  loses values is breaking (narrowed); an enum that gains values is not.
* Responses: a removed status code is breaking; an added one is
  non-breaking.  Response JSON schema properties that are removed are
  breaking; added ones are non-breaking.
* Nested object schemas (``properties``) and array item schemas (``items``)
  are compared recursively, with the path of the field included in the
  change ``field`` (for example ``address.zip`` or ``tags[]``).

Local ``$ref`` pointers (``#/...``) are resolved against their own document.
Malformed structures raise :class:`ValueError` or :class:`TypeError`.
"""

from __future__ import annotations

import json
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
NON_BREAKING = "non-breaking"

HTTP_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")
_METHOD_ORDER = {method: index for index, method in enumerate(HTTP_METHODS)}
_MAX_REF_DEPTH = 64


@dataclass(frozen=True)
class ChangeRecord:
    """One classified difference between base and candidate.

    ``method`` and ``status`` are ``None`` when they do not apply.  ``field``
    is the dotted schema field path (``address.zip``, ``tags[]``) or ``None``.
    ``parameter`` is ``"in:name"`` for parameter changes, else ``None``.
    """

    severity: str
    kind: str
    path: str
    method: str | None
    status: str | None
    parameter: str | None
    field: str | None
    message: str

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class DiffReport:
    """The sorted change list and the breaking gate verdict."""

    changes: tuple[ChangeRecord, ...]
    has_breaking_changes: bool

    @property
    def breaking(self) -> tuple[ChangeRecord, ...]:
        return tuple(c for c in self.changes if c.severity == BREAKING)

    def to_dict(self) -> dict[str, object]:
        return {
            "has_breaking_changes": self.has_breaking_changes,
            "changes": [change.to_dict() for change in self.changes],
        }


def _require_mapping(value: object, label: str) -> Mapping:
    if not isinstance(value, Mapping):
        raise TypeError(f"{label} must be a mapping, got {type(value).__name__}")
    return value


def _load(document: object, label: str) -> Mapping:
    if isinstance(document, (str, bytes, bytearray)):
        try:
            document = json.loads(document)
        except ValueError as error:
            raise ValueError(f"{label} is not valid JSON: {error}") from None
    return _require_mapping(document, label)


def _resolve(document: Mapping, node: object, label: str) -> object:
    """Follow local ``$ref`` pointers from ``node`` to the object they name."""
    seen: set[str] = set()
    while isinstance(node, Mapping) and "$ref" in node:
        ref = node["$ref"]
        if not isinstance(ref, str) or not ref.startswith("#/"):
            raise ValueError(f"{label}: only local $ref pointers are supported, got {ref!r}")
        if ref in seen or len(seen) >= _MAX_REF_DEPTH:
            raise ValueError(f"{label}: circular or too deep $ref {ref!r}")
        seen.add(ref)
        target = document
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


def _parameters(document: Mapping, declared: object, label: str) -> dict[str, bool]:
    """Map ``"in:name"`` to whether the parameter is required."""
    if declared is None:
        return {}
    if not isinstance(declared, list):
        raise ValueError(f"{label}: 'parameters' must be an array")
    result: dict[str, bool] = {}
    for entry in declared:
        parameter = _resolve(document, entry, label)
        if not isinstance(parameter, Mapping):
            raise ValueError(f"{label}: parameter must be an object")
        name, location = parameter.get("name"), parameter.get("in")
        if not isinstance(name, str) or not isinstance(location, str):
            raise ValueError(f"{label}: parameter needs string 'name' and 'in'")
        # Path parameters are always required by the OpenAPI spec.
        result[f"{location}:{name}"] = location == "path" or parameter.get("required") is True
    return result


def _operations(document: Mapping, item: Mapping, label: str) -> dict[str, Mapping]:
    """Map each HTTP method of ``item`` to its operation mapping."""
    operations: dict[str, Mapping] = {}
    for method in HTTP_METHODS:
        operation = item.get(method)
        if operation is None:
            continue
        operations[method] = _require_mapping(operation, f"{label} {method}")
    return operations


def _effective_parameters(
    document: Mapping, item: Mapping, operation: Mapping, label: str
) -> dict[str, bool]:
    shared = _parameters(document, item.get("parameters"), label)
    own = _parameters(document, operation.get("parameters"), label)
    return {**shared, **own}


def _schema_of(document: Mapping, media: object, label: str) -> Mapping | None:
    """Return the resolved schema of a request or response ``content`` entry."""
    if media is None:
        return None
    media = _require_mapping(media, label)
    schema = _resolve(document, media.get("schema"), label)
    if schema is None:
        return None
    return _require_mapping(schema, f"{label} schema")


def _request_schema(document: Mapping, operation: Mapping, label: str) -> Mapping | None:
    body = _resolve(document, operation.get("requestBody"), label)
    if body is None:
        return None
    body = _require_mapping(body, f"{label} requestBody")
    content = body.get("content")
    if content is None:
        return None
    content = _require_mapping(content, f"{label} requestBody.content")
    return _schema_of(document, content.get("application/json"), f"{label} request")


def _responses(document: Mapping, operation: Mapping, label: str) -> dict[str, Mapping | None]:
    """Map each status code to its resolved application/json schema (or None)."""
    raw = operation.get("responses")
    if raw is None:
        return {}
    raw = _require_mapping(raw, f"{label} responses")
    result: dict[str, Mapping | None] = {}
    for status, response in raw.items():
        resolved = _require_mapping(
            _resolve(document, response, f"{label} response {status}"),
            f"{label} response {status}",
        )
        content = resolved.get("content")
        schema = None
        if content is not None:
            content = _require_mapping(content, f"{label} response {status} content")
            schema = _schema_of(
                document, content.get("application/json"), f"{label} response {status}"
            )
        result[str(status)] = schema
    return result


def _enum_values(schema: Mapping) -> list | None:
    values = schema.get("enum")
    if values is None:
        return None
    if not isinstance(values, list):
        raise ValueError("'enum' must be an array")
    return values


def _schema_fields(
    document: Mapping, schema: Mapping | None, label: str
) -> tuple[dict[str, tuple[bool, Mapping]], Mapping | None]:
    """Return ({property: (required, resolved subschema)}, items schema)."""
    if schema is None:
        return {}, None
    required = schema.get("required") or []
    if not isinstance(required, list):
        raise ValueError(f"{label}: 'required' must be an array")
    props = schema.get("properties") or {}
    if not isinstance(props, Mapping):
        raise ValueError(f"{label}: 'properties' must be an object")
    fields: dict[str, tuple[bool, Mapping]] = {}
    for name, sub in props.items():
        sub_schema = _require_mapping(
            _resolve(document, sub, f"{label}.{name}"), f"{label}.{name}"
        )
        fields[name] = (name in required, sub_schema)
    items = schema.get("items")
    items_schema = None
    if items is not None:
        items_schema = _require_mapping(
            _resolve(document, items, f"{label}[]"), f"{label}[]"
        )
    return fields, items_schema


def _compare_schema(
    base_doc: Mapping,
    cand_doc: Mapping,
    base_schema: Mapping | None,
    cand_schema: Mapping | None,
    ctx: tuple[str, str, str | None, str | None],
    field_prefix: str,
    out: list[ChangeRecord],
    depth: int = 0,
) -> None:
    """Compare two schemas, recording breaking and non-breaking field changes."""
    if depth > _MAX_REF_DEPTH:
        raise ValueError("schema nesting too deep")
    if base_schema is None or cand_schema is None:
        return
    path, method, status, _ = ctx
    base_enum = _enum_values(base_schema)
    cand_enum = _enum_values(cand_schema)
    if base_enum is not None and cand_enum is not None and field_prefix:
        removed = [v for v in base_enum if v not in cand_enum]
        if removed:
            out.append(_record(
                BREAKING, "enum_narrowed", ctx, field_prefix,
                f"{field_prefix} enum lost values {removed!r}",
            ))
        added = [v for v in cand_enum if v not in base_enum]
        if added:
            out.append(_record(
                NON_BREAKING, "enum_widened", ctx, field_prefix,
                f"{field_prefix} enum gained values {added!r}",
            ))

    base_fields, base_items = _schema_fields(base_doc, base_schema, field_prefix or "schema")
    cand_fields, cand_items = _schema_fields(cand_doc, cand_schema, field_prefix or "schema")

    for name, (base_req, base_sub) in base_fields.items():
        dotted = f"{field_prefix}.{name}" if field_prefix else name
        if name not in cand_fields:
            out.append(_record(
                BREAKING, "field_removed", ctx, dotted,
                f"field {dotted} was removed",
            ))
            continue
        cand_req, cand_sub = cand_fields[name]
        if cand_req and not base_req:
            out.append(_record(
                BREAKING, "field_became_required", ctx, dotted,
                f"field {dotted} became required",
            ))
        _compare_schema(base_doc, cand_doc, base_sub, cand_sub, ctx, dotted, out, depth + 1)

    for name, (cand_req, _) in cand_fields.items():
        if name in base_fields:
            continue
        dotted = f"{field_prefix}.{name}" if field_prefix else name
        if cand_req:
            out.append(_record(
                BREAKING, "required_field_added", ctx, dotted,
                f"required field {dotted} was added",
            ))
        else:
            out.append(_record(
                NON_BREAKING, "optional_field_added", ctx, dotted,
                f"optional field {dotted} was added",
            ))

    if base_items is not None and cand_items is not None:
        _compare_schema(
            base_doc, cand_doc, base_items, cand_items, ctx,
            f"{field_prefix}[]" if field_prefix else "[]", out, depth + 1,
        )


def _record(
    severity: str,
    kind: str,
    ctx: tuple[str, str, str | None, str | None],
    field: str | None,
    message: str,
) -> ChangeRecord:
    path, method, status, parameter = ctx
    return ChangeRecord(
        severity=severity,
        kind=kind,
        path=path,
        method=method,
        status=status,
        parameter=parameter,
        field=field,
        message=message,
    )


def _sort_key(change: ChangeRecord) -> tuple:
    return (
        change.path,
        -1 if change.method is None else _METHOD_ORDER[change.method],
        change.status or "",
        change.parameter or "",
        change.field or "",
        change.kind,
        change.severity,
    )


def _validate_paths(document: Mapping, paths: Mapping, label: str) -> None:
    """Parse every path item so malformed content is rejected even if unused."""
    for path, item in paths.items():
        _parameters(document, item.get("parameters"), f"{label} {path}")
        for method, operation in _operations(document, item, f"{label} {path}").items():
            route = f"{label} {method.upper()} {path}"
            _effective_parameters(document, item, operation, route)
            _request_schema(document, operation, route)
            _responses(document, operation, route)


def compare_openapi(base: object, candidate: object) -> DiffReport:
    """Compare ``base`` against ``candidate`` and classify every change.

    Args:
        base: The previous document, as a mapping or JSON text.
        candidate: The new document, as a mapping or JSON text.

    Returns:
        A :class:`DiffReport`.  ``changes`` is sorted by path, method, status,
        parameter, field, kind and severity, and ``has_breaking_changes`` is
        ``True`` when any change is breaking.

    Raises:
        TypeError: When a document is not a JSON object.
        ValueError: When a document is not valid JSON or is malformed.
    """
    base_doc = _load(base, "base")
    cand_doc = _load(candidate, "candidate")
    base_paths = _paths(base_doc, "base")
    cand_paths = _paths(cand_doc, "candidate")
    _validate_paths(base_doc, base_paths, "base")
    _validate_paths(cand_doc, cand_paths, "candidate")
    out: list[ChangeRecord] = []

    for path, base_item in base_paths.items():
        if path not in cand_paths:
            out.append(_record(
                BREAKING, "path_removed", (path, None, None, None), None,
                f"path {path} was removed",
            ))
            continue
        cand_item = cand_paths[path]
        base_ops = _operations(base_doc, base_item, f"base {path}")
        cand_ops = _operations(cand_doc, cand_item, f"candidate {path}")

        for method in base_ops:
            if method not in cand_ops:
                out.append(_record(
                    BREAKING, "operation_removed", (path, method, None, None), None,
                    f"operation {method.upper()} {path} was removed",
                ))

        for method in cand_ops:
            if method not in base_ops:
                out.append(_record(
                    NON_BREAKING, "operation_added", (path, method, None, None), None,
                    f"operation {method.upper()} {path} was added",
                ))

        for method in base_ops:
            if method not in cand_ops:
                continue
            label_b = f"base {method.upper()} {path}"
            label_c = f"candidate {method.upper()} {path}"
            base_op, cand_op = base_ops[method], cand_ops[method]
            base_params = _effective_parameters(base_doc, base_item, base_op, label_b)
            cand_params = _effective_parameters(cand_doc, cand_item, cand_op, label_c)

            for key, required in cand_params.items():
                if key not in base_params:
                    kind = "required_parameter_added" if required else "optional_parameter_added"
                    severity = BREAKING if required else NON_BREAKING
                    out.append(_record(
                        severity, kind, (path, method, None, key), None,
                        f"{'required' if required else 'optional'} parameter {key} was added",
                    ))
                elif required and not base_params[key]:
                    out.append(_record(
                        BREAKING, "parameter_became_required", (path, method, None, key), None,
                        f"parameter {key} became required",
                    ))
                elif not required and base_params[key]:
                    out.append(_record(
                        NON_BREAKING, "parameter_became_optional", (path, method, None, key), None,
                        f"parameter {key} became optional",
                    ))
            for key in base_params:
                if key not in cand_params:
                    out.append(_record(
                        NON_BREAKING,
                        "parameter_removed", (path, method, None, key), None,
                        f"parameter {key} was removed",
                    ))

            _compare_schema(
                base_doc, cand_doc,
                _request_schema(base_doc, base_op, label_b),
                _request_schema(cand_doc, cand_op, label_c),
                (path, method, None, None), "", out,
            )

            base_resp = _responses(base_doc, base_op, label_b)
            cand_resp = _responses(cand_doc, cand_op, label_c)
            for status in base_resp:
                if status not in cand_resp:
                    out.append(_record(
                        BREAKING, "response_removed", (path, method, status, None), None,
                        f"response {status} of {method.upper()} {path} was removed",
                    ))
            for status in cand_resp:
                if status not in base_resp:
                    out.append(_record(
                        NON_BREAKING, "response_added", (path, method, status, None), None,
                        f"response {status} of {method.upper()} {path} was added",
                    ))
            for status, base_schema in base_resp.items():
                if status not in cand_resp:
                    continue
                _compare_schema(
                    base_doc, cand_doc, base_schema, cand_resp[status],
                    (path, method, status, None), "", out,
                )

    for path, cand_item in cand_paths.items():
        if path in base_paths:
            continue
        for method in _operations(cand_doc, cand_item, f"candidate {path}"):
            out.append(_record(
                NON_BREAKING, "operation_added", (path, method, None, None), None,
                f"operation {method.upper()} {path} was added",
            ))

    changes = tuple(sorted(out, key=_sort_key))
    return DiffReport(
        changes=changes,
        has_breaking_changes=any(c.severity == BREAKING for c in changes),
    )
