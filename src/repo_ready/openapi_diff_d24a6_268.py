"""Compare two OpenAPI 3.x spec subsets and classify breaking changes.

Pure standard library.  :func:`compare_openapi` takes a ``base`` and a
``candidate`` document (mappings, as returned by :func:`json.loads`) and
returns an :class:`OpenApiDiffResult` holding:

``changes``
    Deterministically sorted :class:`OpenApiChange` records.
``has_breaking_changes``
    ``True`` when at least one change is breaking (the CI gate verdict).

Breaking changes:

* ``endpoint_removed``: a path+method pair present in base but not candidate.
* ``param_required_added``: a parameter (matched by ``in`` + ``name``) that is
  required in candidate and was absent or optional in base.
* ``request_field_required_added``: a request-body schema property that is
  newly listed in ``required`` (or a new required property on an existing
  schema that was previously optional).
* ``enum_narrowed``: an ``enum`` on a schema property lost values.
* ``response_property_removed``: a property present in a response schema in
  base is missing in candidate.
* ``response_status_removed``: a documented response status code disappeared.

Non-breaking changes:

* ``endpoint_added``, ``param_added`` (optional), ``request_field_added``
  (optional), ``enum_widened``, ``response_property_added``,
  ``response_status_added``.

Nested object schemas (``properties`` and ``items``) are compared recursively;
the change path uses dotted field names, e.g. ``address.zip``.  Local ``$ref``
pointers are resolved against the document they appear in.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass

__all__ = [
    "BREAKING_KINDS",
    "HTTP_METHODS",
    "OpenApiChange",
    "OpenApiDiffResult",
    "compare_openapi",
]

#: HTTP methods recognised as operations, in canonical order.
HTTP_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")
_METHOD_ORDER = {method: index for index, method in enumerate(HTTP_METHODS)}

#: Change kinds that are breaking for API consumers.
BREAKING_KINDS = frozenset(
    {
        "endpoint_removed",
        "param_required_added",
        "request_field_required_added",
        "enum_narrowed",
        "response_property_removed",
        "response_status_removed",
    }
)

_REF_DEPTH_LIMIT = 32


@dataclass(frozen=True)
class OpenApiChange:
    """One change between two OpenAPI documents.

    ``method`` is the lower-case HTTP method or ``None`` for schema-level
    changes that are not tied to one operation.  ``subject`` names the
    parameter, field, enum value set, or status code involved (as text), or
    ``None`` when not applicable.  ``breaking`` is derived from ``kind``.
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
class OpenApiDiffResult:
    """Sorted change records plus the boolean gate verdict."""

    changes: tuple[OpenApiChange, ...]
    has_breaking_changes: bool

    def breaking(self) -> tuple[OpenApiChange, ...]:
        return tuple(change for change in self.changes if change.breaking)

    def to_dict(self) -> dict[str, object]:
        return {
            "has_breaking_changes": self.has_breaking_changes,
            "changes": [change.to_dict() for change in self.changes],
        }


def _require_mapping(value: object, label: str) -> Mapping:
    if not isinstance(value, Mapping):
        raise TypeError(f"{label} must be a mapping, got {type(value).__name__}")
    return value


def _resolve(document: Mapping, node: object, label: str) -> object:
    """Follow local ``$ref`` pointers; reject external or circular ones."""
    hops = 0
    while isinstance(node, Mapping) and "$ref" in node:
        ref = node["$ref"]
        if not isinstance(ref, str) or not ref.startswith("#/"):
            raise ValueError(f"{label}: only local $ref pointers are supported, got {ref!r}")
        hops += 1
        if hops > _REF_DEPTH_LIMIT:
            raise ValueError(f"{label}: $ref chain too deep or circular at {ref!r}")
        target: object = document
        for token in ref[2:].split("/"):
            token = token.replace("~1", "/").replace("~0", "~")
            if not isinstance(target, Mapping) or token not in target:
                raise ValueError(f"{label}: unresolved $ref {ref!r}")
            target = target[token]
        node = target
    return node


_KIND_ORDER = {
    kind: index
    for index, kind in enumerate(
        (
            "endpoint_removed",
            "param_required_added",
            "request_field_required_added",
            "enum_narrowed",
            "response_status_removed",
            "response_property_removed",
            "endpoint_added",
            "param_added",
            "request_field_added",
            "enum_widened",
            "response_status_added",
            "response_property_added",
        )
    )
}


def _change(
    kind: str,
    path: str,
    method: str | None,
    subject: str | None,
    message: str,
) -> OpenApiChange:
    return OpenApiChange(
        kind=kind,
        path=path,
        method=method,
        subject=subject,
        breaking=kind in BREAKING_KINDS,
        message=message,
    )


def _child(parent: str | None, name: str) -> str:
    """Join a dotted field path; array items use the ``[]`` suffix."""
    if parent is None:
        return name
    if name == "[]":
        return f"{parent}[]"
    return f"{parent}.{name}"


def _operations(document: Mapping, label: str) -> dict[tuple[str, str], Mapping]:
    """Map ``(path, method)`` to the operation object of a document."""
    paths = document.get("paths")
    if paths is None:
        return {}
    if not isinstance(paths, Mapping):
        raise ValueError(f"{label}: 'paths' must be an object")
    result: dict[tuple[str, str], Mapping] = {}
    for path in sorted(paths):
        item = paths[path]
        if not isinstance(item, Mapping):
            raise ValueError(f"{label}: path item {path!r} must be an object")
        for method in HTTP_METHODS:
            if method not in item:
                continue
            operation = item[method]
            if not isinstance(operation, Mapping):
                raise ValueError(f"{label}: operation {method} of {path} must be an object")
            result[(path, method)] = operation
    return result


def _parameters(
    document: Mapping, path: str, item: Mapping, operation: Mapping, label: str
) -> dict[tuple[str, str], bool]:
    """Effective parameters of an operation: ``(in, name) -> required``.

    Path-level parameters are overridden by the operation's own.  Path
    parameters are always required.
    """
    merged: dict[tuple[str, str], bool] = {}
    for source in (item.get("parameters"), operation.get("parameters")):
        if source is None:
            continue
        if not isinstance(source, list):
            raise ValueError(f"{label} {path}: 'parameters' must be an array")
        for entry in source:
            parameter = _resolve(document, entry, label)
            if not isinstance(parameter, Mapping):
                raise ValueError(f"{label} {path}: parameter must be an object")
            name, location = parameter.get("name"), parameter.get("in")
            if not isinstance(name, str) or not isinstance(location, str):
                raise ValueError(f"{label} {path}: parameter needs string 'name' and 'in'")
            required = location == "path" or parameter.get("required") is True
            merged[(location, name)] = required
    return merged


def _json_schema(document: Mapping, holder: object, label: str) -> object:
    """Return the ``application/json`` schema of a request body or response."""
    node = _resolve(document, holder, label)
    if not isinstance(node, Mapping):
        return None
    content = node.get("content")
    if not isinstance(content, Mapping):
        return None
    media = content.get("application/json")
    if not isinstance(media, Mapping):
        return None
    return media.get("schema")


def _schema_properties(document: Mapping, schema: Mapping, label: str) -> dict:
    properties = schema.get("properties")
    if properties is None:
        return {}
    if not isinstance(properties, Mapping):
        raise ValueError(f"{label}: 'properties' must be an object")
    return dict(properties)


def _required_names(schema: Mapping, label: str) -> set[str]:
    required = schema.get("required")
    if required is None:
        return set()
    if not isinstance(required, list) or not all(isinstance(n, str) for n in required):
        raise ValueError(f"{label}: 'required' must be an array of strings")
    return set(required)


def _diff_enum(
    base: Mapping, cand: Mapping, path: str, method: str, field: str,
    out: list[OpenApiChange],
) -> None:
    """Report enum values lost (breaking) or gained (non-breaking) on a field."""
    base_enum, cand_enum = base.get("enum"), cand.get("enum")
    if not isinstance(base_enum, list) or not isinstance(cand_enum, list):
        return
    removed = [value for value in base_enum if value not in cand_enum]
    added = [value for value in cand_enum if value not in base_enum]
    if removed:
        out.append(_change(
            "enum_narrowed", path, method, field,
            f"{method.upper()} {path}: enum of {field} lost values {removed!r}",
        ))
    elif added:
        out.append(_change(
            "enum_widened", path, method, field,
            f"{method.upper()} {path}: enum of {field} gained values {added!r}",
        ))


def _diff_schema(
    base_doc: Mapping,
    cand_doc: Mapping,
    base_node: object,
    cand_node: object,
    mode: str,
    field: str | None,
    path: str,
    method: str,
    out: list[OpenApiChange],
) -> None:
    """Recursively compare two schemas.

    ``mode`` is ``"request"`` or ``"response"``: a new required request field
    is breaking, and a removed response property is breaking.  ``field`` is
    the dotted name of the schema (``None`` for the body root).
    """
    base = _resolve(base_doc, base_node, f"before {path}")
    cand = _resolve(cand_doc, cand_node, f"after {path}")
    if not isinstance(base, Mapping) or not isinstance(cand, Mapping):
        return
    label = f"{method.upper()} {path}"
    if field is not None:
        _diff_enum(base, cand, path, method, field, out)

    base_props = _schema_properties(base_doc, base, f"before {label}")
    cand_props = _schema_properties(cand_doc, cand, f"after {label}")
    base_req = _required_names(base, f"before {label}")
    cand_req = _required_names(cand, f"after {label}")

    for name in sorted(base_props):
        child = _child(field, name)
        if name not in cand_props:
            if mode == "response":
                out.append(_change(
                    "response_property_removed", path, method, child,
                    f"{label}: response property {child} was removed",
                ))
            continue
        if mode == "request" and name in cand_req and name not in base_req:
            out.append(_change(
                "request_field_required_added", path, method, child,
                f"{label}: request field {child} is now required",
            ))
        _diff_schema(base_doc, cand_doc, base_props[name], cand_props[name],
                     mode, child, path, method, out)

    for name in sorted(cand_props):
        if name in base_props:
            continue
        child = _child(field, name)
        if mode == "request" and name in cand_req:
            out.append(_change(
                "request_field_required_added", path, method, child,
                f"{label}: new request field {child} is required",
            ))
        elif mode == "request":
            out.append(_change(
                "request_field_added", path, method, child,
                f"{label}: optional request field {child} was added",
            ))
        else:
            out.append(_change(
                "response_property_added", path, method, child,
                f"{label}: response property {child} was added",
            ))

    if "items" in base and "items" in cand:
        _diff_schema(base_doc, cand_doc, base.get("items"), cand.get("items"),
                     mode, _child(field, "[]"), path, method, out)


def _responses(document: Mapping, operation: Mapping, label: str) -> dict[str, object]:
    responses = operation.get("responses")
    if responses is None:
        return {}
    if not isinstance(responses, Mapping):
        raise ValueError(f"{label}: 'responses' must be an object")
    return {str(status): responses[status] for status in responses}


def _sort_key(change: OpenApiChange) -> tuple:
    return (
        change.path,
        -1 if change.method is None else _METHOD_ORDER[change.method],
        _KIND_ORDER[change.kind],
        change.subject or "",
        change.message,
    )


def compare_openapi(base: object, candidate: object) -> OpenApiDiffResult:
    """Compare ``base`` with ``candidate`` and classify every change.

    Args:
        base: The previous OpenAPI document as a mapping.
        candidate: The new OpenAPI document as a mapping.

    Returns:
        An :class:`OpenApiDiffResult`; ``changes`` is sorted by path, method,
        kind, subject and message, and ``has_breaking_changes`` is true when
        any change is breaking.  Identical documents yield no changes.

    Raises:
        TypeError: When a document is not a mapping.
        ValueError: When ``paths``, a path item, an operation, a parameter,
            a schema, or a ``$ref`` is malformed or cannot be resolved.
    """
    base_doc = _require_mapping(base, "base")
    cand_doc = _require_mapping(candidate, "candidate")
    base_ops = _operations(base_doc, "base")
    cand_ops = _operations(cand_doc, "candidate")
    changes: list[OpenApiChange] = []

    for path, method in sorted(base_ops, key=lambda key: (key[0], _METHOD_ORDER[key[1]])):
        if (path, method) not in cand_ops:
            changes.append(_change(
                "endpoint_removed", path, method, None,
                f"endpoint {method.upper()} {path} was removed",
            ))

    for path, method in sorted(cand_ops, key=lambda key: (key[0], _METHOD_ORDER[key[1]])):
        if (path, method) not in base_ops:
            changes.append(_change(
                "endpoint_added", path, method, None,
                f"endpoint {method.upper()} {path} was added",
            ))

    for path, method in sorted(base_ops.keys() & cand_ops.keys(),
                               key=lambda key: (key[0], _METHOD_ORDER[key[1]])):
        base_op, cand_op = base_ops[(path, method)], cand_ops[(path, method)]
        route = f"{method.upper()} {path}"
        base_item = base_doc["paths"][path]
        cand_item = cand_doc["paths"][path]

        base_params = _parameters(base_doc, path, base_item, base_op, "before")
        cand_params = _parameters(cand_doc, path, cand_item, cand_op, "after")
        for (location, name), required in sorted(cand_params.items()):
            key = (location, name)
            if key not in base_params:
                kind = "param_required_added" if required else "param_added"
                verb = "now requires" if required else "added"
                changes.append(_change(
                    kind, path, method, f"{location}:{name}",
                    f"{route} {verb} {location} parameter {name!r}",
                ))
            elif required and not base_params[key]:
                changes.append(_change(
                    "param_required_added", path, method, f"{location}:{name}",
                    f"{route} now requires {location} parameter {name!r}",
                ))

        base_body = _json_schema(base_doc, base_op.get("requestBody"), f"before {route}")
        cand_body = _json_schema(cand_doc, cand_op.get("requestBody"), f"after {route}")
        if base_body is not None and cand_body is not None:
            _diff_schema(base_doc, cand_doc, base_body, cand_body,
                         "request", None, path, method, changes)

        base_responses = _responses(base_doc, base_op, f"before {route}")
        cand_responses = _responses(cand_doc, cand_op, f"after {route}")
        for status in sorted(base_responses.keys() - cand_responses.keys()):
            changes.append(_change(
                "response_status_removed", path, method, status,
                f"{route}: response status {status} was removed",
            ))
        for status in sorted(cand_responses.keys() - base_responses.keys()):
            changes.append(_change(
                "response_status_added", path, method, status,
                f"{route}: response status {status} was added",
            ))
        for status in sorted(base_responses.keys() & cand_responses.keys()):
            base_schema = _json_schema(base_doc, base_responses[status], f"before {route}")
            cand_schema = _json_schema(cand_doc, cand_responses[status], f"after {route}")
            if base_schema is not None and cand_schema is not None:
                _diff_schema(base_doc, cand_doc, base_schema, cand_schema,
                             "response", None, path, method, changes)

    ordered = tuple(sorted(changes, key=_sort_key))
    return OpenApiDiffResult(
        changes=ordered,
        has_breaking_changes=any(change.breaking for change in ordered),
    )
